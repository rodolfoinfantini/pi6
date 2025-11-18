import os
import json
import uuid
import time
import subprocess
import wave
import pyaudio
from datetime import datetime
from threading import Thread, Event
from queue import Queue, Empty

import cv2
import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Signal

import config
from database import SessionLocal, SessionModel
from ai_models import model, detection_model, MODEL_H, MODEL_W


def clamp(v, mn, mx):
    return max(mn, min(mx, v))


class CaptureWorker(QtCore.QObject):
    frame_ready = Signal(np.ndarray)
    status = Signal(str)
    finished = Signal()
    prediction_made = Signal(dict)

    def __init__(self, sample_fps=config.SAMPLE_FPS, save_video=config.SAVE_VIDEO):
        super().__init__()
        self._stop_event = Event()
        self.sample_fps = sample_fps
        self.save_video = save_video

        self.ai_queue = Queue(maxsize=2)
        self.results = []
        self.temp_video_path = os.path.join(
            config.BASE_DIR, config.VIDEO_TEMP_FILE)
        self.temp_audio_path = os.path.join(
            config.BASE_DIR, config.AUDIO_TEMP_FILE)
        self.final_video_path = None
        self.session_db_id = None

    def start(self, session_db_id=None, cam_index=0, mic_index=0):
        self._stop_event.clear()
        self.results = []
        self.session_db_id = session_db_id

        self.final_video_path = os.path.join(
            config.VIDEOS_DIR, f"{uuid.uuid4()}.mp4")
        self.start_time = time.time()

        self.capture_thread = Thread(
            target=self._run_capture_loop, args=(cam_index, mic_index), daemon=True)
        self.ai_thread = Thread(target=self._run_ai_loop, daemon=True)

        self.capture_thread.start()
        self.ai_thread.start()

    def stop(self):
        self._stop_event.set()

        if hasattr(self, "capture_thread"):
            self.capture_thread.join(timeout=5)
        if hasattr(self, "ai_thread"):
            self.ai_thread.join(timeout=5)

        if self.save_video:
            self._merge_audio_video()

        self.save_results(self.results)
        self.finished.emit()

    def _run_capture_loop(self, cam_index, mic_index):
        """
        Thread 1: Captura áudio e vídeo em sincronia.
        """
        cap = None
        p_audio = None
        audio_stream = None
        video_writer = None
        wave_file = None

        try:
            target_fps = config.VIDEO_TARGET_FPS
            loop_delay = 1.0 / target_fps

            # Calcula o tamanho do chunk de áudio para bater com o FPS do vídeo
            # (Ex: 44100 / 20fps = 2205 samples por chunk)
            audio_frames_per_loop = int(config.AUDIO_RATE / target_fps)

            cap = cv2.VideoCapture(cam_index)
            if not cap.isOpened():
                raise Exception("Não foi possível abrir a câmera.")

            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            p_audio = pyaudio.PyAudio()
            audio_stream = p_audio.open(
                format=pyaudio.paInt16,
                channels=config.AUDIO_CHANNELS,
                rate=config.AUDIO_RATE,
                input=True,
                input_device_index=mic_index,
                frames_per_buffer=audio_frames_per_loop
            )

            wave_file = wave.open(self.temp_audio_path, 'wb')
            wave_file.setnchannels(config.AUDIO_CHANNELS)
            wave_file.setsampwidth(p_audio.get_sample_size(pyaudio.paInt16))
            wave_file.setframerate(config.AUDIO_RATE)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(
                self.temp_video_path, fourcc, target_fps, (w, h))

            self.status.emit(
                f"Gravação iniciada (Vídeo: {w}x{h} @{target_fps}fps)")

            while not self._stop_event.is_set():
                loop_start_time = time.time()

                # 1. Capturar Vídeo
                ret, frame = cap.read()
                if not ret:
                    self.status.emit("Falha ao ler frame da câmera.")
                    break

                # 2. Capturar Áudio
                try:
                    audio_data = audio_stream.read(
                        audio_frames_per_loop, exception_on_overflow=False)
                except IOError as e:
                    self.status.emit(f"Aviso: Perda de áudio {e}")
                    continue

                # 3. Salvar ambos
                if self.save_video:
                    video_writer.write(frame)
                    wave_file.writeframes(audio_data)

                # 4. Enviar frame para a fila da IA
                try:
                    self.ai_queue.put_nowait(frame.copy())
                except Exception:
                    pass

                # 5. Controlar o FPS
                work_time = time.time() - loop_start_time
                wait_time = loop_delay - work_time
                if wait_time > 0:
                    time.sleep(wait_time)

        except Exception as e:
            self.status.emit(f"Erro na Thread de Captura: {e}")
        finally:
            if cap:
                cap.release()
            if video_writer:
                video_writer.release()
            if audio_stream:
                audio_stream.stop_stream()
                audio_stream.close()
            if p_audio:
                p_audio.terminate()
            if wave_file:
                wave_file.close()

    def _run_ai_loop(self):
        """
        Thread 2: Processa frames da fila em baixa velocidade (Sample FPS).
        Envia frames anotados para a GUI e salva resultados.
        """
        last_time_ai = 0.0
        frame_idx = 0

        while not self._stop_event.is_set():
            try:
                frame = self.ai_queue.get(timeout=1)

                now = time.time()
                if now - last_time_ai < (1.0 / self.sample_fps):
                    continue
                last_time_ai = now

                annotated, faces = self._detect_faces(frame)

                for (x1, y1, x2, y2) in faces:
                    try:
                        prediction = self._classify_face(
                            frame, (x1, y1, x2, y2), frame_idx, now)
                        self.results.append(prediction)
                        self.prediction_made.emit(prediction)

                        label, conf, color = prediction['label'], prediction['conf'], prediction['color']

                        # Traduz o label antes de desenhar
                        display_label = config.TRANSLATION_MAP.get(
                            label, label)

                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(annotated, f"{display_label} ({conf:.2f})", (x1, max(y1 - 10, 0)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
                    except Exception as e:
                        self.status.emit(f"Erro inferência: {e}")

                self.frame_ready.emit(annotated)
                frame_idx += 1

                while not self.ai_queue.empty():
                    self.ai_queue.get_nowait()

            except Empty:
                if self._stop_event.is_set():
                    break
            except Exception as e:
                self.status.emit(f"Erro na Thread de IA: {e}")
                time.sleep(0.5)

    def _detect_faces(self, frame):
        annotated = frame.copy()
        faces = []
        try:
            dets = detection_model(
                frame, device=config.DETECTION_DEVICE, conf=config.CONF_THRESH, iou=config.IOU_THRESH, verbose=False)

            if len(dets) > 0 and hasattr(dets[0], "boxes"):
                for box in dets[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1 -= config.TOLERANCE
                    y1 -= config.TOLERANCE
                    x2 += config.TOLERANCE
                    y2 += config.TOLERANCE
                    h_img, w_img = frame.shape[:2]
                    if (x2 - x1) < (y2 - y1):
                        diff_side = ((y2 - y1) - (x2 - x1)) // 2
                        x1 -= diff_side
                        x2 += diff_side
                    else:
                        diff_side = ((x2 - x1) - (y2 - y1)) // 2
                        y1 -= diff_side
                        y2 += diff_side
                    x1 = clamp(x1, 0, w_img - 1)
                    x2 = clamp(x2, 0, w_img - 1)
                    y1 = clamp(y1, 0, h_img - 1)
                    y2 = clamp(y2, 0, h_img - 1)
                    if x2 - x1 < config.MIN_FACE_SIZE or y2 - y1 < config.MIN_FACE_SIZE:
                        continue
                    faces.append((x1, y1, x2, y2))
        except Exception as e:
            self.status.emit(f"Erro detection: {e}")

        if not faces:
            h_img, w_img = frame.shape[:2]
            side = min(w_img, h_img)
            cx = w_img // 2
            cy = h_img // 2
            x1 = max(0, cx - side//2)
            y1 = max(0, cy - side//2)
            x2 = min(w_img-1, cx + side//2)
            y2 = min(h_img-1, cy + side//2)
            faces = [(x1, y1, x2, y2)]

        return annotated, faces

    def _classify_face(self, frame, box, frame_idx, timestamp):
        """Helper: Roda Keras em uma face cortada e retorna o dict de predição."""
        x1, y1, x2, y2 = box
        face = frame[y1:y2, x1:x2]
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(
            face_rgb, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
        arr = img_resized.astype("float32")
        arr = np.expand_dims(arr, axis=0)

        preds = model.predict(arr, verbose=0)

        all_preds_list = preds[0].tolist()

        idx = int(np.argmax(preds, axis=1)[0])
        conf = float(preds[0][idx])
        label = config.CLASS_LABELS[idx]

        color = (0, 255, 0) if conf >= 0.5 else (0, 128, 255)

        return {
            "frame_idx": int(frame_idx),
            "time_s": timestamp,
            "label": label,  # A emoção vencedora
            "conf": conf,    # A confiança do vencedor
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "color": color,
            "all_preds": all_preds_list
        }

    def _merge_audio_video(self):
        if not os.path.exists(self.temp_video_path) or os.path.getsize(self.temp_video_path) == 0:
            self.status.emit("Erro: Arquivo de vídeo temporário está vazio.")
            return
        if not os.path.exists(self.temp_audio_path) or os.path.getsize(self.temp_audio_path) == 0:
            self.status.emit("Erro: Arquivo de áudio temporário está vazio.")
            if os.path.exists(self.temp_video_path):
                os.rename(self.temp_video_path, self.final_video_path)
            return

        self.status.emit("Gerando arquivo de vídeo final.")

        cmd = [
            'ffmpeg',
            '-y',
            '-i', self.temp_video_path,
            '-i', self.temp_audio_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            self.final_video_path
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.status.emit("Vídeo salvo!")
        except subprocess.CalledProcessError as e:
            self.status.emit(f"ERRO no FFmpeg: {e.stderr}")
            if os.path.exists(self.temp_video_path):
                os.rename(self.temp_video_path, self.final_video_.path)
        except FileNotFoundError:
            self.status.emit(
                "ERRO: FFmpeg não encontrado. Verifique se está instalado e no PATH.")
        finally:
            if os.path.exists(self.temp_video_path):
                os.remove(self.temp_video_path)
            if os.path.exists(self.temp_audio_path):
                os.remove(self.temp_audio_path)

    def save_results(self, results):
        if not results:
            self.status.emit("Sem resultados de IA para salvar.")
            return

        fname = f"session_{uuid.uuid4().hex}.json"
        path = os.path.join(config.RESULTS_DIR, fname)
        for r in results:
            r["time_iso"] = datetime.utcnow().isoformat()
            if "color" in r:
                del r["color"]

        with open(path, "w") as fh:
            json.dump(results, fh, indent=2)

        if self.session_db_id:
            db = SessionLocal()
            try:
                s = db.query(SessionModel).get(self.session_db_id)
                if s:
                    s.result_file = path
                    if self.final_video_path and os.path.exists(self.final_video_path):
                        s.filename = self.final_video_path
                    db.add(s)
                    db.commit()
            except Exception as e:
                self.status.emit(f"Erro ao salvar no DB: {e}")
                db.rollback()
            finally:
                db.close()

        self.status.emit("Resultados salvos.")
