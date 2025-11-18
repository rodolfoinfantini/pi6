import os
import sys
import time
import json
from datetime import datetime
from threading import Thread

import cv2
import numpy as np
import pyqtgraph as pg
import sounddevice as sd
import pyaudio
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput, QMediaDevices
from PySide6.QtMultimediaWidgets import QVideoWidget

from sqlalchemy import Float

from database import SessionLocal, Patient, SessionModel, Comment
from video_worker import CaptureWorker
import config


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SmartFace")
        self.resize(1000, 600)

        self.db = SessionLocal()
        self.preview_cap = None

        # Left: patients list and actions
        left = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left)

        self.patient_list = QtWidgets.QListWidget()
        self.load_patients()

        left_layout.addWidget(QtWidgets.QLabel("Pacientes"))
        left_layout.addWidget(self.patient_list)

        btn_new = QtWidgets.QPushButton("Novo paciente")
        btn_new.clicked.connect(self.new_patient_dialog)
        btn_delete = QtWidgets.QPushButton("Deletar paciente")
        btn_delete.clicked.connect(self.delete_selected_patient)
        left_layout.addWidget(btn_new)
        left_layout.addWidget(btn_delete)

        self.btn_start = QtWidgets.QPushButton("Iniciar sessão")
        self.btn_stop = QtWidgets.QPushButton("Parar sessão")
        self.btn_stop.setEnabled(False)
        left_layout.addWidget(self.btn_start)
        left_layout.addWidget(self.btn_stop)

        left_layout.addWidget(QtWidgets.QLabel("Anotação (durante sessão)"))
        self.comment_input = QtWidgets.QLineEdit()
        self.comment_input.setPlaceholderText(
            "Escreva aqui e clique em 'Adicionar anotação'")
        self.comment_input.setEnabled(False)
        left_layout.addWidget(self.comment_input)
        self.btn_add_comment = QtWidgets.QPushButton("Adicionar anotação")
        self.btn_add_comment.setEnabled(False)
        self.btn_add_comment.clicked.connect(self.add_comment_clicked)
        left_layout.addWidget(self.btn_add_comment)

        left_layout.addWidget(QtWidgets.QLabel("Sessões"))
        self.session_list = QtWidgets.QListWidget()
        left_layout.addWidget(self.session_list)
        self.btn_refresh_sessions = QtWidgets.QPushButton("Refresh sessões")
        self.btn_refresh_sessions.clicked.connect(
            self.load_sessions_for_selected_patient)
        left_layout.addWidget(self.btn_refresh_sessions)

        # Right: video and logs
        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)

        # Dropdowns for camera and mic
        devices_layout = QtWidgets.QHBoxLayout()
        self.cam_selector = QtWidgets.QComboBox()
        self.mic_selector = QtWidgets.QComboBox()
        devices_layout.addWidget(QtWidgets.QLabel("Câmera:"))
        devices_layout.addWidget(self.cam_selector)
        devices_layout.addWidget(QtWidgets.QLabel("Microfone:"))
        devices_layout.addWidget(self.mic_selector)
        right_layout.addLayout(devices_layout)

        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: black;")
        right_layout.addWidget(self.video_label)

        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        right_layout.addWidget(self.log)

        central = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(central)
        hl.addWidget(left, 1)
        hl.addWidget(right, 2)
        self.setCentralWidget(central)

        self.populate_devices()

        self.worker = CaptureWorker(
            sample_fps=config.SAMPLE_FPS, save_video=config.SAVE_VIDEO)

        self.worker.frame_ready.connect(self.on_frame)
        self.worker.status.connect(self.log_message)
        self.worker.prediction_made.connect(self.on_prediction)
        self.worker.finished.connect(self.on_worker_finished)

        self.btn_start.clicked.connect(self.start_session)
        self.btn_stop.clicked.connect(self.stop_session)
        self.session_list.itemDoubleClicked.connect(
            self.on_session_double_clicked)
        self.patient_list.itemSelectionChanged.connect(
            self.load_sessions_for_selected_patient)
        if self.patient_list.count() > 0:
            self.patient_list.setCurrentRow(0)

        self.current_session_db_id = None
        self.is_capturing = False

        # Preview Timer
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.timeout.connect(self.update_preview_frame)
        self.cam_selector.currentIndexChanged.connect(
            self.on_camera_selection_changed)
        self.on_camera_selection_changed()

    def get_available_cameras(self):
        cam_list = []
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                name = f"Camera {i}"
                cam_list.append((i, name))
                cap.release()
        return cam_list

    def get_available_microphones(self):
        mics = []
        pa = pyaudio.PyAudio()
        for i in range(pa.get_device_count()):
            device_info = pa.get_device_info_by_index(i)
            if device_info['maxInputChannels'] != 0 and device_info['hostApi'] == 0:
                mics.append((i, device_info['name']))
        pa.terminate()
        return mics
        # p = pyaudio.PyAudio()
        # info = p.get_host_api_info_by_index(0)
        # num_devices = info.get('deviceCount')
        # mics = []
        #
        # print("Available Microphones:")
        # for i in range(num_devices):
        #     device_info = p.get_device_info_by_host_api_device_index(0, i)
        #     if device_info.get('maxInputChannels') > 0:
        #         mics.append(
        #             (device_info.get('index'), device_info.get('name')))
        # p.terminate()
        # return mics

    def populate_devices(self):
        self.cam_selector.clear()
        self.mic_selector.clear()
        for index, name in self.get_available_cameras():
            self.cam_selector.addItem(name, userData=index)
        for index, name in self.get_available_microphones():
            self.mic_selector.addItem(name, userData=index)

    def on_camera_selection_changed(self):
        if self.is_capturing:
            return
        self.start_preview()

    def start_preview(self):
        self.stop_preview()
        cam_index = self.cam_selector.currentData()
        if cam_index is not None:
            self.preview_cap = cv2.VideoCapture(cam_index)
            if self.preview_cap.isOpened():
                self.preview_timer.start(1000 // 30)  # 30 FPS
            else:
                self.video_label.setText("Erro ao abrir câmera")
                self.video_label.setStyleSheet(
                    "background-color: black; color: red;")

    def stop_preview(self):
        self.preview_timer.stop()
        if self.preview_cap:
            self.preview_cap.release()
            self.preview_cap = None
        self.video_label.clear()
        self.video_label.setStyleSheet("background-color: black;")

    def update_preview_frame(self):
        if self.preview_cap and self.preview_cap.isOpened():
            ret, frame_bgr = self.preview_cap.read()
            if ret:
                h, w = frame_bgr.shape[:2]
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                img = QtGui.QImage(
                    rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
                pix = QtGui.QPixmap.fromImage(img).scaled(
                    self.video_label.size(), QtCore.Qt.KeepAspectRatio)
                self.video_label.setPixmap(pix)

    def load_patients(self):
        self.patient_list.clear()
        patients = self.db.query(Patient).order_by(
            Patient.created_at.desc()).all()
        for p in patients:
            it = QtWidgets.QListWidgetItem(f"{p.name}")
            it.setData(QtCore.Qt.UserRole, p.id)
            self.patient_list.addItem(it)

    def new_patient_dialog(self):
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Novo paciente", "Nome:")
        if ok and name.strip():
            p = Patient(name=name.strip())
            self.db.add(p)
            self.db.commit()
            self.load_patients()
            self.log_message(f"Paciente {name} criado")

    def delete_selected_patient(self):
        it = self.patient_list.currentItem()
        if not it:
            return
        pid = it.data(QtCore.Qt.UserRole)
        confirm = QtWidgets.QMessageBox.question(
            self, "Confirmar", "Deletar paciente e todas as suas sessões?")
        if confirm != QtWidgets.QMessageBox.Yes:
            return

        p = self.db.query(Patient).get(pid)
        if p:
            self.db.delete(p)
            self.db.commit()
            self.load_patients()
            self.session_list.clear()
            self.log_message(f"Paciente {pid} deletado")

    def load_sessions_for_selected_patient(self):
        self.session_list.clear()
        it = self.patient_list.currentItem()
        if not it:
            return
        pid = it.data(QtCore.Qt.UserRole)
        sessions = self.db.query(SessionModel).filter(
            SessionModel.patient_id == pid).order_by(SessionModel.created_at.desc()).all()
        for s in sessions:
            text = f"{s.created_at.strftime('%d/%m/%Y %H:%M')}"
            li = QtWidgets.QListWidgetItem(text)
            li.setData(QtCore.Qt.UserRole, s.id)
            self.session_list.addItem(li)

    def start_session(self):
        it = self.patient_list.currentItem()
        if not it:
            QtWidgets.QMessageBox.warning(
                self, "Atenção", "Selecione um paciente antes de iniciar a sessão.")
            return
        pid = it.data(QtCore.Qt.UserRole)

        self.stop_preview()

        s = SessionModel(patient_id=pid)
        self.db.add(s)
        self.db.commit()
        self.db.refresh(s)
        self.current_session_db_id = s.id

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.log_message(f"Iniciando sessão para paciente {it.text()}")
        self.is_capturing = True
        self.comment_input.setEnabled(True)
        self.btn_add_comment.setEnabled(True)
        self.cam_selector.setEnabled(False)
        self.mic_selector.setEnabled(False)

        cam_index = self.cam_selector.currentData()
        mic_index = self.mic_selector.currentData()

        Thread(target=self.worker.start, args=(
            self.current_session_db_id, cam_index, mic_index), daemon=True).start()

    def stop_session(self):
        if not self.is_capturing:
            return
        self.log_message("Parando sessão...")
        self.worker.stop()
        # on_worker_finished will handle UI changes

    def add_comment_clicked(self):
        text = self.comment_input.text().strip()
        if not text:
            QtWidgets.QMessageBox.warning(
                self, "Atenção", "Digite algo antes de adicionar a anotação.")
            return

        if not self.is_capturing or not hasattr(self.worker, "start_time"):
            QtWidgets.QMessageBox.warning(
                self, "Atenção", "Sessão não está ativa.")
            return

        try:
            now = time.time()
            offset = now - float(self.worker.start_time)
        except Exception:
            offset = 0.0

        db = SessionLocal()
        try:
            comment = Comment(session_id=self.current_session_db_id,
                              time_s=str(offset), text=text)
            db.add(comment)
            db.commit()
            self.comment_input.clear()
            self.log_message(f"Anotação adicionada @{offset:.1f}s: {text}")
        except Exception as e:
            self.log_message(f"Erro ao salvar comentário: {e}")
            db.rollback()
        finally:
            db.close()

        self.load_sessions_for_selected_patient()

    def on_session_double_clicked(self, item):
        sid = item.data(QtCore.Qt.UserRole)
        dlg = SessionViewerDialog(sid, parent=self)
        dlg.exec_()

    @QtCore.Slot(np.ndarray)
    def on_frame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(img).scaled(
            self.video_label.size(), QtCore.Qt.KeepAspectRatio)
        self.video_label.setPixmap(pix)

    @QtCore.Slot(dict)
    def on_prediction(self, pred):
        if not self.is_capturing:
            return

        label = pred['label']
        display_label = config.TRANSLATION_MAP.get(label, label)

        self.log_message(
            f"{display_label} ({pred['conf']:.2f})")

    @QtCore.Slot(str)
    def log_message(self, txt):
        self.log.append(f"{datetime.now().strftime('%H:%M:%S')} - {txt}")

    def on_worker_finished(self):
        self.log_message("Finalizado")
        self.is_capturing = False
        self.comment_input.setEnabled(False)
        self.btn_add_comment.setEnabled(False)
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.cam_selector.setEnabled(True)
        self.mic_selector.setEnabled(True)
        self.load_sessions_for_selected_patient()
        self.start_preview()

    def closeEvent(self, event):
        self.stop_preview()
        if self.is_capturing:
            self.worker.stop()
        self.db.close()
        event.accept()


class SessionViewerDialog(QtWidgets.QDialog):
    def __init__(self, session_id, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Visualizar Sessão {session_id}")
        self.resize(900, 750)

        self.db = SessionLocal()
        self.session = self.db.query(SessionModel).get(session_id)

        self.comments = []
        self.comment_data = []
        self.last_comment_index = -1

        self.emotion_data = []
        self.last_emotion_index = 0
        self.color_map = {
            "Raiva": '#E57373',
            "Medo": '#9575CD',
            "Feliz": '#81C784',
            "Neutro": '#BDBDBD',
            "Triste": '#64B5F6',
            "N/A": '#FFFFFF'
        }

        layout = QtWidgets.QHBoxLayout(self)

        # ----------------- Lado Esquerdo (Vídeo e Gráfico) -----------------
        vbox = QtWidgets.QVBoxLayout()
        self.video_widget = QVideoWidget()
        vbox.addWidget(self.video_widget, 3)

        self.seek_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self.on_seek_slider_moved)
        vbox.addWidget(self.seek_slider)

        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoOutput(self.video_widget)

        # Controles
        ctrl_layout = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("Play")
        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_play.clicked.connect(self.player.play)
        self.btn_pause.clicked.connect(self.player.pause)
        self.btn_stop.clicked.connect(self.player.stop)
        ctrl_layout.addWidget(self.btn_play)
        ctrl_layout.addWidget(self.btn_pause)
        ctrl_layout.addWidget(self.btn_stop)

        ctrl_layout.addWidget(QtWidgets.QLabel(" Volume:"))
        self.volume_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.volume_slider.setRange(0, 200)
        self.volume_slider.setValue(100)
        self.volume_slider.valueChanged.connect(self.set_volume)
        ctrl_layout.addWidget(self.volume_slider)
        self.set_volume(self.volume_slider.value())

        vbox.addLayout(ctrl_layout)

        # Label da Emoção Atual
        self.current_emotion_label = QtWidgets.QLabel("...")
        self.current_emotion_label.setAlignment(QtCore.Qt.AlignCenter)
        self.current_emotion_label.setStyleSheet(
            "font-size: 20px; font-weight: bold; color: #FFFFFF; background-color: #222; padding: 5px; border-radius: 5px;"
        )
        vbox.addWidget(self.current_emotion_label)

        # Gráfico de Emoções
        self.plot_widget = pg.PlotWidget(title="Análise de Emoção")
        self.plot_widget.setLabel('left', 'Confiança')
        self.plot_widget.setLabel('bottom', 'Tempo (s)')
        self.plot_widget.addLegend(offset=(10, 10))
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_cursor = pg.InfiniteLine(angle=90, movable=False, pen='y')
        self.plot_widget.addItem(self.plot_cursor)
        vbox.addWidget(self.plot_widget, 2)

        layout.addLayout(vbox, 3)

        # ----------------- Lado Direito (Anotações) -----------------
        right_v = QtWidgets.QVBoxLayout()
        right_v.addWidget(QtWidgets.QLabel("Anotações Manuais"))
        self.comments_list = QtWidgets.QListWidget()
        right_v.addWidget(self.comments_list, 1)

        right_v.addSpacing(10)
        right_v.addWidget(QtWidgets.QLabel("Adicionar Nova Anotação:"))
        self.new_comment_input = QtWidgets.QLineEdit()
        self.new_comment_input.setPlaceholderText(
            "Escreva sua anotação aqui...")
        right_v.addWidget(self.new_comment_input)

        self.btn_add_new_comment = QtWidgets.QPushButton(
            "Adicionar no Tempo Atual")
        self.btn_add_new_comment.clicked.connect(self.add_new_comment)
        right_v.addWidget(self.btn_add_new_comment)

        layout.addLayout(right_v, 1)

        # ----------------- Carregar Dados e Conectar Sinais -----------------

        if self.session and self.session.filename:
            video_path = self.session.filename
            if not os.path.isabs(video_path):
                video_path = os.path.join(config.BASE_DIR, video_path)

            if os.path.isfile(video_path):
                self.player.setSource(QtCore.QUrl.fromLocalFile(video_path))
            else:
                QtWidgets.QMessageBox.warning(
                    self, "Aviso", f"Arquivo de vídeo não encontrado: {video_path}")
        else:
            QtWidgets.QMessageBox.information(
                self, "Info", "Sessão não tem vídeo salvo.")

        self.refresh_comments_list()
        self.load_graph_data()

        self.player.positionChanged.connect(self.on_player_position_changed)
        self.player.durationChanged.connect(self.on_duration_changed)
        self.comments_list.itemClicked.connect(self.on_comment_clicked)

    def set_volume(self, value):
        if hasattr(self, 'audio_output'):
            volume = float(value) / 100.0
            self.audio_output.setVolume(volume)

    def refresh_comments_list(self):
        """Limpa e recarrega a lista de comentários do DB."""
        self.comments_list.clear()

        self.comment_data.clear()
        self.last_comment_index = -1

        self.comments = self.db.query(Comment).filter(
            Comment.session_id == self.session.id).order_by(Comment.time_s.cast(Float)).all()

        for c in self.comments:
            try:
                t = float(c.time_s)
            except Exception:
                t = 0.0

            item = QtWidgets.QListWidgetItem(f"{t:.1f}s — {c.text}")
            item.setData(QtCore.Qt.UserRole, t)
            self.comments_list.addItem(item)

            t_ms = int(t * 1000)
            self.comment_data.append((t_ms, item))

    def add_new_comment(self):
        text = self.new_comment_input.text().strip()
        if not text:
            QtWidgets.QMessageBox.warning(
                self, "Atenção", "O texto da anotação não pode estar vazio.")
            return

        current_time_ms = self.player.position()
        current_time_s_float = current_time_ms / 1000.0

        try:
            new_comment = Comment(
                session_id=self.session.id,
                time_s=str(current_time_s_float),
                text=text
            )
            self.db.add(new_comment)
            self.db.commit()

            self.new_comment_input.clear()
            self.refresh_comments_list()

            self.comments_list.scrollToBottom()

        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Erro de Banco de Dados", f"Não foi possível salvar a anotação: {e}")
            self.db.rollback()

    def load_graph_data(self):
        """Carrega os dados do JSON e plota no gráfico."""
        if not self.session or not self.session.result_file:
            self.plot_widget.setTitle(
                "Sem dados de emoção (JSON não encontrado)")
            return

        json_path = self.session.result_file
        if not os.path.isabs(json_path):
            json_path = os.path.join(config.BASE_DIR, json_path)

        if not os.path.isfile(json_path):
            self.plot_widget.setTitle(
                "Sem dados de emoção (JSON não encontrado)")
            return

        try:
            with open(json_path, 'r') as f:
                results = json.load(f)
        except Exception as e:
            self.plot_widget.setTitle(f"Erro ao ler JSON: {e}")
            return

        if not results:
            self.plot_widget.setTitle("Sem dados de emoção (JSON vazio)")
            return

        labels = config.CLASS_LABELS
        timestamps = []
        data_series = {label: [] for label in labels}

        start_time = results[0].get('time_s')
        if start_time is None:
            self.plot_widget.setTitle(
                "Sem dados de emoção (JSON mal formatado)")
            return

        self.emotion_data.clear()

        for res in results:
            if 'all_preds' not in res or 'time_s' not in res:
                continue

            t = res['time_s'] - start_time
            timestamps.append(t)

            relative_time_ms = int(t * 1000)
            winning_label_en = res.get('label', 'N/A')
            winning_conf = res.get('conf', 0.0)
            display_label = config.TRANSLATION_MAP.get(
                winning_label_en, winning_label_en)
            self.emotion_data.append(
                (relative_time_ms, display_label, winning_conf))

            preds = res['all_preds']
            if len(preds) != len(labels):
                continue

            for i, label in enumerate(labels):
                data_series[label].append(preds[i])

        for i, label_en in enumerate(labels):
            if data_series[label_en]:
                display_label = config.TRANSLATION_MAP.get(label_en, label_en)
                pen_color = self.color_map.get(display_label, 'w')
                self.plot_widget.plot(
                    timestamps,
                    data_series[label_en],
                    pen=pen_color,
                    name=display_label
                )

        self.plot_widget.setTitle("Análise de Emoção")

    @QtCore.Slot(int)
    def on_duration_changed(self, duration_ms):
        """Define o range máximo do slider de progresso."""
        self.seek_slider.setRange(0, duration_ms)

    @QtCore.Slot(int)
    def on_seek_slider_moved(self, position_ms):
        """Define a posição do player quando o usuário arrasta o slider."""
        self.player.setPosition(position_ms)

    @QtCore.Slot(int)
    def on_player_position_changed(self, position_ms):
        """Move o cursor do gráfico, o label, o slider E destaca o comentário."""

        # 1. Atualiza o slider de progresso
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(position_ms)
        self.seek_slider.blockSignals(False)

        # 2. Atualiza o cursor do gráfico
        position_s = position_ms / 1000.0
        self.plot_cursor.setPos(position_s)

        # 3. Atualiza o label da emoção
        self.update_emotion_label(position_ms)

        # 4. Atualiza o destaque do comentário
        self.update_comment_highlight(position_ms)

    def update_emotion_label(self, position_ms):
        """Helper para atualizar o label da emoção."""
        if not self.emotion_data:
            return
        try:
            if self.last_emotion_index > 0 and position_ms < self.emotion_data[self.last_emotion_index][0]:
                self.last_emotion_index = 0
            new_index = self.last_emotion_index
            while (new_index < len(self.emotion_data) - 1 and
                   self.emotion_data[new_index + 1][0] <= position_ms):
                new_index += 1
            self.last_emotion_index = new_index
            _, current_label, current_conf = self.emotion_data[self.last_emotion_index]
            self.current_emotion_label.setText(
                f"{current_label} ({current_conf:.2f})")

            if current_conf > 0.4:
                color = self.color_map.get(current_label, '#FFFFFF')
            else:
                color = "#888888"
            self.current_emotion_label.setStyleSheet(
                f"font-size: 20px; font-weight: bold; color: {
                    color}; background-color: #222; padding: 5px; border-radius: 5px;"
            )
        except Exception as e:
            self.current_emotion_label.setText("...")

    def update_comment_highlight(self, position_ms):
        """Helper para destacar o comentário atual na lista."""
        if not self.comment_data:
            return

        try:
            # Encontra o índice do último comentário ANTES da posição atual
            found_index = -1
            for i, (t_ms, item) in enumerate(self.comment_data):
                if t_ms <= position_ms:
                    found_index = i
                else:
                    break

            # Só atualiza a UI se o item destacado mudou
            if found_index != self.last_comment_index:
                self.last_comment_index = found_index

                if found_index != -1:
                    item_to_highlight = self.comment_data[found_index][1]
                    self.comments_list.setCurrentItem(item_to_highlight)
                    # Rola para o item
                    self.comments_list.scrollToItem(item_to_highlight,
                                                    QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter)
                else:
                    # Nenhum comentário encontrado
                    self.comments_list.clearSelection()

        except Exception as e:
            print(f"Erro ao destacar comentário: {e}")

    def on_comment_clicked(self, item):
        """Pula o vídeo para o tempo da anotação."""
        t = item.data(QtCore.Qt.UserRole)
        self.player.setPosition(int(t * 1000))
        self.player.play()

    def closeEvent(self, event):
        try:
            self.player.stop()
        except Exception:
            pass
        self.db.close()
        event.accept()
