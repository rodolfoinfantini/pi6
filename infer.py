import cv2 as cv
import numpy as np
import argparse
import tensorflow as tf
from ultralytics import YOLO

CLASS_LABELS = ['Angry', 'Fear',
                'Happy', 'Neutral', 'Sad']

MIN_FACE_SIZE = 30  # ignora detecções muito pequenas (pixels)
TOLERANCE = 10  # tolerância para expandir a caixa delimitadora (pixels)


def clamp(v, mn, mx):
    return max(mn, min(mx, v))


def main(args):
    print(f"Carregando modelo YOLO {args.face_model}...")
    detection_model = YOLO(args.face_model)

    print(f"Carregando modelo Keras {args.model}...")
    model = tf.keras.models.load_model(args.model)

    cv.namedWindow("preview", cv.WINDOW_NORMAL)

    print("Iniciando captura de vídeo...")
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Não foi possível abrir a câmera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Falha ao capturar frame.")
            break

        results = detection_model(frame, device=args.device)

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 -= TOLERANCE
            y1 -= TOLERANCE
            x2 += TOLERANCE
            y2 += TOLERANCE
            if (x2 - x1) < (y2 - y1):
                diff_side = ((y2 - y1) - (x2 - x1)) // 2
                x1 -= diff_side
                x2 += diff_side
            else:
                diff_side = ((x2 - x1) - (y2 - y1)) // 2
                y1 -= diff_side
                y2 += diff_side

            h, w = frame.shape[:2]
            x1 = clamp(x1, 0, w - 1)
            x2 = clamp(x2, 0, w - 1)
            y1 = clamp(y1, 0, h - 1)
            y2 = clamp(y2, 0, h - 1)

            if x2 - x1 < MIN_FACE_SIZE or y2 - y1 < MIN_FACE_SIZE:
                continue

            face = frame[y1:y2, x1:x2]

            face = cv.cvtColor(face, cv.COLOR_BGR2RGB)

            face = cv.resize(face, (96, 96), interpolation=cv.INTER_AREA)

            face = face.astype("float32")

            face = np.expand_dims(face, axis=0)

            try:
                preds = model.predict(face, verbose=0)
            except Exception as e:
                print("Erro em model.predict:", e)
                continue

            cls_id = int(np.argmax(preds, axis=1)[0])
            conf = float(preds[0][cls_id])
            label = CLASS_LABELS[cls_id] if cls_id < len(
                CLASS_LABELS) else str(cls_id)

            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv.putText(frame, f"{label} ({conf:.2f})", (x1, max(y1 - 10, 0)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv.LINE_AA)

        cv.imshow("preview", frame)

        # Sai com 'q'
        if cv.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Execução do modelo de detecção de emoções")
    parser.add_argument("--model", type=str, default="best_model_final.h5",
                        help="Modelo treinado (default: best_model_final.h5)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Dispositivo (ex.: 'cuda' ou 'cpu', default: cpu)")
    parser.add_argument("--face_model", type=str, default="yolov8n-face.pt",
                        help="Modelo de rostos YOLO (default: yolov8n-face.pt)")
    args = parser.parse_args()
    main(args)
