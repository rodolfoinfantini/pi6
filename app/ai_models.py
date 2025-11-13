import os
import sys
import tensorflow as tf
from ultralytics import YOLO
import config

# Carrega modelo Keras de classificação
if not os.path.isfile(config.MODEL_PATH):
    print(f"ERRO: modelo Keras não encontrado em: {config.MODEL_PATH}")
    sys.exit(1)

print("Carregando modelo Keras:", config.MODEL_PATH)
model = tf.keras.models.load_model(config.MODEL_PATH)
_, MODEL_H, MODEL_W, MODEL_C = model.input_shape
print("Modelo input shape:", model.input_shape)

# Carrega detector de faces YOLO
detection_model = None
if not os.path.isfile(config.FACE_MODEL_PATH):
    print(f"ERRO: modelo YOLO de face não encontrado em: {
          config.FACE_MODEL_PATH}")
    sys.exit(1)
try:
    print("Carregando YOLO face detector:", config.FACE_MODEL_PATH)
    detection_model = YOLO(config.FACE_MODEL_PATH)
except Exception as e:
    print(f"Falha ao carregar YOLO face model: {e}")
    sys.exit(1)
