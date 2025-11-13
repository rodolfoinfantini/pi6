import os

# ----------------- Diretórios -----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "../data/app_qt.db")
VIDEOS_DIR = os.path.join(BASE_DIR, "../data/storage_videos")
RESULTS_DIR = os.path.join(BASE_DIR, "../data/storage_results")

# ----------------- Modelos -----------------
MODEL_PATH = os.path.join(BASE_DIR, "../models/emotion.keras")
FACE_MODEL_PATH = os.path.join(BASE_DIR, "../models/yolov8n-face.pt")

# "cpu" ou "cuda"
DETECTION_DEVICE = "cpu"

# Labels do modelo (mesma ordem do treinamento)
CLASS_LABELS = ['Angry', 'Fear', 'Happy', 'Neutral', 'Sad']

# ----------------- Parâmetros de Detecção -----------------
CONF_THRESH = 0.45
IOU_THRESH = 0.45
MIN_FACE_SIZE = 30  # ignora detecções muito pequenas (pixels)
TOLERANCE = 10      # expandir caixa delimitadora em pixels

# ----------------- Parâmetros da Sessão -----------------
SAMPLE_FPS = 2      # quantos frames por segundo processar (reduz uso de CPU)
SAVE_VIDEO = True   # se True, salva um vídeo com a sessão

# ----------------- Parâmetros de Áudio -----------------
AUDIO_RATE = 44100
AUDIO_CHANNELS = 1
AUDIO_CHUNK_SIZE = 1024
AUDIO_FORMAT = "pyaudio.paInt16"
AUDIO_TEMP_FILE = "temp_audio.wav"

# ----------------- Parâmetros de Vídeo -----------------
VIDEO_TARGET_FPS = 20.0
VIDEO_TEMP_FILE = "temp_video.mp4"

# ----------------- Traduções -----------------
# Mantém os dados em Inglês, traduz apenas na tela
TRANSLATION_MAP = {
    "Angry": "Raiva",
    "Fear": "Medo",
    "Happy": "Feliz",
    "Neutral": "Neutro",
    "Sad": "Triste",
    "N/A": "N/A"
}
