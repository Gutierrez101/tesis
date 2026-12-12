import os

# Rutas base
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Rutas específicas
PERSONAS_BASE = os.path.join(DATA_DIR, 'personas_base')
BASE_EMBEDDINGS = os.path.join(DATA_DIR, 'base_personas.pkl')
MODEL_PATH = os.path.join(DATA_DIR, 'osnet_x1_0_imagenet.pth')

# Umbral de identificación POR MODELO (ajústalo con la matriz de confusión de cada uno)
IDENTIFICATION_THRESHOLDS = {
    'osnet_x1_0':        0.70,
    'repvit':            0.70,
    'efficientformerv2': 0.70,
    'fastvit':           0.70,
    'swiftformer':       0.70,
}
DEFAULT_THRESHOLD = 0.70

# Margen mínimo entre la primera y segunda identidad (override REID_MIN_MARGIN).
DEFAULT_IDENTIFICATION_MIN_MARGIN = 0.02

# Pesos de la fusión clásica. HSV depende directamente del color de vestimenta.
CLASSIC_REID_WEIGHTS = {
    'hog': 0.50,
    'lbp': 0.30,
    'hsv': 0.20,
}
CLASSIC_REID_DEFAULT_THRESHOLD = 0.90

# Ruta para visualizaciones
VISUALIZATIONS_DIR = os.path.join(DATA_DIR, 'visualizaciones')

# Crear directorios si no existen
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PERSONAS_BASE, exist_ok=True)
os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)