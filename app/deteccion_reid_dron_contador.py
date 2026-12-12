import os
import sys
import cv2
from ultralytics import YOLO
import torch
import pickle
import numpy as np
from feature_extractors import (ALL_MODELS, build_extractor, get_base_path,
                                get_model_name, get_threshold)
from model_comparison import MultiModelEvaluator, resolve_temporal_consensus
from sklearn.metrics.pairwise import cosine_similarity
import time
from collections import defaultdict, deque
from datetime import datetime
import json
import csv
import logging
from config import (
    DATA_DIR, BASE_EMBEDDINGS, VISUALIZATIONS_DIR,
    CLASSIC_REID_WEIGHTS, CLASSIC_REID_DEFAULT_THRESHOLD,
    DEFAULT_IDENTIFICATION_MIN_MARGIN,
)
from visualization_handler import VisualizationHandler, VisualizationConfig

# Reutilizar los descriptores clásicos implementados en el módulo de pruebas.
_TESTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests")
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from extractores_clasicos import (
    ExtractoresClasicos, cargar_base_clasica,
    generar_base as generar_base_clasica,
)

# ============================================================================
# CONFIGURACIÓN DE RE-IDENTIFICACIÓN HÍBRIDA
# ============================================================================
CLASSIC_MODEL_NAME = "hog+lbp+hsv"
CLASSIC_REID_ENABLED = os.environ.get("REID_CLASSIC", "1").strip().lower() not in (
    "0", "false", "no", "off"
)

# ============================================================================
# CONFIGURACIÓN DE LOGGING
# ============================================================================

# Reducir verbosidad de FFmpeg y OpenCV
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'

# Configurar logging para la aplicación
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Suprimir warnings de FFmpeg en stderr
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURACIÓN OPTIMIZADA PARA DRON DJI FPV CON SISTEMA DE CONTEO
# ============================================================================

# Parámetros de conexión de stream
STREAM_RECONNECT_ATTEMPTS = 5  # Intentos de reconexión
STREAM_RECONNECT_DELAY = 2  # Segundos entre intentos
MAX_CONSECUTIVE_FRAME_FAILURES = 30  # Frames fallidos antes de reconectar
STREAM_BUFFER_SIZE = 3  # Tamaño de buffer (menor = menos latencia)

# Parámetros de procesamiento
FRAME_SKIP = 1
SCALE_PERCENT = 60
MIN_CONFIDENCE = 0.4

# Parámetros de Re-identificación
IDENTIFICATION_THRESHOLD = 0.70
REID_UPDATE_INTERVAL = 5
REID_ANALYSIS_SECONDS = 2.0
MIN_REID_MODEL_VOTES = int(os.environ.get("REID_MIN_VOTES", "3"))

# "consensus": acuerdo entre varias arquitecturas.
# "primary": estabilidad temporal del modelo configurado en REID_MODEL.
REID_DECISION_MODE = os.environ.get("REID_DECISION_MODE", "consensus").strip().lower()
if REID_DECISION_MODE not in ("consensus", "primary"):
    raise ValueError("REID_DECISION_MODE debe ser 'consensus' o 'primary'.")
IDENTIFICATION_MIN_MARGIN = float(os.environ.get(
    "REID_MIN_MARGIN", str(DEFAULT_IDENTIFICATION_MIN_MARGIN)
))

# El panel de comparación es opcional; las cinco arquitecturas se usan siempre
# para confirmar la identidad.
ENABLE_MODEL_COMPARISON = os.environ.get('REID_COMPARE', '1') == '1'

# Pruebas en tiempo real (pruebas/monitor_tiempo_real.py): off | eficiencia | completo
# Se configura en pruebas/config_pruebas.py. Por defecto 'off': el sistema funciona como antes.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
# La carpeta de pruebas puede llamarse 'pruebas' o 'tests': se detecta sola
PRUEBAS_PKG = next((p for p in ('pruebas', 'tests')
                    if os.path.isfile(os.path.join(_APP_DIR, p, 'monitor_tiempo_real.py'))), 'pruebas')
PRUEBAS_MODO = os.environ.get('PRUEBAS_MODO', '').strip().lower()
if not PRUEBAS_MODO:                      
    try:
        import importlib
        PRUEBAS_MODO = str(importlib.import_module(f'{PRUEBAS_PKG}.config_pruebas').MODO).strip().lower()
    except Exception:
        PRUEBAS_MODO = 'off'
ENABLE_PRUEBAS = PRUEBAS_MODO in ('eficiencia', 'completo')

# Parámetros de Tracking
TRACK_PERSISTENCE_FRAMES = 15
IOU_THRESHOLD = 0.3
MAX_TRACK_AGE = 30

# Parámetros de Suavizado
SMOOTHING_WINDOW = 5
VOTE_WINDOW = 3

# Visualización
BBOX_THICKNESS = 3
FONT_SCALE = 0.8
CONFIDENCE_BAR_WIDTH = 100

# ============================================================================
# CONFIGURACIÓN DE CONTEO
# ============================================================================

# Sistema de conteo
ENABLE_COUNTING = False  # Activar sistema de conteo
COUNT_UNIQUE_ONLY = True  # Contar solo personas únicas (no repetir)

# Historial y estadísticas
SAVE_STATS_INTERVAL = 60  # Guardar estadísticas cada 60 segundos
EXPORT_FORMAT = "both"  # "csv", "json", "both"
STATS_OUTPUT_DIR = os.path.join(DATA_DIR, "estadisticas")

# Zonas de conteo (opcional)
ENABLE_ZONES = False  # Activar sistema de zonas
ZONES = {
    "zona_entrada": {"x1": 0, "y1": 0, "x2": 400, "y2": 720},
    "zona_central": {"x1": 400, "y1": 0, "x2": 880, "y2": 720},
    "zona_salida": {"x1": 880, "y1": 0, "x2": 1280, "y2": 720}
}

# ============================================================================
# CONFIGURACIÓN DE VISUALIZACIONES (HSV, LBP, HOG)
# ============================================================================

# Sistema de visualizaciones en segundo plano
ENABLE_VISUALIZATIONS = True  # Activar/desactivar sistema completo
VIZ_SAVE_EVERY_N_FRAMES = 30  # Guardar visualizaciones cada N frames
VIZ_MAX_PER_PERSON = 10  # Máximo de visualizaciones por persona
VIZ_ONLY_IDENTIFIED = True  # Solo guardar personas identificadas
VIZ_MIN_CONFIDENCE = 0.6  # Confianza mínima para guardar

# ============================================================================
# CLASE PARA ESTADÍSTICAS Y CONTEO
# ============================================================================

class PeopleCounter:
    """Sistema de conteo y estadísticas de personas"""

    def __init__(self, output_dir=None):
        self.output_dir = output_dir or STATS_OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        # Contadores actuales
        self.current_total = 0
        self.current_identified = 0
        self.current_unknown = 0

        # Contadores de personas únicas
        self.unique_tracks_seen = set()  # IDs de tracks únicos vistos
        self.unique_identified_people = set()  # Nombres únicos identificados
        self.unique_unknown_count = 0  # Personas desconocidas únicas

        # Contadores por zona (si están activadas)
        self.zone_counts = {zone: 0 for zone in ZONES.keys()} if ENABLE_ZONES else {}

        # Historial temporal
        self.history = []
        self.last_save_time = time.time()

        # Estadísticas de sesión
        self.session_start = datetime.now()
        self.total_frames_processed = 0
        self.peak_people = 0
        self.peak_time = None

        # Historial detallado de personas
        self.people_log = []

    def update(self, tracks):
        """Actualiza contadores con tracks actuales"""
        # Reiniciar contadores actuales
        self.current_total = 0
        self.current_identified = 0
        self.current_unknown = 0

        active_tracks = [t for t in tracks
                        if t.is_confirmed() and t.age < TRACK_PERSISTENCE_FRAMES]

        self.current_total = len(active_tracks)

        for track in active_tracks:
            # Agregar a tracks únicos vistos
            self.unique_tracks_seen.add(track.track_id)

            if track.current_identity != "Desconocido":
                self.current_identified += 1
                self.unique_identified_people.add(track.current_identity)
            else:
                self.current_unknown += 1

        # Actualizar pico de personas
        if self.current_total > self.peak_people:
            self.peak_people = self.current_total
            self.peak_time = datetime.now()

    def update_zones(self, tracks):
        """Actualiza contadores por zona"""
        if not ENABLE_ZONES:
            return

        # Reiniciar contadores de zonas
        for zone in self.zone_counts:
            self.zone_counts[zone] = 0

        active_tracks = [t for t in tracks
                        if t.is_confirmed() and t.age < TRACK_PERSISTENCE_FRAMES]

        for track in active_tracks:
            bbox = track.get_smoothed_bbox()
            center_x = (bbox[0] + bbox[2]) // 2
            center_y = (bbox[1] + bbox[3]) // 2

            # Verificar en qué zona está
            for zone_name, zone_coords in ZONES.items():
                if (zone_coords["x1"] <= center_x <= zone_coords["x2"] and
                    zone_coords["y1"] <= center_y <= zone_coords["y2"]):
                    self.zone_counts[zone_name] += 1
                    break

    def log_detection(self, track_id, identity, confidence, timestamp):
        """Registra detección individual para análisis posterior"""
        self.people_log.append({
            "timestamp": timestamp.isoformat(),
            "track_id": int(track_id),
            "identity": identity,
            "confidence": float(confidence)
        })

    def add_to_history(self):
        """Agrega snapshot actual al historial"""
        self.history.append({
            "timestamp": datetime.now().isoformat(),
            "total": self.current_total,
            "identified": self.current_identified,
            "unknown": self.current_unknown,
            "zones": self.zone_counts.copy() if ENABLE_ZONES else {}
        })

    def get_unique_unknown_count(self):
        """Calcula personas desconocidas únicas"""
        # Personas desconocidas únicas = tracks únicos - personas identificadas únicas
        return max(0, len(self.unique_tracks_seen) - len(self.unique_identified_people))

    def get_stats_summary(self):
        """Retorna resumen de estadísticas"""
        session_duration = (datetime.now() - self.session_start).total_seconds()

        return {
            "session": {
                "start_time": self.session_start.isoformat(),
                "duration_seconds": session_duration,
                "frames_processed": self.total_frames_processed
            },
            "current": {
                "total_people": self.current_total,
                "identified": self.current_identified,
                "unknown": self.current_unknown,
                "zones": self.zone_counts if ENABLE_ZONES else {}
            },
            "unique": {
                "total_unique_tracks": len(self.unique_tracks_seen),
                "unique_identified_people": len(self.unique_identified_people),
                "identified_names": list(self.unique_identified_people),
                "unique_unknown": self.get_unique_unknown_count()
            },
            "peak": {
                "max_people_at_once": self.peak_people,
                "peak_time": self.peak_time.isoformat() if self.peak_time else None
            }
        }

    def convert_to_serializable(self, obj):
        """Convierte tipos numpy a tipos nativos de Python para JSON"""
        if isinstance(obj, dict):
            return {key: self.convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    def save_stats(self, format="both"):
        """Guarda estadísticas en archivo"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stats = self.get_stats_summary()

        if format in ["json", "both"]:
            json_path = os.path.join(self.output_dir, f"stats_{timestamp}.json")

            # Convertir datos a tipos serializables
            data_to_save = {
                "summary": self.convert_to_serializable(stats),
                "history": self.convert_to_serializable(self.history),
                "people_log": self.convert_to_serializable(self.people_log)
            }

            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data_to_save, f, indent=2, ensure_ascii=False)
            print(f"📊 Estadísticas guardadas: {json_path}")

        if format in ["csv", "both"]:
            csv_path = os.path.join(self.output_dir, f"stats_{timestamp}.csv")
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Métrica", "Valor"
                ])
                writer.writerow(["Total en área actual", stats["current"]["total_people"]])
                writer.writerow(["Identificados actual", stats["current"]["identified"]])
                writer.writerow(["Desconocidos actual", stats["current"]["unknown"]])
                writer.writerow(["Total personas únicas vistas", stats["unique"]["total_unique_tracks"]])
                writer.writerow(["Personas identificadas únicas", stats["unique"]["unique_identified_people"]])
                writer.writerow(["Personas desconocidas únicas", stats["unique"]["unique_unknown"]])
                writer.writerow(["Pico de personas simultáneas", stats["peak"]["max_people_at_once"]])
                writer.writerow(["Duración sesión (seg)", int(stats["session"]["duration_seconds"])])
            print(f"📊 CSV guardado: {csv_path}")

    def should_save(self):
        """Verifica si es momento de guardar estadísticas"""
        return (time.time() - self.last_save_time) >= SAVE_STATS_INTERVAL

    def mark_saved(self):
        """Marca timestamp de última guardada"""
        self.last_save_time = time.time()

# ============================================================================
# CLASE PARA TRACKING DE PERSONAS
# ============================================================================

class PersonTrack:
    """Representa un track de una persona a través de múltiples frames"""
    _next_id = 1

    def __init__(self, bbox, frame_id):
        self.track_id = PersonTrack._next_id
        PersonTrack._next_id += 1
        self.bbox = bbox
        self.bbox_history = deque([bbox], maxlen=SMOOTHING_WINDOW)
        self.identities = deque(maxlen=VOTE_WINDOW)
        self.confidence_scores = deque(maxlen=VOTE_WINDOW)
        self.current_identity = "Desconocido"
        self.current_confidence = 0.0
        self.age = 0
        self.total_frames = 0
        self.last_seen_frame = frame_id
        self.last_reid_frame = frame_id
        self.reid_analysis_started_at = None
        self.reid_analysis_samples = []
        self.reid_analysis_complete = False
        self.color = self._generate_color()
        self.first_detection_time = datetime.now()

    def _generate_color(self):
        np.random.seed(self.track_id)
        return tuple(map(int, np.random.randint(100, 255, 3)))

    def update(self, bbox, frame_id):
        self.bbox = bbox
        self.bbox_history.append(bbox)
        self.age = 0
        self.total_frames += 1
        self.last_seen_frame = frame_id

    def update_identity(self, identity, confidence, frame_id):
        self.identities.append(identity)
        self.confidence_scores.append(confidence)
        self.last_reid_frame = frame_id
        if len(self.identities) > 0:
            identity_counts = defaultdict(int)
            for ident in self.identities:
                identity_counts[ident] += 1
            self.current_identity = max(identity_counts.items(), key=lambda x: x[1])[0]
            self.current_confidence = float(np.mean(list(self.confidence_scores)))

    def get_smoothed_bbox(self):
        if len(self.bbox_history) == 0:
            return self.bbox
        bboxes = np.array(list(self.bbox_history))
        smoothed = np.mean(bboxes, axis=0).astype(int)
        return tuple(smoothed)

    def increment_age(self):
        self.age += 1

    def is_confirmed(self):
        return self.total_frames >= 3

    def is_alive(self):
        return self.age < MAX_TRACK_AGE

# ============================================================================
# FUNCIONES DE TRACKING
# ============================================================================

def calculate_iou(bbox1, bbox2):
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0

def match_detections_to_tracks(detections, tracks):
    if len(tracks) == 0:
        return [], list(range(len(detections))), []
    if len(detections) == 0:
        return [], [], list(range(len(tracks)))

    iou_matrix = np.zeros((len(detections), len(tracks)))
    for d_idx, det_bbox in enumerate(detections):
        for t_idx, track in enumerate(tracks):
            iou_matrix[d_idx, t_idx] = calculate_iou(det_bbox, track.bbox)

    matched = []
    unmatched_detections = list(range(len(detections)))
    unmatched_tracks = list(range(len(tracks)))

    while True:
        if len(unmatched_detections) == 0 or len(unmatched_tracks) == 0:
            break
        max_iou = 0
        max_det_idx = -1
        max_track_idx = -1
        for d_idx in unmatched_detections:
            for t_idx in unmatched_tracks:
                if iou_matrix[d_idx, t_idx] > max_iou:
                    max_iou = iou_matrix[d_idx, t_idx]
                    max_det_idx = d_idx
                    max_track_idx = t_idx
        if max_iou >= IOU_THRESHOLD:
            matched.append((max_det_idx, max_track_idx))
            unmatched_detections.remove(max_det_idx)
            unmatched_tracks.remove(max_track_idx)
        else:
            break

    return matched, unmatched_detections, unmatched_tracks

def identificar(embedding, base, threshold=IDENTIFICATION_THRESHOLD):
    """Compara contra la galería y aplica umbral + margen entre top-1 y top-2."""
    if not base:
        return "Desconocido", 0.0
    emb_np = embedding.detach().cpu().numpy() if hasattr(embedding, "detach") else np.asarray(embedding)
    base_embs = np.asarray([p["embedding"] for p in base], dtype=np.float32)
    similarities = cosine_similarity([emb_np], base_embs)[0]
    order = np.argsort(similarities)[::-1]
    best_idx = int(order[0])
    best_score = float(similarities[best_idx])
    margin = best_score - float(similarities[order[1]]) if len(order) > 1 else 1.0
    if best_score >= float(threshold) and margin >= IDENTIFICATION_MIN_MARGIN:
        return base[best_idx]["nombre"], best_score
    return "Desconocido", best_score


def cargar_umbral_clasico():
    """Lee el umbral guardado por tests/extractores_clasicos.py --evaluar."""
    override = os.environ.get("REID_CLASSIC_THRESHOLD")
    if override not in (None, ""):
        return float(override)
    ruta = os.path.join(DATA_DIR, "umbrales_clasicos.json")
    if os.path.isfile(ruta):
        try:
            with open(ruta, "r", encoding="utf-8") as archivo:
                umbrales = json.load(archivo)
            valor = umbrales.get(CLASSIC_MODEL_NAME)
            if valor is not None:
                return float(valor)
        except (OSError, ValueError, TypeError) as error:
            logger.warning("No se pudo leer %s: %s", ruta, error)
    return float(CLASSIC_REID_DEFAULT_THRESHOLD)


def resolver_identidad(samples, voting_models):
    """Aplica la política configurada; primary es diagnóstico, no accuracy."""
    if REID_DECISION_MODE == "primary":
        return resolve_temporal_consensus(
            samples, model_names=[get_model_name()], min_votes=1)
    return resolve_temporal_consensus(
        samples, model_names=voting_models, min_votes=MIN_REID_MODEL_VOTES)


def identificar_clasico(crop, base_clasica, extractor_clasico, threshold):
    """Compara HOG, LBP y HSV y combina sus similitudes por persona."""
    descriptores = extractor_clasico.descriptores(crop)
    similitudes = base_clasica.sims(descriptores)
    pesos = {k: float(CLASSIC_REID_WEIGHTS[k]) for k in ("hog", "lbp", "hsv")}
    suma_pesos = sum(pesos.values())
    if suma_pesos <= 0:
        raise ValueError("Los pesos HOG/LBP/HSV deben sumar más de cero.")
    pesos = {k: v / suma_pesos for k, v in pesos.items()}
    puntuaciones = (
        pesos["hog"] * np.asarray(similitudes["hog"], dtype=np.float32) +
        pesos["lbp"] * np.asarray(similitudes["lbp"], dtype=np.float32) +
        pesos["hsv"] * np.asarray(similitudes["hsv"], dtype=np.float32)
    )
    if puntuaciones.size != len(base_clasica.nombres):
        raise ValueError("La base clásica no coincide con sus etiquetas.")
    mejor_idx = int(np.argmax(puntuaciones))
    mejor_score = float(puntuaciones[mejor_idx])
    identidad = base_clasica.nombres[mejor_idx] if mejor_score >= float(threshold) else "Desconocido"
    return identidad, mejor_score

# ============================================================================
# VISUALIZACIÓN MEJORADA CON CONTADORES
# ============================================================================

def draw_track_info(frame, track, show_confidence_bar=True):
    """Dibuja información del track"""
    bbox = track.get_smoothed_bbox()
    x1, y1, x2, y2 = bbox

    if not track.reid_analysis_complete:
        elapsed = (0.0 if track.reid_analysis_started_at is None else
                   time.monotonic() - track.reid_analysis_started_at)
        label = (f"ID:{track.track_id} - Analizando "
                 f"{min(elapsed, REID_ANALYSIS_SECONDS):.1f}/{REID_ANALYSIS_SECONDS:.1f}s")
        color = (0, 165, 255)
    elif track.current_identity != "Desconocido":
        color = (0, 255, 0)
        label = f"{track.current_identity}"
    else:
        color = (0, 165, 255)
        label = f"ID:{track.track_id} - Desconocido"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BBOX_THICKNESS)

    conf_text = f" ({track.current_confidence:.2f})"
    full_label = label + conf_text

    # Etiqueta compacta y limitada al frame.
    label_scale, label_thickness = 0.55, 1
    (text_width, text_height), baseline = cv2.getTextSize(
        full_label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, label_thickness
    )
    label_x = max(0, min(x1, frame.shape[1] - text_width - 4))
    label_y = max(text_height + 8, y1 - 4)
    cv2.rectangle(frame,
                  (label_x, label_y - text_height - 7),
                  (label_x + text_width + 6, label_y + 2),
                  color, -1)
    cv2.putText(frame, full_label, (label_x + 3, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, label_scale, (0, 0, 0), label_thickness)

    if show_confidence_bar and track.current_identity != "Desconocido":
        bar_height = 8
        bar_y = y2 + 5
        cv2.rectangle(frame, (x1, bar_y),
                      (x1 + CONFIDENCE_BAR_WIDTH, bar_y + bar_height),
                      (100, 100, 100), -1)
        conf_width = int(CONFIDENCE_BAR_WIDTH * track.current_confidence)
        conf_color = (0, int(255 * track.current_confidence),
                      int(255 * (1 - track.current_confidence)))
        cv2.rectangle(frame, (x1, bar_y),
                      (x1 + conf_width, bar_y + bar_height),
                      conf_color, -1)

def draw_zones(frame):
    """Dibuja zonas de conteo en el frame"""
    if not ENABLE_ZONES:
        return

    colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]

    for i, (zone_name, coords) in enumerate(ZONES.items()):
        color = colors[i % len(colors)]
        # Dibujar rectángulo semitransparente
        overlay = frame.copy()
        cv2.rectangle(overlay,
                     (coords["x1"], coords["y1"]),
                     (coords["x2"], coords["y2"]),
                     color, -1)
        cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)

        # Dibujar borde
        cv2.rectangle(frame,
                     (coords["x1"], coords["y1"]),
                     (coords["x2"], coords["y2"]),
                     color, 2)

        # Etiqueta de zona
        cv2.putText(frame, zone_name,
                   (coords["x1"] + 10, coords["y1"] + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def draw_counting_panel(frame, counter, fps):
    """Dibuja panel de conteo y estadísticas"""
    panel_width = 350
    panel_height = 450 if ENABLE_ZONES else 350
    panel_x = frame.shape[1] - panel_width - 10
    panel_y = 10

    # Fondo del panel
    overlay = frame.copy()
    cv2.rectangle(overlay,
                 (panel_x, panel_y),
                 (panel_x + panel_width, panel_y + panel_height),
                 (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Borde del panel
    cv2.rectangle(frame,
                 (panel_x, panel_y),
                 (panel_x + panel_width, panel_y + panel_height),
                 (255, 255, 255), 2)

    # Título
    title_y = panel_y + 30
    cv2.putText(frame, "CONTEO DE PERSONAS",
               (panel_x + 10, title_y),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Línea separadora
    cv2.line(frame,
            (panel_x + 10, title_y + 10),
            (panel_x + panel_width - 10, title_y + 10),
            (255, 255, 255), 1)

    # Información actual
    y_offset = title_y + 40

    stats = [
        ("EN AREA ACTUAL:", ""),
        (f"  Total:", f"{counter.current_total}", (255, 255, 255)),
        (f"  Identificados:", f"{counter.current_identified}", (0, 255, 0)),
        (f"  Desconocidos:", f"{counter.current_unknown}", (0, 165, 255)),
        ("", ""),
        ("PERSONAS UNICAS:", ""),
        (f"  Total vistas:", f"{len(counter.unique_tracks_seen)}", (255, 255, 255)),
        (f"  Identificadas:", f"{len(counter.unique_identified_people)}", (0, 255, 0)),
        (f"  Desconocidas:", f"{counter.get_unique_unknown_count()}", (0, 165, 255)),
        ("", ""),
        ("ESTADISTICAS:", ""),
        (f"  FPS:", f"{fps:.1f}", (255, 255, 255)),
        (f"  Pico personas:", f"{counter.peak_people}", (255, 200, 0)),
    ]

    for stat in stats:
        if len(stat) == 2:  # Línea vacía o título
            label, value = stat
            color = (255, 255, 255)
        else:
            label, value, color = stat

        # Etiqueta
        cv2.putText(frame, label,
                   (panel_x + 15, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Valor (si existe)
        if value:
            cv2.putText(frame, str(value),
                       (panel_x + panel_width - 80, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        y_offset += 25

    # Conteo por zonas (si está activo)
    if ENABLE_ZONES:
        y_offset += 10
        cv2.putText(frame, "CONTEO POR ZONAS:",
                   (panel_x + 15, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += 25

        for zone_name, count in counter.zone_counts.items():
            cv2.putText(frame, f"  {zone_name}:",
                       (panel_x + 15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, str(count),
                       (panel_x + panel_width - 80, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            y_offset += 25


# ============================================================================
# INTERFAZ: CÁMARA Y PANEL LATERAL INDEPENDIENTES
# ============================================================================
DASHBOARD_WIDTH = 1600
DASHBOARD_HEIGHT = 900
DASHBOARD_SIDEBAR_WIDTH = 440


def _dashboard_text(canvas, text, x, y, scale=0.48, color=(225, 230, 235),
                    thickness=1, max_width=None):
    text = str(text)
    if max_width:
        while text and cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > max_width:
            text = text[:-2] + "…"
    cv2.putText(canvas, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def render_dashboard(frame, counter, fps, comparador, show_models, tracks,
                     decision_mode, primary_model, classic_enabled):
    """Muestra el video sin paneles encima y concentra estadísticas en una barra lateral."""
    width, height = DASHBOARD_WIDTH, DASHBOARD_HEIGHT
    sidebar_w = DASHBOARD_SIDEBAR_WIDTH
    video_w = width - sidebar_w
    canvas = np.full((height, width, 3), (13, 17, 23), dtype=np.uint8)

    fh, fw = frame.shape[:2]
    scale = min(video_w / max(fw, 1), height / max(fh, 1))
    rw, rh = max(1, int(fw * scale)), max(1, int(fh * scale))
    resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    vx, vy = (video_w - rw) // 2, (height - rh) // 2
    canvas[vy:vy + rh, vx:vx + rw] = resized
    cv2.rectangle(canvas, (0, 0), (video_w - 1, height - 1), (60, 70, 82), 1)

    sx = video_w
    cv2.rectangle(canvas, (sx, 0), (width, height), (20, 25, 33), -1)
    x, content_w = sx + 22, sidebar_w - 44

    _dashboard_text(canvas, "UAV / RE-IDENTIFICACION", x, 42, 0.63, (245, 248, 252), 2)
    _dashboard_text(canvas, "Deteccion de personas y analisis de identidad",
                    x, 68, 0.37, (150, 163, 178), 1)
    cv2.line(canvas, (x, 88), (width - 20, 88), (65, 76, 90), 1)

    _dashboard_text(canvas, "ESTADO DEL SISTEMA", x, 119, 0.43, (115, 194, 255), 1)
    _dashboard_text(canvas, f"Modelo: {primary_model}", x, 147, 0.45, (232, 237, 243), 1)
    _dashboard_text(canvas, f"Decision: {decision_mode.upper()}", x, 172, 0.42, (232, 237, 243), 1)
    _dashboard_text(canvas, f"HOG / LBP / HSV: {'ACTIVO' if classic_enabled else 'INACTIVO'}",
                    x, 197, 0.40, (120, 220, 160) if classic_enabled else (170, 170, 170), 1)

    _dashboard_text(canvas, "PERSONAS EN AREA", x, 235, 0.43, (115, 194, 255), 1)
    gap = 8
    card_w = (content_w - 2 * gap) // 3
    cards = [
        ("TOTAL", counter.current_total, (235, 240, 246)),
        ("ID", counter.current_identified, (70, 220, 125)),
        ("NO ID", counter.current_unknown, (40, 170, 255)),
    ]
    for i, (label, value, color) in enumerate(cards):
        cx = x + i * (card_w + gap)
        cv2.rectangle(canvas, (cx, 249), (cx + card_w, 319), (34, 42, 53), -1)
        cv2.rectangle(canvas, (cx, 249), (cx + card_w, 319), (65, 78, 94), 1)
        _dashboard_text(canvas, label, cx + 10, 270, 0.34, (155, 168, 182), 1)
        _dashboard_text(canvas, value, cx + 10, 304, 0.88, color, 2)

    _dashboard_text(canvas, "FPS", x, 348, 0.37, (155, 168, 182), 1)
    _dashboard_text(canvas, f"{fps:.1f}", x + 58, 348, 0.43, (235, 240, 246), 1)
    _dashboard_text(canvas, "Pico", x + 145, 348, 0.37, (155, 168, 182), 1)
    _dashboard_text(canvas, counter.peak_people, x + 190, 348, 0.43, (235, 240, 246), 1)
    _dashboard_text(canvas, "Tracks", x + 275, 348, 0.37, (155, 168, 182), 1)
    _dashboard_text(canvas, len(counter.unique_tracks_seen), x + 335, 348, 0.43, (235, 240, 246), 1)

    cv2.line(canvas, (x, 370), (width - 20, 370), (65, 76, 90), 1)
    _dashboard_text(canvas, "TRACKS DETECTADOS", x, 400, 0.43, (115, 194, 255), 1)
    active = [t for t in tracks if t.is_confirmed() and t.age < TRACK_PERSISTENCE_FRAMES]
    if not active:
        _dashboard_text(canvas, "No hay personas confirmadas", x, 430, 0.39,
                        (145, 155, 168), 1)
    else:
        for i, track in enumerate(active[:4]):
            yy = 430 + i * 27
            identity = track.current_identity
            color = (80, 220, 130) if identity != "Desconocido" else (40, 170, 255)
            _dashboard_text(canvas, f"#{track.track_id}", x, yy, 0.40, (180, 190, 202), 1)
            _dashboard_text(canvas, identity, x + 55, yy, 0.40, color, 1,
                            max_width=content_w - 145)
            _dashboard_text(canvas, f"{track.current_confidence:.2f}",
                            width - 85, yy, 0.40, color, 1)

    cv2.line(canvas, (x, 550), (width - 20, 550), (65, 76, 90), 1)
    if show_models and comparador is not None:
        _dashboard_text(canvas, "COMPARACION DE MODELOS", x, 580, 0.43,
                        (115, 194, 255), 1)
        _dashboard_text(canvas, "MODELO", x, 608, 0.33, (150, 164, 180), 1)
        _dashboard_text(canvas, "PASA", x + 155, 608, 0.33, (150, 164, 180), 1)
        _dashboard_text(canvas, "SIM", x + 235, 608, 0.33, (150, 164, 180), 1)
        _dashboard_text(canvas, "ms", x + 315, 608, 0.33, (150, 164, 180), 1)
        for i, row in enumerate(comparador.summary()[:6]):
            yy = 638 + i * 31
            name = row["modelo"].replace(" (principal)", "*")
            selected = row["modelo"].replace(" (principal)", "") == primary_model
            color = (255, 220, 110) if selected else (215, 222, 231)
            ms = "-" if row["ms_medio"] is None else f"{row['ms_medio']:.0f}"
            _dashboard_text(canvas, name, x, yy, 0.36, color, 1, max_width=145)
            _dashboard_text(canvas, f"{row['pct_identificadas']:.0f}%", x + 155, yy, 0.36, color, 1)
            _dashboard_text(canvas, f"{row['conf_media']:.2f}", x + 235, yy, 0.36, color, 1)
            _dashboard_text(canvas, ms, x + 315, yy, 0.36, color, 1)
        _dashboard_text(canvas, "%PASA = supera umbral y margen; no es accuracy.",
                        x, 834, 0.30, (160, 172, 186), 1)
        _dashboard_text(canvas, "La exactitud requiere etiquetas reales.", x, 854,
                        0.32, (160, 172, 186), 1)
    else:
        _dashboard_text(canvas, "Comparacion oculta (tecla M)", x, 590, 0.38,
                        (145, 155, 168), 1)

    cv2.rectangle(canvas, (0, height - 32), (video_w - 1, height - 1), (15, 20, 27), -1)
    _dashboard_text(canvas, "Q Salir   S Guardar   R Reiniciar   M Modelos   V Visualizaciones",
                    16, height - 10, 0.38, (205, 214, 224), 1, max_width=video_w - 30)
    return canvas

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("="*70)
    print("🚁 SISTEMA DE RE-IDENTIFICACIÓN CON CONTEO - DRON DJI FPV")
    print("="*70)

    cv2.namedWindow('ReID + Contador', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('ReID + Contador', DASHBOARD_WIDTH, DASHBOARD_HEIGHT)

    # Cargar YOLO
    print("\n📦 Cargando YOLO...")
    model = YOLO("yolov8n.pt")
    model.conf = MIN_CONFIDENCE
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    print(f"✅ YOLO en {device}")

    # Cargar extractor
    print(f"\n🧠 Cargando extractor ({get_model_name()})...")
    extractor = build_extractor(device=device)
    print("✅ Extractor cargado")

    # Cargar base profunda principal.
    ruta_base_principal = get_base_path()
    if not os.path.isfile(ruta_base_principal):
        logger.error("No existe %s. Ejecuta python generar_todas_las_bases.py", ruta_base_principal)
        return
    print(f"\n📚 Cargando base profunda ({get_model_name()})...")
    with open(ruta_base_principal, "rb") as f:
        base = pickle.load(f)
    if not base:
        logger.error("La base profunda está vacía: %s", ruta_base_principal)
        return
    print(f"✅ Base profunda: {len(base)} persona(s)")
    umbral_principal = float(os.environ.get("REID_THRESHOLD", get_threshold()))
    logger.info(
        "Decisión Re-ID: modo=%s | modelo=%s | umbral=%.3f | margen=%.3f",
        REID_DECISION_MODE, get_model_name(), umbral_principal, IDENTIFICATION_MIN_MARGIN
    )
    if len(base) == 1:
        logger.warning(
            "La galería contiene una sola identidad. No es posible evaluar el rechazo "
            "de desconocidos con una única clase; añade varias identidades."
        )

    # Cargar o generar galería HOG/LBP/HSV desde las mismas carpetas.
    base_clasica = extractor_clasico = None
    umbral_clasico = None
    if CLASSIC_REID_ENABLED:
        try:
            print("\n🎨 Cargando base clásica HOG/LBP/HSV...")
            base_clasica = cargar_base_clasica()
            if base_clasica is None:
                print("   No existe base_extractores.pkl; generando desde personas_base...")
                generar_base_clasica()
                base_clasica = cargar_base_clasica()
            if base_clasica is None:
                raise RuntimeError("No se pudo crear/cargar data/base_extractores.pkl")

            nombres_profundos = {p["nombre"] for p in base}
            if nombres_profundos != set(base_clasica.nombres):
                print("   ⚠️ Etiquetas distintas; regenerando galería clásica...")
                generar_base_clasica()
                base_clasica = cargar_base_clasica()
            if base_clasica is None or nombres_profundos != set(base_clasica.nombres):
                raise RuntimeError("Las galerías no contienen las mismas etiquetas. Regenera todas las bases.")

            extractor_clasico = ExtractoresClasicos()
            umbral_clasico = cargar_umbral_clasico()
            print(f"✅ HOG/LBP/HSV: {len(base_clasica.nombres)} personas, "
                  f"pesos={CLASSIC_REID_WEIGHTS}, umbral={umbral_clasico:.3f}")
        except Exception as error:
            logger.warning("HOG/LBP/HSV desactivado por error: %s: %s", type(error).__name__, error)
            base_clasica = extractor_clasico = None

    # Las arquitecturas auxiliares son opcionales: una falla de pesos o checkpoint
    # no debe detener las demás modalidades que sí pudieron inicializarse.
    comparador = MultiModelEvaluator(
        primary_name=get_model_name(),
        primary_base=base,
        device=device,
        output_dir=STATS_OUTPUT_DIR,
        require_all_models=False,
    )

    # Solo se consideran en el consenso las arquitecturas que se cargaron.
    voting_models = list(comparador.slots.keys())
    if base_clasica is not None:
        voting_models.append(CLASSIC_MODEL_NAME)

    # Monitor de pruebas en tiempo real
    monitor = None
    if ENABLE_PRUEBAS:
        import importlib
        MonitorPruebas = importlib.import_module(f'{PRUEBAS_PKG}.monitor_tiempo_real').MonitorPruebas
        monitor = MonitorPruebas(modo=PRUEBAS_MODO, primary_name=get_model_name(), primary_base=base,
                                 device=device, window='ReID + Contador',
                                 external_deep_models=True)
        cv2.setMouseCallback('ReID + Contador', monitor.on_mouse)

    show_cmp_panel = ENABLE_MODEL_COMPARISON

    # Inicializar contador
    counter = PeopleCounter()
    print(f"📊 Sistema de conteo activado")
    print(f"📁 Estadísticas se guardarán en: {counter.output_dir}")

    # Inicializar sistema de visualizaciones
    viz_handler = None
    if ENABLE_VISUALIZATIONS:
        print(f"\n🎨 Inicializando sistema de visualizaciones...")
        viz_config = VisualizationConfig(VISUALIZATIONS_DIR)
        viz_config.ENABLE_VISUALIZATIONS = ENABLE_VISUALIZATIONS
        viz_config.SAVE_EVERY_N_FRAMES = VIZ_SAVE_EVERY_N_FRAMES
        viz_config.MAX_SAVES_PER_PERSON = VIZ_MAX_PER_PERSON
        viz_config.SAVE_ONLY_IDENTIFIED = VIZ_ONLY_IDENTIFIED
        viz_config.MIN_CONFIDENCE_SAVE = VIZ_MIN_CONFIDENCE

        viz_handler = VisualizationHandler(VISUALIZATIONS_DIR, config=viz_config)
        viz_handler.start()
        print(f"✅ Visualizaciones HSV, LBP, HOG activadas")
        print(f"📁 Visualizaciones en: {VISUALIZATIONS_DIR}")
    else:
        print(f"\n⚪ Sistema de visualizaciones desactivado")

    # Conectar stream con configuración robusta
    print("\n🎥 Conectando a stream RTMP...")
    rtmp_url = os.getenv(
        "RTMP_URL",
        "rtmp://192.168.137.233:1935/live/stream"
    )

    def connect_to_stream(url, max_retries=STREAM_RECONNECT_ATTEMPTS):
        """Conecta al stream RTMP con parámetros optimizados para manejar pérdida de paquetes"""
        for attempt in range(max_retries):
            logger.info(f"Intento de conexión {attempt + 1}/{max_retries}...")

            try:
                # Configuración de OpenCV con parámetros FFmpeg
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

                # Parámetros para manejar streams inestables
                cap.set(cv2.CAP_PROP_BUFFERSIZE, STREAM_BUFFER_SIZE)
                cap.set(cv2.CAP_PROP_FPS, 30)

                # Opciones FFmpeg para manejar errores de stream
                os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = (
                    'rtsp_transport;udp|'
                    'max_delay;500000|'  # 500ms max delay
                    'reorder_queue_size;0|'  # Sin reordenamiento
                    'fflags;nobuffer|'  # Sin buffer extra
                    'flags;low_delay|'  # Baja latencia
                    'analyzeduration;1000000|'  # 1 segundo análisis
                    'probesize;1000000|'  # 1MB probe
                    'err_detect;ignore_err'  # Ignorar errores menores de decodificación
                )

                if cap.isOpened():
                    # Verificar que podemos leer al menos un frame
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None and test_frame.size > 0:
                        logger.info("✅ Conexión exitosa al stream")
                        return cap
                    else:
                        logger.warning("Conexión abierta pero no hay frames válidos")
                        cap.release()
                else:
                    logger.warning("No se pudo abrir la conexión")

            except Exception as e:
                logger.error(f"Error al conectar: {e}")

            if attempt < max_retries - 1:
                wait_time = STREAM_RECONNECT_DELAY * (attempt + 1)
                logger.info(f"Esperando {wait_time}s antes de reintentar...")
                time.sleep(wait_time)

        logger.error("No se pudo conectar al stream después de múltiples intentos")
        return None

    cap = connect_to_stream(rtmp_url)

    if cap is None:
        print("⚠️ No se pudo conectar a RTMP después de varios intentos. Probando con webcam...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ No se pudo conectar")
            return

    print("✅ Stream conectado")
    print("\n" + "="*70)
    print("🚀 INICIANDO DETECCIÓN Y CONTEO")
    print("="*70)
    print(f"🔎 Ventana temporal: {REID_ANALYSIS_SECONDS:.0f}s")
    print(f"🧭 Decisión: {REID_DECISION_MODE} | Modelo principal: {get_model_name()}")
    if REID_DECISION_MODE == "consensus":
        print(f"   Requiere {MIN_REID_MODEL_VOTES} votos entre {len(voting_models)} modalidades.")
    else:
        print("   Usa el modelo principal y su estabilidad temporal.")
    print("⌨️  Controles:")
    print("   - 'q': Salir (guarda estadísticas)")
    print("   - 's': Guardar estadísticas ahora")
    print("   - 'r': Reset contadores")
    if ENABLE_MODEL_COMPARISON:
        print("   - 'm': Mostrar/ocultar panel de comparación de modelos")
    print("   - 'v': Ver estadísticas de visualizaciones" if ENABLE_VISUALIZATIONS else "")
    print()

    # Variables
    tracks = []
    frame_count = 0
    fps = 0
    fps_counter = 0
    fps_start_time = time.time()

    # Control de reconexión
    consecutive_read_failures = 0
    last_valid_frame_time = time.time()
    total_reconnections = 0

    while True:
        if monitor:
            monitor.iter_inicio()
        ret, frame = cap.read()
        if monitor:
            monitor.lectura(ret and frame is not None)

        # Manejo de errores de lectura con reconexión
        if not ret or frame is None:
            consecutive_read_failures += 1

            # Si llevamos mucho tiempo sin frames válidos, intentar reconectar
            if consecutive_read_failures >= MAX_CONSECUTIVE_FRAME_FAILURES:
                logger.warning(f"{consecutive_read_failures} frames fallidos consecutivos. Iniciando reconexión...")
                total_reconnections += 1
                if monitor:
                    monitor.on_reconexion()

                cap.release()
                cap = connect_to_stream(rtmp_url)

                if cap is None:
                    logger.error("No se pudo reconectar. Finalizando...")
                    break

                consecutive_read_failures = 0
                logger.info(f"Reconexión #{total_reconnections} exitosa")
                continue

            # Esperar un poco antes del siguiente intento
            time.sleep(0.01)
            continue

        # Frame válido recibido
        if consecutive_read_failures > 0:
            logger.info(f"Stream recuperado después de {consecutive_read_failures} frames fallidos")
        consecutive_read_failures = 0
        last_valid_frame_time = time.time()

        # Verificar que el frame tenga datos válidos
        if frame.size == 0 or frame.shape[0] < 10 or frame.shape[1] < 10:
            continue

        frame_count += 1
        fps_counter += 1
        counter.total_frames_processed += 1

        # Procesamiento
        original_frame = frame.copy()
        if monitor:
            monitor.on_frame(original_frame)

        if SCALE_PERCENT != 100:
            width = int(frame.shape[1] * SCALE_PERCENT / 100)
            height = int(frame.shape[0] * SCALE_PERCENT / 100)
            frame_small = cv2.resize(frame, (width, height))
            scale_factor = 100 / SCALE_PERCENT
        else:
            frame_small = frame
            scale_factor = 1.0

        process_this_frame = (frame_count % FRAME_SKIP == 0)

        if process_this_frame:
            try:
                _t_det = time.perf_counter()
                results = model(frame_small, verbose=False, imgsz=640)
                detections = []
                detection_crops = []

                for r in results:
                    for box in r.boxes:
                        if int(box.cls[0]) == 0:
                            conf = float(box.conf[0])
                            if conf >= MIN_CONFIDENCE:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                if scale_factor != 1.0:
                                    x1, y1 = int(x1 * scale_factor), int(y1 * scale_factor)
                                    x2, y2 = int(x2 * scale_factor), int(y2 * scale_factor)
                                x1, y1 = max(0, x1), max(0, y1)
                                x2 = min(original_frame.shape[1], x2)
                                y2 = min(original_frame.shape[0], y2)
                                if x2 > x1 and y2 > y1:
                                    detections.append((x1, y1, x2, y2))
                                    crop = original_frame[y1:y2, x1:x2]
                                    if crop.size > 0:  # Verificar que el crop sea válido
                                        detection_crops.append(crop)
            except Exception as e:
                logger.error(f"Error en detección YOLO: {e}")
                detections = []
                detection_crops = []
                if monitor:
                    monitor.on_error('deteccion')

            if monitor:
                monitor.etapa('deteccion', (time.perf_counter() - _t_det) * 1000 if '_t_det' in locals() else 0.0)
                monitor.on_detecciones(detections, original_frame.shape)
            _t_trk = time.perf_counter()
            matched, unmatched_dets, unmatched_tracks = match_detections_to_tracks(
                detections, tracks
            )

            for det_idx, track_idx in matched:
                tracks[track_idx].update(detections[det_idx], frame_count)

            for det_idx in unmatched_dets:
                new_track = PersonTrack(detections[det_idx], frame_count)
                tracks.append(new_track)

            for track_idx in unmatched_tracks:
                tracks[track_idx].increment_age()
            if monitor:
                monitor.etapa('tracking', (time.perf_counter() - _t_trk) * 1000)

            # Re-ID
            for i, track in enumerate(tracks):
                should_reid = (
                    track.is_confirmed() and
                    track.age == 0 and
                    (frame_count - track.last_reid_frame) >= REID_UPDATE_INTERVAL
                )

                if should_reid:
                    track.last_reid_frame = frame_count
                    crop_idx = None
                    for j, (det_idx, track_idx) in enumerate(matched):
                        if track_idx == i:
                            crop_idx = det_idx
                            break

                    if crop_idx is not None and crop_idx < len(detection_crops):
                        crop = detection_crops[crop_idx]
                        if crop is not None and crop.size > 0 and len(crop.shape) == 3:
                            try:
                                crop_resized = cv2.resize(crop, (128, 256))
                                t_reid = time.perf_counter()
                                emb = extractor(crop_resized)[0]
                                primary_identity, primary_confidence = identificar(
                                    emb, base, threshold=umbral_principal)
                                ms_reid = (time.perf_counter() - t_reid) * 1000

                                model_results, model_rankings = comparador.evaluate(
                                    track.track_id, crop_resized, frame_count,
                                    (primary_identity, primary_confidence, ms_reid),
                                    primary_embedding=emb)

                                if base_clasica is not None and extractor_clasico is not None:
                                    t_clasico = time.perf_counter()
                                    identidad_clasica, confianza_clasica = identificar_clasico(
                                        crop_resized, base_clasica, extractor_clasico, umbral_clasico)
                                    ms_clasico = (time.perf_counter() - t_clasico) * 1000
                                    model_results[CLASSIC_MODEL_NAME] = (
                                        identidad_clasica, confianza_clasica, ms_clasico)

                                if not track.reid_analysis_complete:
                                    if track.reid_analysis_started_at is None:
                                        track.reid_analysis_started_at = time.monotonic()
                                    track.reid_analysis_samples.append(model_results)
                                    elapsed = time.monotonic() - track.reid_analysis_started_at
                                    if elapsed >= REID_ANALYSIS_SECONDS:
                                        identity, confidence, votes = resolver_identidad(
                                            track.reid_analysis_samples, voting_models)
                                        track.reid_analysis_complete = True
                                        track.reid_analysis_samples.clear()
                                        logger.info(
                                            "Análisis inicial track %s: %s (votos: %s)",
                                            track.track_id, identity, votes)
                                        track.update_identity(identity, confidence, frame_count)
                                    else:
                                        identity, confidence = "Desconocido", 0.0
                                else:
                                    identity, confidence, _ = resolver_identidad(
                                        [model_results], voting_models)
                                    track.update_identity(identity, confidence, frame_count)

                                # Pruebas en tiempo real (solo si PRUEBAS_MODO está activo)
                                if monitor:
                                    monitor.on_reid(
                                        track, crop_resized, emb, primary_identity,
                                        primary_confidence, ms_reid, frame_count,
                                        deep_rankings=model_rankings)

                                if track.reid_analysis_complete:
                                    counter.log_detection(
                                        track.track_id,
                                        identity,
                                        confidence,
                                        datetime.now()
                                    )
                                    if viz_handler:
                                        viz_handler.add_to_queue(
                                            crop=crop,
                                            identity=identity,
                                            confidence=confidence,
                                            track_id=track.track_id,
                                            frame_count=frame_count
                                        )

                            except Exception as e:
                                # Error en Re-ID, continuar sin crash
                                logger.exception("Error en Re-ID para track %s", track.track_id)
                                if monitor:
                                    monitor.on_error('reid')

            tracks = [t for t in tracks if t.is_alive()]
            if monitor:
                monitor.on_tracks(tracks, frame_count)

        # Actualizar contadores
        counter.update(tracks)
        if ENABLE_ZONES:
            counter.update_zones(tracks)

        # Agregar a historial cada segundo
        if frame_count % 30 == 0:  # Asumiendo ~30 FPS
            counter.add_to_history()

        # Guardar estadísticas periódicamente
        if counter.should_save():
            counter.save_stats(EXPORT_FORMAT)
            counter.mark_saved()

        # Dibujar zonas
        draw_zones(original_frame)

        # Visualización de tracks
        for track in tracks:
            if track.is_confirmed() and track.age < TRACK_PERSISTENCE_FRAMES:
                draw_track_info(original_frame, track, show_confidence_bar=True)

        # FPS
        current_time = time.time()
        if current_time - fps_start_time >= 1.0:
            fps = fps_counter / (current_time - fps_start_time)
            fps_counter = 0
            fps_start_time = current_time

        if monitor:
            monitor.dibujar(original_frame, tracks)

        dashboard = render_dashboard(
            original_frame, counter, fps, comparador, show_cmp_panel, tracks,
            REID_DECISION_MODE, get_model_name(), base_clasica is not None
        )
        cv2.imshow("ReID + Contador", dashboard)
        if monitor:
            monitor.fin_iteracion()

        # Controles
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n💾 Guardando estadísticas finales...")
            counter.save_stats(EXPORT_FORMAT)
            break
        elif key == ord('s'):
            print("\n💾 Guardando estadísticas...")
            counter.save_stats(EXPORT_FORMAT)
            if comparador:
                comparador.save()
            if monitor:
                monitor.guardar()
        elif key == ord('r'):
            print("\n🔄 Reseteando contadores...")
            counter = PeopleCounter()
            if comparador:
                comparador.reset()
        elif key == ord('m') and comparador:
            show_cmp_panel = not show_cmp_panel
        elif key == ord('v') and viz_handler:
            # Mostrar estadísticas de visualizaciones
            viz_stats = viz_handler.get_stats()
            print("\n" + "="*70)
            print("🎨 ESTADÍSTICAS DE VISUALIZACIONES")
            print("="*70)
            print(f"✅ Total procesadas: {viz_stats['total_processed']}")
            print(f"⏭️  Total omitidas: {viz_stats['total_skipped']}")
            print(f"📦 Cola actual: {viz_stats['queue_size']}")
            print(f"📊 Guardados por persona:")
            for person, count in viz_stats['saves_per_person'].items():
                print(f"   - {person}: {count}")
            print("="*70)

        elif monitor and monitor.on_key(key):
            pass

    # Detener sistema de visualizaciones
    if viz_handler:
        print("\n🎨 Finalizando sistema de visualizaciones...")
        viz_handler.stop()
        viz_stats = viz_handler.get_stats()
        print(f"✅ Visualizaciones procesadas: {viz_stats['total_processed']}")

    # Resumen final
    print("\n" + "="*70)
    print("📊 RESUMEN DE SESIÓN")
    print("="*70)
    stats = counter.get_stats_summary()
    print(f"⏱️  Duración: {stats['session']['duration_seconds']:.1f} segundos")
    print(f"👥 Total personas únicas detectadas: {stats['unique']['total_unique_tracks']}")
    print(f"✅ Personas identificadas: {stats['unique']['unique_identified_people']}")
    print(f"❓ Personas desconocidas: {stats['unique']['unique_unknown']}")
    print(f"📈 Pico de personas simultáneas: {stats['peak']['max_people_at_once']}")
    if stats['unique']['identified_names']:
        print(f"📝 Nombres identificados: {', '.join(stats['unique']['identified_names'])}")
    print(f"🔄 Reconexiones de stream: {total_reconnections}")
    if comparador:
        comparador.print_table()
        comparador.save()
    if monitor:
        monitor.finalizar(total_reconnections)

    # Resumen de visualizaciones
    if viz_handler and viz_stats['total_processed'] > 0:
        print(f"\n🎨 Visualizaciones generadas:")
        for person, count in viz_stats['saves_per_person'].items():
            print(f"   - {person}: {count} visualización(es)")

    print("="*70)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()