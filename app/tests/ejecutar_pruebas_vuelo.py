"""
LANZADOR POR LOTES PARA PRUEBAS DE RE-IDENTIFICACION EN VUELOS
===============================================================

Ejecuta sesiones en vivo supervisadas, reproduce videos ya grabados con
etiquetas temporales y analiza las sesiones generadas en esta ejecucion.

Desde app/:
    python tests/ejecutar_pruebas_vuelo.py
    python tests/ejecutar_pruebas_vuelo.py --fase vivo
    python tests/ejecutar_pruebas_vuelo.py --fase videos
    python tests/ejecutar_pruebas_vuelo.py --alturas 5,10 --angulos frontal-oblicuo,lateral-oblicuo

Las sesiones en vivo requieren que una persona pilote el dron y etiquete
identidades en la interfaz. Este script no controla el dron.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from config import DATA_DIR

SESSION_DIR = os.path.join(DATA_DIR, "pruebas_tiempo_real")
LAUNCHER = os.path.join(TESTS_DIR, "lanzar_sesion.py")
ANGLES = (
    "frontal-oblicuo",
    "lateral-oblicuo",
    "posterior-oblicuo",
    "cenital_parcial",
    "cenital_extremo",
)


def parse_heights(value):
    try:
        heights = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Las alturas deben ser números separados por comas") from exc
    if not heights or any(height <= 0 for height in heights):
        raise argparse.ArgumentTypeError("Indica alturas mayores que cero")
    return heights


def parse_angles(value):
    angles = [part.strip() for part in value.split(",") if part.strip()]
    invalid = [angle for angle in angles if angle not in ANGLES]
    if not angles or invalid:
        raise argparse.ArgumentTypeError(
            f"Ángulos no válidos: {invalid}. Opciones: {', '.join(ANGLES)}"
        )
    return angles


def _session_dirs():
    if not os.path.isdir(SESSION_DIR):
        return set()
    return {
        os.path.join(SESSION_DIR, name)
        for name in os.listdir(SESSION_DIR)
        if os.path.isdir(os.path.join(SESSION_DIR, name))
    }


def _run_launcher(args, session_name, height, angle, video=None, labels=None):
    before = _session_dirs()
    command = [
        sys.executable, LAUNCHER,
        "--modo", "completo",
        "--modelo", args.modelo,
        "--sesion", session_name,
        "--altura", str(height),
        "--angulo", angle,
    ]
    if video:
        command.extend(["--video", video, "--fps-video", str(args.fps_video)])
        if labels:
            command.extend(["--etiquetas", labels])
    else:
        command.append("--grabar")

    print("\n" + "=" * 76)
    print("Ejecutando: " + " ".join(f'"{part}"' if " " in part else part for part in command))
    result = subprocess.run(command, cwd=APP_DIR)
    created = sorted(
        path for path in (_session_dirs() - before)
        if os.path.isfile(os.path.join(path, "sistema.json"))
    )
    if result.returncode != 0:
        print(f"ERROR: el lanzador terminó con código {result.returncode}")
    if not created:
        print("AVISO: no se encontró una sesión guardada para este lanzamiento.")
        return None
    return created[-1]


def _video_sources(videos_dir):
    if not os.path.isdir(videos_dir):
        return []
    candidates = [videos_dir]
    candidates.extend(
        os.path.join(videos_dir, name)
        for name in sorted(os.listdir(videos_dir))
        if os.path.isdir(os.path.join(videos_dir, name))
    )
    found = []
    for folder in candidates:
        video = os.path.join(folder, "video_origen.mp4")
        if os.path.isfile(video):
            found.append((folder, video))
    return found


def _timeline_for(folder):
    timeline = os.path.join(folder, "reid_timeline.csv")
    if os.path.isfile(timeline):
        return timeline

    os.makedirs(folder, exist_ok=True)
    with open(timeline, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(["desde_s", "hasta_s", "persona"])
    print(
        f"Plantilla creada: {timeline}\n"
        "  Añade intervalos de tiempo e identidades enroladas (o DESCONOCIDO), "
        "guarda el CSV y vuelve a ejecutar."
    )
    return None


def _video_condition(folder, args):
    height = args.altura_video
    angle = args.angulo_video

    system_path = os.path.join(folder, "sistema.json")
    if os.path.isfile(system_path):
        with open(system_path, encoding="utf-8") as file:
            system = json.load(file)
        height = float(system.get("altura_inicial", height))

    events_path = os.path.join(folder, "eventos_reid.csv")
    if os.path.isfile(events_path):
        with open(events_path, newline="", encoding="utf-8-sig") as file:
            for event in csv.DictReader(file):
                if event.get("angulo") in ANGLES:
                    angle = event["angulo"]
                    break
    return height, angle


def _slug(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")[:48] or "sesion"


def _confirm_live(n_sessions):
    print(
        f"\nSe iniciarán hasta {n_sessions} sesiones supervisadas. "
        "El operador debe pilotar el dron, verificar cada condición y etiquetar "
        "las personas en la interfaz."
    )
    try:
        answer = input("¿Continuar con las sesiones en vivo? [s/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in ("s", "si", "sí")


def main():
    parser = argparse.ArgumentParser(
        description="Orquesta pruebas en vivo y reproducción de vuelos para UAV Re-ID."
    )
    parser.add_argument(
        "--fase", choices=("ambos", "vivo", "videos"), default="ambos",
        help="qué ejecutar (por defecto: ambos)",
    )
    parser.add_argument("--alturas", type=parse_heights, default=parse_heights("3,5,7"))
    parser.add_argument("--angulos", type=parse_angles, default=parse_angles(",".join(ANGLES)))
    parser.add_argument("--repeticiones", type=int, default=1)
    parser.add_argument("--modelo", default=os.environ.get("REID_MODEL", "osnet_x1_0"))
    parser.add_argument("--videos-dir", default=SESSION_DIR,
                        help="carpeta con sesiones que contienen video_origen.mp4")
    parser.add_argument("--fps-video", type=float, default=24.0,
                        help="FPS del video reproducido (por defecto: 24)")
    parser.add_argument("--altura-video", type=float, default=5.0,
                        help="altura de respaldo si la sesión de origen no tiene sistema.json")
    parser.add_argument("--angulo-video", choices=ANGLES, default="frontal-oblicuo",
                        help="ángulo de respaldo si la sesión de origen no tiene eventos etiquetados")
    args = parser.parse_args()

    if args.repeticiones < 1:
        parser.error("--repeticiones debe ser al menos 1")
    if args.fps_video <= 0:
        parser.error("--fps-video debe ser mayor que cero")

    sessions = []
    video_sources = _video_sources(os.path.abspath(args.videos_dir)) if args.fase in ("ambos", "videos") else []

    if args.fase in ("ambos", "vivo"):
        conditions = [
            (height, angle, repetition)
            for repetition in range(1, args.repeticiones + 1)
            for height in args.alturas
            for angle in args.angulos
        ]
        if _confirm_live(len(conditions)):
            for condition_index, (height, angle, repetition) in enumerate(conditions, 1):
                session_name = _slug(
                    f"lote_{height:g}m_{angle}_rep{repetition}_{datetime.now():%H%M%S}"
                )
                print(
                    f"\nCondición {condition_index}/{len(conditions)}: {height:g} m, "
                    f"{angle}, repetición {repetition}/{args.repeticiones}"
                )
                try:
                    ready = input("Prepara el vuelo y pulsa Enter para iniciar esta sesión (q para cancelar): ")
                except EOFError:
                    print("No hay entrada interactiva; se cancelan las sesiones en vivo.")
                    break
                if ready.strip().lower() == "q":
                    print("Sesiones en vivo canceladas por el operador.")
                    break
                session_path = _run_launcher(args, session_name, height, angle)
                if session_path:
                    sessions.append(session_path)
        else:
            print("Sesiones en vivo canceladas.")

    if args.fase in ("ambos", "videos"):
        if not video_sources:
            print(f"No se encontraron video_origen.mp4 en: {os.path.abspath(args.videos_dir)}")
        for folder, video in video_sources:
            labels = _timeline_for(folder)
            if not labels:
                continue
            height, angle = _video_condition(folder, args)
            session_name = _slug(f"replay_{os.path.basename(folder)}_{datetime.now():%H%M%S}")
            print(f"\nReproduciendo vuelo: {video}")
            session_path = _run_launcher(
                args, session_name, height, angle, video=video, labels=labels
            )
            if session_path:
                sessions.append(session_path)

    if not sessions:
        print("\nNo se generaron sesiones para analizar.")
        return 1

    from analisis_vuelo import analizar_sesiones

    analysis_dir = os.path.join(
        SESSION_DIR, f"analisis_lote_{datetime.now():%Y%m%d_%H%M%S}"
    )
    analizar_sesiones(sessions, analysis_dir)
    print(f"\nAnálisis del lote guardado en: {analysis_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
