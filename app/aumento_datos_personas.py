"""Genera variantes de las imágenes de data/personas_base para entrenar las bases."""
import os

import cv2
import numpy as np

from config import PERSONAS_BASE


IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')
VARIANTS = {
    'flip_horizontal': '__aug_flip_horizontal',
    'brillo_contraste': '__aug_brillo_contraste',
    'oscuro_contraste': '__aug_oscuro_contraste',
}


def es_imagen_aumentada(filename):
    stem, _ = os.path.splitext(filename)
    return any(stem.endswith(suffix) for suffix in VARIANTS.values())


def generar_variantes(personas_dir=PERSONAS_BASE):
    if not os.path.isdir(personas_dir):
        raise FileNotFoundError(f'No existe el directorio de personas: {personas_dir}')

    personas = 0
    originales = 0
    variantes = 0

    for persona in sorted(os.listdir(personas_dir)):
        persona_dir = os.path.join(personas_dir, persona)
        if not os.path.isdir(persona_dir):
            continue

        archivos = sorted(
            filename for filename in os.listdir(persona_dir)
            if filename.lower().endswith(IMAGE_EXTENSIONS)
            and not es_imagen_aumentada(filename)
        )
        if not archivos:
            continue

        personas += 1
        originales += len(archivos)
        for filename in archivos:
            image_path = os.path.join(persona_dir, filename)
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f'No se pudo leer la imagen: {image_path}')

            stem, extension = os.path.splitext(filename)
            adjusted = np.clip(
                image.astype(np.float32) * 1.2 + 20, 0, 255
            ).astype(np.uint8)
            reduced = np.clip(
                image.astype(np.float32) * 0.8 - 20, 0, 255
            ).astype(np.uint8)
            generated = {
                'flip_horizontal': cv2.flip(image, 1),
                'brillo_contraste': adjusted,
                'oscuro_contraste': reduced,
            }

            for name, transformed in generated.items():
                output_path = os.path.join(
                    persona_dir, f'{stem}{VARIANTS[name]}{extension}'
                )
                if not cv2.imwrite(output_path, transformed):
                    raise OSError(f'No se pudo guardar la imagen aumentada: {output_path}')
                variantes += 1

    if not originales:
        raise ValueError(f'No se encontraron imágenes originales en: {personas_dir}')

    print(
        f'Aumento de datos completado: {personas} personas, {originales} originales, '
        f'{variantes} variantes ({len(VARIANTS)} por imagen).'
    )
    return {'personas': personas, 'originales': originales, 'variantes': variantes}


if __name__ == '__main__':
    generar_variantes()
