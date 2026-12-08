"""
TEST PARA DATA AUGMENTATION
"""

import os
import tempfile
import unittest

import cv2
import numpy as np

from aumento_datos_personas import VARIANTS, es_imagen_aumentada, generar_variantes


class GenerarVariantesTests(unittest.TestCase):
    def test_crea_tres_variantes_y_es_idempotente(self):
        with tempfile.TemporaryDirectory() as root:
            persona_dir = os.path.join(root, 'persona_001')
            os.makedirs(persona_dir)
            image = np.zeros((2, 3, 3), dtype=np.uint8)
            image[:, 0] = 50
            image[:, 1] = 100
            image[:, 2] = 150
            original_path = os.path.join(persona_dir, 'captura.png')
            self.assertTrue(cv2.imwrite(original_path, image))

            first = generar_variantes(root)
            self.assertEqual(first, {'personas': 1, 'originales': 1, 'variantes': 3})

            flipped = cv2.imread(os.path.join(persona_dir, 'captura__aug_flip_horizontal.png'))
            bright = cv2.imread(os.path.join(persona_dir, 'captura__aug_brillo_contraste.png'))
            dark = cv2.imread(os.path.join(persona_dir, 'captura__aug_oscuro_contraste.png'))
            np.testing.assert_array_equal(flipped, cv2.flip(image, 1))
            np.testing.assert_array_equal(bright[0, 0], np.array([80, 80, 80], dtype=np.uint8))
            np.testing.assert_array_equal(dark[0, 0], np.array([20, 20, 20], dtype=np.uint8))
            np.testing.assert_array_equal(cv2.imread(original_path), image)

            second = generar_variantes(root)
            self.assertEqual(second, first)
            self.assertEqual(len(VARIANTS), 3)
            self.assertTrue(es_imagen_aumentada('captura__aug_flip_horizontal.png'))
            self.assertFalse(es_imagen_aumentada('captura.png'))

    def test_falla_si_no_hay_imagenes_originales(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, 'persona_vacia'))
            with self.assertRaisesRegex(ValueError, 'No se encontraron imágenes originales'):
                generar_variantes(root)


if __name__ == '__main__':
    unittest.main()
