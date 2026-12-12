# Re-identificación híbrida profunda + HOG/LBP/HSV

Desde `app/` ejecutar:

```bash
python generar_todas_las_bases.py
python tests/extractores_clasicos.py --evaluar
python deteccion_reid_dron_contador.py
```

El generador lee `data/personas_base/` y crea las cinco galerías profundas (OSNet, RepViT, EfficientFormerV2, FastViT y SwiftFormer) más `data/base_extractores.pkl` con HOG, LBP y HSV. La evaluación clásica opcional guarda los umbrales calibrados en `data/umbrales_clasicos.json`.

En cada recorte YOLO, la detección calcula embeddings de las cinco arquitecturas y una puntuación clásica ponderada. Los pesos configurables por defecto son HOG=0.50, LBP=0.30 y HSV=0.20. La puntuación clásica cuenta como una modalidad adicional del consenso temporal. Para desactivarla: `REID_CLASSIC=0 python deteccion_reid_dron_contador.py`. Para fijar umbral: `REID_CLASSIC_THRESHOLD=0.88`.

**Limitación ante cambios de ropa:** HOG, LBP y HSV describen apariencia y no son invariantes de identidad. HSV depende del color de la vestimenta; LBP responde a la textura; HOG cambia con gradientes, silueta y postura. Reducir el peso de HSV disminuye su influencia, pero estos descriptores no pueden garantizar identificación con cualquier ropa distinta. Incluye en la galería fotografías de cada persona con varias prendas y ángulos/alturas de dron; cuando la calidad lo permita, añade biometría facial u otra señal más estable y valida con vídeos no utilizados para generar las bases.

Para igualar etiquetas, ambas bases usan: `Nombre_Apellido_Identificador/` → nombre `Nombre Apellido`; si solo hay dos partes, ambas forman el nombre. Regenera todas las galerías tras esta actualización.
