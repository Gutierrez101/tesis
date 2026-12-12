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


## Diagnóstico cuando la identificación queda como "Desconocido"

La tabla usa `%>UMBR`: porcentaje de inferencias que superan el umbral, no accuracy. Sin etiquetas de verdad-terreno no se puede demostrar que una predicción sea correcta.

### Prueba con RepViT como único decisor

En PowerShell, desde `app/`:

```powershell
$env:REID_MODEL = "repvit"
$env:REID_DECISION_MODE = "primary"
python deteccion_reid_dron_contador.py
```

Este modo hace que RepViT decida y exige mayoría temporal dentro del track; las otras arquitecturas siguen apareciendo en la tabla para diagnóstico. Es una prueba controlada, no una afirmación de mayor accuracy. Comprueba que el nombre mostrado coincide con la identidad real.

Para volver al consenso:

```powershell
$env:REID_DECISION_MODE = "consensus"
$env:REID_MODEL = "osnet_x1_0"
python deteccion_reid_dron_contador.py
```

El umbral/margen pueden configurarse explícitamente después de calibrarlos:

```powershell
$env:REID_THRESHOLD = "0.72"
$env:REID_MIN_MARGIN = "0.03"
```

No bajes el umbral solo para que aparezcan más nombres: eso puede aumentar las falsas aceptaciones. Usa un conjunto de validación separado e incluye personas no enroladas para evaluar open-set.

### Pesos específicos para Re-ID

Los modelos ligeros de `timm` se crean con `pretrained=True, num_classes=0`: se extraen características de pesos ImageNet, pero no están ajustados específicamente a person Re-ID. Para OSNet se puede configurar un checkpoint Re-ID:

```powershell
$env:OSNET_MODEL_PATH = "D:\proyectos\tesis_proyecto\tesis\app\data\osnet_x1_0_msmt17.pth"
```

Debe ser un peso compatible con OSNet x1.0, por ejemplo los pesos MSMT17 del Model Zoo oficial: https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md. Después de cambiar el checkpoint hay que regenerar `base_personas.pkl`.

### Nueva interfaz

La cámara ahora ocupa una zona independiente y las métricas se muestran en un panel lateral: estado, conteo, tracks y comparación. Las etiquetas de bounding boxes son más pequeñas. La tabla muestra `%>UMBR` para no confundir superación del umbral con accuracy.
