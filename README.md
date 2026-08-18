# Balsa Defect PoC — Sistema de Visión Artificial para Detección de Defectos en Paneles de Balsa

> **Estado:** Proof of Concept en desarrollo activo (Fases 1–5 de un plan de 8+ fases).
> **Hardware objetivo:** NVIDIA Jetson Orin Nano 4GB (JetPack 6.1) + cámara ADLINK NEON-202B.
> **Nota de handoff:** Este documento fue escrito el **18 de agosto de 2026** como entrega de conocimiento al dejar el proyecto. Contiene el estado exacto en el que quedó el trabajo, las decisiones tomadas y por qué, y una lista explícita de pendientes para quien continúe.

---

## 1. Resumen del proyecto

Este repositorio contiene un **Proof of Concept (PoC) industrial** de un sistema de visión artificial basado en **Ultralytics YOLO** para detectar defectos en paneles de madera de balsa (formato 2×4 ft) que se mueven por una banda transportadora.

**Clases de defecto objetivo:**

| Clase (dataset/entrenamiento) | Descripción |
| --- | --- |
| `nudillo_nudohueco` | Nudo / nudo hueco |
| `sheck_ecuatoriano` | Grieta / "check" ecuatoriano |

**Restricciones de diseño no negociables:**

- El sistema debe correr **100% offline** en producción (sin conexión a internet durante inferencia).
- Despliegue final en **NVIDIA Jetson Orin Nano 4GB**, no en una GPU de escritorio.
- Todo el código en **Python**, con estándares de ingeniería de software (no scripts sueltos).

**Brecha de dominio documentada (importante para cualquiera que continúe):** el dataset de entrenamiento se capturó en una **estación estática de inspección**, pero en producción los paneles se mueven en banda transportadora. Esta brecha está tratada explícitamente en el diseño de preprocesamiento/augmentation (ver sección 6 y 7), pero **no ha sido validada aún con datos reales de banda en movimiento** — es el riesgo abierto más importante del proyecto.

---

## 2. Estado actual del proyecto (a la fecha de este README)

| Fase | Estado | Resumen |
| --- | --- | --- |
| **1. Análisis del dataset** | ✅ Completa | Se encontró y corrigió **data leakage** (43% del dataset afectado) causado por split aleatorio después de augmentation de Roboflow. Ver sección 5. |
| **2. Preprocesamiento (crop + fotométrico)** | ✅ Completa | Crop de panel por Hue en HSV (mejora 2.4–2.5x en área relativa del defecto) + CLAHE calibrado visualmente. Dataset final: `dataset_yolo_preprocessed`. |
| **3. Estrategia de Data Augmentation** | ✅ Definida | Augmentations nativas de Ultralytics vía `hyp.yaml` + transforms custom de Albumentations vía parámetro `augmentations=` (ver `src/balsa_vision/training/custom_albumentations.py`). |
| **4. Selección de modelo/hardware** | ✅ Completa | Confirmado Jetson Orin Nano 4GB / JetPack 6.1. Candidatos: **YOLO11n** y **YOLO26n** (STAL para objetos pequeños). Checkpoints base descargados en `models/checkpoints/`. |
| **5. Experimentación (entrenamiento OFAT)** | 🟡 En progreso | Infraestructura de tracking lista (`run_experiment.py`, `experiment_tracking.py`). **`reports/experiments/experiment_results.csv` está vacío (solo encabezado)** — ningún run del matriz OFAT ha sido registrado todavía como completo. Existe un checkpoint `exp-yolo26s-2-4.pt` en `models/checkpoints/` que es una corrida previa fuera de este framework de tracking (hecha en Ultralytics HUB). |
| **6. Evaluación** | ⬜ No iniciada en este repo | Existe `notebooks/metrics.ipynb` para análisis de métricas, pero no hay un criterio de "listo para producción" documentado en código. |
| **7. Optimización para Jetson (TensorRT/ONNX)** | 🟡 Parcial | Existe runner de inferencia ONNX (`src/balsa_vision/inference/onnx_yolo.py`) funcional con `onnxruntime`, pero **no hay pipeline de exportación ni cuantización (FP16/INT8) documentado ni probado en Jetson real todavía**. |
| **8. Despliegue en producción / GUI / BD** | ⬜ No iniciada | No existe código de interfaz gráfica, base de datos de inferencias, ni integración con la cámara ADLINK real (solo `FolderSource` para imágenes desde disco). |

**Baseline de referencia (Ultralytics HUB, pre-preprocesamiento):** 59.0% mAP50, 26.4% mAP50-95, 61.2% precisión, 61.8% recall. Se usó solo para validar calidad de etiquetado y distribución de clases, **no representa el resultado del pipeline actual**.

---

## 3. Estructura del repositorio

```
balsa-defect-poc/
├── README.md
├── pyproject.toml            # Paquete instalable "balsa-vision" (editable install)
├── requirements.txt          # Desactualizado, ver seccion 9.2
├── .env.example               # Variables de entorno de referencia
├── .gitignore
│
├── configs/                   # Configuracion centralizada en YAML
│   ├── app.yaml                # Config de la app de inferencia (resultados, logging)
│   ├── model.yaml               # Ruta del modelo ONNX + providers de onnxruntime
│   ├── classes.yaml              # Definicion de clases (nombre + criticidad)
│   ├── thresholds.yaml            # conf_thres / iou_thres de inferencia
│   ├── training/
│   │   ├── hyp.yaml                    # Hiperparametros de augmentation, documentados con ADR-019
│   │   └── training_config.yaml         # Config completa de un run de entrenamiento (exp-5, YOLO11s)
│   └── augmentation/
│       ├── hyp_balsa_defects_full.yaml     # Set de augmentation "completo"
│       ├── hyp_balsa_defects_minimal.yaml  # Set de augmentation "minimo" (para OFAT: aislar efecto de aug.)
│       └── hyp_e7_repro_hub.yaml            # Reproduce la config usada en el baseline de HUB
│
├── models/
│   └── checkpoints/            # Pesos .pt descargados/entrenados (ver seccion 8)
│
├── notebooks/
│   └── metrics.ipynb            # Analisis exploratorio de metricas de entrenamiento
│
├── reports/
│   ├── dataset_analysis/        # Salidas de los scripts de analisis (JSON + PNG), ver seccion 5
│   └── experiments/
│       └── experiment_results.csv   # Tabla comparativa de runs OFAT (actualmente vacia)
│
├── scripts/                    # Entry points ejecutables (delgados, sin logica de negocio)
│   ├── infer.py                    # CLI de inferencia (llama a balsa_vision.cli.infer)
│   ├── inspect_ndjson_schema.py    # Utilidad para inspeccionar exports .ndjson de Ultralytics HUB
│   └── dev/
│       └── testing_inference_video.py   # Script exploratorio para correr inferencia sobre video (rutas locales hardcodeadas, ver seccion 9.3)
│
└── src/balsa_vision/            # Paquete Python principal (import balsa_vision)
    ├── capture/                    # Fuentes de frames: FolderSource (implementado), CameraSource (pendiente)
    ├── cli/                         # Entry points de linea de comandos
    ├── config/                      # Carga y validacion de configs YAML -> dataclasses tipadas
    ├── core/                        # Pipeline de orquestacion (FolderPipeline, OnnxDetector) + tipos (Detection, PanelResult)
    ├── dataset_analysis/            # Scripts de Fase 1 (ver seccion 5)
    ├── inference/                   # Runner de inferencia ONNX (onnxruntime)
    ├── logging_/                    # Escritura de resultados a JSONL
    ├── postprocess/                 # Parseo de salida cruda del modelo ONNX -> Detection
    ├── preprocess/                  # Scripts de Fase 2 (ver seccion 6) + transforms de inferencia (letterbox)
    ├── storage/                     # Layout de carpetas de resultados + guardado de evidencia (raw/annotated)
    ├── training/                    # Runner de experimentos OFAT + tracking + transforms Albumentations aprobados
    └── viz/                         # Dibujo de bounding boxes sobre frames
```

### Responsabilidad de cada módulo (`src/balsa_vision/`)

| Módulo | Responsabilidad | Estado |
| --- | --- | --- |
| `capture/` | Abstrae la fuente de frames detrás de la interfaz `FrameSource` (protocolo). `FolderSource` itera imágenes de disco. **Falta `CameraSource` para la cámara ADLINK real.** | Parcial |
| `config/` | Carga los YAML de `configs/` y los valida contra dataclasses inmutables (`Settings`, `ModelConfig`, etc.). Punto único de verdad para configuración en tiempo de inferencia. | Completo para inferencia |
| `core/` | `OnnxDetector` (adapta el runner ONNX + pre/postproceso al protocolo de detección) y `FolderPipeline` (orquesta captura → detección → guardado → logging para un pipeline batch sobre carpeta). | Funcional para modo `folder`; falta modo `camera` en tiempo real |
| `dataset_analysis/` | Scripts standalone (`python -m balsa_vision.dataset_analysis.<script>`) para auditar el dataset: distribución de clases, geometría de bboxes, calidad de imagen, duplicados, leakage de Roboflow, re-split agrupado. | Completo (Fase 1) |
| `inference/` | `OnnxYoloRunner`: carga un modelo `.onnx` con `onnxruntime` y ejecuta inferencia cruda (sin pre/postproceso). | Funcional en CPU; **no probado con TensorRT/GPU en Jetson** |
| `logging_/` | `JsonlWriter`: apila resultados de inferencia (`PanelResult`) en un archivo `.jsonl` por día. | Básico, funcional |
| `postprocess/` | Convierte la salida cruda `(1, N, 6)` del modelo ONNX (`x1,y1,x2,y2,score,class_id`) en objetos `Detection`, deshaciendo el letterbox aplicado en preprocesamiento. **Asume una forma de salida específica** — si se re-exporta el modelo con otra cabeza de salida, este parser debe revisarse. | Funcional, frágil a cambios de export |
| `preprocess/` | Dos familias de responsabilidad: (a) **crop del panel** (`panel_cropper.py`, `panel_crop_dataset.py`, `hue_calibration.py`, `crop_visual_review.py`) — recorte/enderezado geométrico basado en HSV; (b) **realce fotométrico** (`image_enhancement.py`, `clahe_calibration.py`, `clahe_dataset.py`) — CLAHE calibrado. También contiene `transforms.py`, usado en **inferencia** (letterbox + normalización a tensor NCHW), compartido conceptualmente con el preprocesamiento de entrenamiento para mantener paridad train/inferencia. | Completo (Fase 2) |
| `storage/` | `ResultsLayout` (estructura `results/YYYY-MM-DD/{raw,annotated,logs}/`) y `EvidenceSaver` (guarda imágenes crudas/anotadas en disco). | Completo |
| `training/` | `run_experiment.py` (CLI para lanzar un run de Ultralytics con hiperparámetros + augmentations custom), `experiment_tracking.py` (loguea resultados a CSV comparativo), `custom_albumentations.py` (lista `APPROVED_TRANSFORMS`: MotionBlur, CoarseDropout, GaussNoise — inyectados vía el parámetro nativo `augmentations=` de Ultralytics para evitar el wrapper por defecto de Albumentations, que añade transforms no aprobados). | Infraestructura lista, **sin runs completados registrados** |
| `viz/` | `draw_detections`: dibuja bboxes + etiqueta + confianza sobre un frame BGR con OpenCV. | Completo, básico |

---

## 4. Instalación — cómo clonar y correr esto en otra máquina

### 4.1 Requisitos previos

- Python **3.10 o 3.11** (el código usa sintaxis moderna de type hints; `pyproject.toml` actualmente solo declara `requires-python = ">=3.10"` sin cota superior — **recomendado añadir `<3.13`**, ver sección 9.1).
- Git.
- Para entrenamiento: GPU NVIDIA con CUDA (el proyecto se entrenó en una GTX 1650 Max-Q 4GB, CUDA 12.5). Para inferencia en Jetson: JetPack 6.1 (L4T R36.4.0) ya instalado en el dispositivo.

### 4.2 Clonar el repositorio

```bash
git clone https://github.com/axel-anzules/balsa-defect-poc.git
cd balsa-defect-poc
```

### 4.3 Crear entorno virtual e instalar el paquete

**Linux / Jetson:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

**Windows (PowerShell) — como está documentado en el README original del repo:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> ⚠️ **Importante:** ni `requirements.txt` ni `pyproject.toml` reflejan hoy todas las dependencias reales que usa el código (falta `ultralytics`, `torch`, `albumentations` explícitamente). Ver sección 9.2 antes de asumir que una instalación limpia funcionará sin ajustes. Se recomienda instalar manualmente lo que falte o corregir `pyproject.toml` primero (queda como pendiente prioritario).

### 4.4 Variables de entorno

Copiar `.env.example` a `.env` y ajustar según la máquina:

```bash
cp .env.example .env

```

```
MODEL_PATH=models/yolo_defects.onnx
RESULTS_DIR=results
CONFIG_DIR=configs
CAMERA_DEVICE=0
CAMERA_GSTREAMER=
```

### 4.5 Datos (dataset)

**El dataset NO está en el repositorio** (excluido vía `.gitignore`: `datasets/*`, `assets/*`, `external_data/*`). El dataset original vive en:

- **Roboflow** (origen de las anotaciones/augmentation, ~95.6% de las imágenes finales).
- **Ultralytics HUB**, proyecto `axel-anzules/poc-defects-on-wood-balsa-panels` (usado tanto para exports `.ndjson` como para lanzar entrenamientos gestionados).

Quien continúe el proyecto necesita **acceso a la cuenta de Roboflow y de Ultralytics HUB** usadas originalmente, o re-exportar/reconstruir el dataset desde cero usando `scripts/inspect_ndjson_schema.py` y los scripts de `dataset_analysis/` como referencia del pipeline de conversión.

---

## 5. Fase 1 — Análisis del dataset: hallazgos clave

Todos los scripts son ejecutables como módulo, por ejemplo:

```bash
python -m balsa_vision.dataset_analysis.class_distribution --root-dir <ruta_dataset> --output-dir reports/dataset_analysis
```

| Script | Qué mide | Por qué importa |
| --- | --- | --- |
| `class_distribution.py` | Instancias vs. imágenes por clase, ratio de negativos, índice de desbalance | Distingue "instancias" de "imágenes" explícitamente porque confundirlas lleva a conclusiones erróneas de desbalance |
| `bbox_geometry.py` | Área relativa, aspect ratio y posición espacial de cada bbox | Cuantifica cuánto "fondo" hay en el frame — base cuantitativa que justificó la necesidad del crop de Fase 2 |
| `image_quality.py` | Nitidez (varianza del Laplaciano) y exposición (brillo medio) | Detecta imágenes borrosas o mal expuestas para revisión manual |
| `duplicates_report.py` | Casi-duplicados vía perceptual hashing (`imagehash.phash`) | Detecta ráfagas de captura que podrían sobrerrepresentar un caso |
| `roboflow_source_leakage.py` | Agrupa imágenes por su hash de origen Roboflow (`<original>.rf.<hash>.jpg`) y detecta si un mismo panel físico quedó repartido entre train/val | **Encontró el leakage crítico — ver hallazgo abajo** |
| `resplit_by_source.py` | Genera un nuevo split usando `StratifiedGroupKFold` agrupado por fuente Roboflow | Corrige el leakage sin symlinks (copia archivos, portable a Windows) |
| `visual_sampling.py` | Genera grids de muestras (aleatorias, bboxes más chicas/grandes, más borrosas, grupos de duplicados) | Verificación humana de los hallazgos estadísticos — nunca se confía solo en el número |
| `verify_origin_composition.py` | Verifica proporción Roboflow vs. captura directa tras el crop | Relevante porque las imágenes de Roboflow ya traen Auto-Adjust Contrast aplicado y las de captura directa no |

### Hallazgo crítico: data leakage (43% del dataset)

Roboflow genera **múltiples variantes augmentadas por imagen fuente**. Un split aleatorio 80/20 sobre el dataset ya augmentado deja variantes del mismo panel físico repartidas entre train y val — el modelo "ve" ese panel en entrenamiento y lo vuelve a ver (ligeramente distinto) en validación, inflando artificialmente las métricas de validación.

**Corrección:** agrupar por `source_key` (patrón determinístico `<original>.rf.<hash>.jpg` de Roboflow) y aplicar `StratifiedGroupKFold` de scikit-learn, manteniendo todas las variantes de un mismo grupo en el mismo split, estratificando por la combinación de clases presentes (`negative`, `nudillo_only`, `sheck_only`, `both`) para no concentrar por azar una clase entera en un split.

**Resultado verificado (`reports/dataset_analysis/resplit_summary.json`):**

- `leaking_groups_after_resplit: 0`
- Train: 1522 imágenes · Val: 381 imágenes (ratio real 20.02%, muy cercano al 20% solicitado)
- Balance de clases mantenido razonablemente entre splits

### Estado final del dataset (`reports/dataset_analysis/final_state/`)

- **1604 imágenes totales**, 551 negativas (34.4%)
- Instancias: 722 `nudillo_nudohueco`, 674 `sheck_ecuatoriano` (ratio de desbalance por imágenes: 1.27 — moderado, no crítico)
- **Origen:** 95.6% Roboflow, 4.4% captura directa
- **Calidad de imagen:** 0 imágenes borrosas o mal expuestas detectadas como problemáticas; nitidez media 591 (Laplaciano), brillo medio 154/255
- **Geometría de defecto (post-crop, la razón de ser de la Fase 2):**
  - `nudillo_nudohueco`: área relativa media 0.121% del frame, aspect ratio medio 0.775 (más redondeado)
  - `sheck_ecuatoriano`: área relativa media 0.158% del frame, aspect ratio medio 0.400 (alargado — esto es relevante para no aplicar `shear` agresivo, ver `hyp.yaml`)
  - Antes del crop, los defectos ocupaban ~0.05% del frame original — el crop es la palanca de mayor impacto del pipeline completo para este problema

---

## 6. Fase 2 — Preprocesamiento

```bash
# Paso 1: recorte del panel (geometrico)
python -m balsa_vision.preprocess.panel_crop_dataset \
    --root-dir <dataset_resplit> --ndjson <archivo.ndjson> \
    --output-dir <dataset_yolo_cropped> --margin-ratio 0.06 --percentile-margin 5

# Paso 2: CLAHE (fotometrico), sobre el resultado del paso 1
python -m balsa_vision.preprocess.clahe_dataset \
    --input-dir <dataset_yolo_cropped> --output-dir <dataset_yolo_preprocessed>
```

### 6.1 Crop del panel (`panel_cropper.py`)

**Estrategia elegida:** umbral de saturación **+ Hue** en espacio HSV (no saturación sola — la saturación sola infla el contraste del marco de espuma y produce detecciones incorrectas del marco en vez del panel) → `minAreaRect` (rectángulo mínimo rotado) → rotación afín para enderezar → recorte con margen configurable → **reproyección de las bounding boxes** a través de la misma rotación+recorte, descartando explícitamente cajas que queden parcialmente fuera del área recortada.

Todos los rangos de validación geométrica (área/aspect ratio esperados de un panel) se calibran **estadísticamente sobre el propio dataset** en una pasada previa (`panel_crop_dataset.py` corre en dos pasadas: 1) detecta y recolecta distribución real, 2) aplica con los rangos ya calibrados), nunca se asumen umbrales fijos a priori.

**Resultado verificado:** mejora de **2.4–2.5x** en el área relativa ocupada por el defecto dentro del frame.

### 6.2 Realce fotométrico (`image_enhancement.py`)

**CLAHE** (`clipLimit=2.5`, `tileGridSize=(8,8)`) aplicado sobre el canal **L (luminancia) del espacio Lab**, no directamente sobre BGR — para no distorsionar el Hue del panel, que es la señal usada por el crop. Parámetros calibrados **visualmente** sobre 9 muestras estratificadas por brillo (dos rondas independientes, ver `clahe_calibration.py`).

### 6.3 Qué se descartó y por qué

No hay un ADR explícito documentado en código para cada técnica fotométrica descartada (histogram equalization global, gamma correction, denoise, sharpening, white balance), pero el criterio aplicado consistentemente en el proyecto fue: **toda transformación debe estar justificada por evidencia del dataset real, no por default de literatura**. CLAHE local se prefirió sobre ecualización global de histograma porque el brillo no es uniforme en todo el frame (iluminación de la estación de captura). No se aplicó denoise/sharpening porque el reporte de calidad de imagen (`image_quality_report.json`) no encontró problemas sistemáticos de ruido o falta de nitidez que lo justificaran.

---

## 7. Fase 3 — Data Augmentation

Dos capas, deliberadamente separadas:

**a) Augmentation nativa de Ultralytics** (`configs/training/hyp.yaml`, con comentarios detallados en el propio archivo — leerlo directamente para el detalle de cada parámetro). Resumen de decisiones no-triviales:

- `mosaic: 1.0` combinado con `close_mosaic` (desactivarlo en las últimas épocas) para no sacrificar resolución fina de defecto en el afinamiento final.
- `mixup: 0.0` y `copy_paste: 0.0` — **descartados explícitamente**: MixUp arriesga diluir la señal de un defecto sutil por alpha-blending; Copy-Paste requeriría máscaras de segmentación que el dataset no tiene (solo bounding boxes).
- `shear: 2.0` (mínimo) — riesgo de distorsionar la forma alargada de `sheck_ecuatoriano` (aspect ratio ~0.40).
- `flipud`/`fliplr: 0.5` — sin restricción, porque la cámara es perpendicular al panel (no hay orientación arriba/abajo inherente).

**b) Transforms custom de Albumentations, inyectados vía el parámetro nativo `augmentations=` de `model.train()`** (`src/balsa_vision/training/custom_albumentations.py`):

```python
APPROVED_TRANSFORMS = [
    A.MotionBlur(blur_limit=(3, 7), angle_range=(0, 15), direction_range=(-0.3, 0.3), p=0.08),
    A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(0.02, 0.06), hole_width_range=(0.02, 0.06), p=0.15),
    A.GaussNoise(std_range=(0.02, 0.06), p=0.10),
]
```

**Por qué vía el parámetro nativo y no el wrapper por defecto:** el wrapper de Albumentations que Ultralytics activa por defecto añade CLAHE, Blur, ToGray y otros transforms **sin control explícito** — esto entraría en conflicto directo con el CLAHE ya calibrado y aplicado en preprocesamiento (doble aplicación no controlada). Usar `augmentations=` da control total sobre qué se aplica.

**Motion Blur horizontal, probabilidad baja (0.08):** es la mitigación específica y deliberada de la **brecha de dominio banda-estática** — en producción el panel se mueve, en captura de entrenamiento no. **Pendiente crítico:** recalibrar este parámetro con video real de la banda transportadora en cuanto esté disponible (actualmente es una estimación razonada, no medida).

Tres configs alternativas en `configs/augmentation/` (`full`, `minimal`, `e7_repro_hub`) existen específicamente para el diseño experimental OFAT de la Fase 5 (aislar el efecto de "con augmentation" vs. "sin/mínima augmentation").

**Nota de coherencia interna a resolver:** `configs/training/hyp.yaml` y `configs/training/training_config.yaml` tienen valores de augmentation **distintos entre sí** (p. ej. `hsv_s`, `degrees`, `flipud` difieren). `training_config.yaml` corresponde a un experimento específico (`exp-5`, YOLO11s, corrido en Ultralytics HUB) mientras que `hyp.yaml` es el diseño "canónico" documentado con más detalle. **Quien continúe debe decidir cuál es la fuente de verdad antes de lanzar más runs**, o mantener ambos pero dejar explícito cuál es cuál (falta ese comentario aclaratorio en el repo actual).

---

## 8. Fase 4 — Modelo y hardware

**Target de despliegue confirmado:** NVIDIA Jetson Orin Nano 4GB, JetPack 6.1 (L4T R36.4.0), ~20 TOPS.
**Máquina de entrenamiento:** GTX 1650 Max-Q 4GB, CUDA 12.5 — **la misma restricción de VRAM que Jetson**, lo cual obliga a smoke-tests de factibilidad antes de comprometerse a un run completo (YOLO26s con `imgsz` grande produce OOM en 4GB).

**Checkpoints disponibles en `models/checkpoints/`:**

| Archivo | Origen | Notas |
| --- | --- | --- |
| `yolo11n.pt` | Ultralytics (pesos base COCO) | Candidato principal, nano — mejor relación velocidad/VRAM para Jetson 4GB |
| `yolo26n.pt` | Ultralytics (pesos base COCO) | Candidato principal — prioridad por STAL (label assignment consciente de objetos pequeños), directamente relevante al problema de defectos sub-milimétricos |
| `yolo26s.pt` | Ultralytics (pesos base COCO) | Variante "small" — más capacidad, mayor riesgo de OOM en 4GB, requiere smoke-test |
| `yolov8n.pt` | Ultralytics (pesos base COCO) | Usado en el script exploratorio `scripts/dev/testing_inference_video.py`; no es el candidato principal actual |
| `exp-yolo26s-2-4.pt` | **Checkpoint entrenado en este proyecto** | Nombre sugiere: experimento YOLO26s, config #2, run #4. **No está registrado en `experiment_results.csv`** — sus métricas y la config exacta que lo produjo no están documentadas en el repo. Es el candidato con más peso a evaluar primero. |

**Metodología de dos etapas para Fase 5 (definida, en ejecución):**

1. Smoke tests (1–3 epochs) por combinación modelo × `imgsz`, para filtrar combinaciones inviables por VRAM antes de comprometer tiempo de cómputo.
2. Ablation completa (`epochs=150, patience=25`) sobre los 2–3 finalistas que sobrevivan el filtro, usando `imgsz=640` como referencia; la comparación de resolución (`imgsz` variantes) es un experimento acotado separado.

Runner: `src/balsa_vision/training/run_experiment.py`. Ejemplo de uso:

```bash
python -m balsa_vision.training.run_experiment \
    --experiment-id ofat-01-yolo11n-full-aug \
    --model yolo11n.pt \
    --data-root <ruta_a_carpeta_con_data.yaml> \
    --imgsz 640 \
    --hyp configs/augmentation/hyp_balsa_defects_full.yaml \
    --clahe-label con_clahe \
    --epochs 150 --patience 25
```

Argumentos fijos no configurables por CLI (`FIXED_TRAIN_ARGS` en el script): `optimizer=auto`, `amp=True`, `cache=ram`, `device=0`, `batch=-1` (autobatch — **el protocolo pendiente es loguear el batch real que Ultralytics decide**, no está automatizado todavía), `close_mosaic=15`.

> ⚠️ Bug menor detectado en `run_experiment.py`: la llamada `model.train(torch.cuda.empty_cache(), ...)` pasa el valor de retorno de `torch.cuda.empty_cache()` (que es `None`) como primer argumento posicional de `model.train()`. Probablemente no rompe la ejecución, pero es código frágil — la intención era llamar `torch.cuda.empty_cache()` como *statement* aparte antes del train, no pasarlo como argumento. Revisar antes de confiar en este script para runs largos.

---

## 9. Pendientes conocidos y recomendaciones para quien continúe

Esta sección es intencionalmente la más importante del documento para el handoff.

### 9.1 Prioridad alta — Reproducibilidad del entorno

- `pyproject.toml` declara `requires-python = ">=3.10"` sin cota superior. **Añadir `<3.13`** para que un `pip install` en una máquina con Python 3.13+ falle rápido con un mensaje claro, en vez de fallar de forma confusa por incompatibilidad de alguna dependencia (era una acción pendiente ya identificada antes de este handoff).
- `requirements.txt` y `pyproject.toml` **no incluyen `ultralytics`, `torch` ni `albumentations`**, pese a que `training/run_experiment.py` y `training/custom_albumentations.py` los importan directamente. Una instalación limpia con `pip install -e .` **no dejará el entorno de entrenamiento funcional**. Acción recomendada: consolidar todas las dependencias reales (ver imports de `src/balsa_vision/`, listadas en la sección 10) en `pyproject.toml`, con `requirements.txt` generado a partir de ese archivo (o eliminado, para no mantener dos fuentes de verdad).

### 9.2 Prioridad alta — Completar el registro experimental de la Fase 5

- `reports/experiments/experiment_results.csv` está vacío. Ningún run OFAT quedó registrado con el framework de tracking construido para ese propósito, aunque sí existe al menos un checkpoint entrenado (`exp-yolo26s-2-4.pt`) fuera de ese framework. Antes de tomar una decisión de modelo final, se necesita: (a) correr o re-correr el matriz OFAT completo con `run_experiment.py`, o (b) si `exp-yolo26s-2-4.pt` ya es suficientemente bueno, documentar retroactivamente su configuración y métricas en el CSV para no perder esa información.
- Revisar y unificar `configs/training/hyp.yaml` vs. `configs/training/training_config.yaml` (ver nota de coherencia en sección 7).

### 9.3 Prioridad media — Limpieza de código exploratorio

- `scripts/dev/testing_inference_video.py` tiene **rutas absolutas de Windows hardcodeadas** (`C:\Users\ASUS_TUF_I7\...`). Es útil como referencia de cómo correr inferencia sobre video con el modelo `.pt` directamente (sin pasar por ONNX), pero no es ejecutable tal cual en otra máquina. Convertir a script parametrizado por CLI si se va a mantener como herramienta.
- `configs/classes.yaml` usa el nombre `nudillo` (con otras clases futuras comentadas: `nudo_hueco`, `honeycomb`, etc.), mientras que el resto del proyecto (reportes, `training_config.yaml`, `experiment_tracking.py`) usa `nudillo_nudohueco`. **Verificar que esto no cause un mismatch de índices de clase entre el modelo entrenado y el pipeline de inferencia** antes de desplegar — es el tipo de bug que falla silenciosamente (el sistema reporta detecciones con el nombre de clase incorrecto en vez de fallar con error).

### 9.4 Prioridad media — Completar Fase 7 (optimización para Jetson)

- El runner ONNX (`OnnxYoloRunner`) existe y funciona con `CPUExecutionProvider` (ver `configs/model.yaml`), pero **no hay evidencia en el repo de export a TensorRT, cuantización FP16/INT8, ni de haber corrido nada en un Jetson Orin Nano físico todavía**. Esto es trabajo greenfield completo.

### 9.5 Prioridad baja / trabajo greenfield — Fases 8 en adelante

No hay código de: captura desde la cámara ADLINK real (`CameraSource` no está implementado, solo el protocolo `FrameSource` que lo permitiría), interfaz gráfica, base de datos de inferencias históricas, ni integración con sistemas corporativos. Todo esto está en el plan original discutido pero **no iniciado en código**.

### 9.6 Riesgo abierto más importante del proyecto

La brecha estación-estática vs. banda-en-movimiento está **tratada por diseño** (Motion Blur calibrado a priori) pero **no validada con datos reales de producción**. En cuanto haya oportunidad de capturar video o imágenes de la banda transportadora real, se debe: (a) medir cuánto motion blur real hay, (b) recalibrar el parámetro `p` y el `blur_limit` de `MotionBlur` en `custom_albumentations.py` contra esa medición, y (c) idealmente añadir un pequeño set de validación capturado en banda real (no solo estación estática) para tener una métrica de generalización honesta.

---

## 10. Dependencias (estado real, no el declarado en `requirements.txt`)

Basado en los imports reales del código en `src/balsa_vision/` y `scripts/`:

| Librería | Uso |
| --- | --- |
| `ultralytics` | Entrenamiento (`YOLO`), augmentation nativa |
| `torch` | Backend de entrenamiento, gestión de VRAM (`torch.cuda.empty_cache()`) |
| `albumentations` | Transforms custom aprobados (MotionBlur, CoarseDropout, GaussNoise) |
| `opencv-python` (`cv2`) | Todo el preprocesamiento geométrico/fotométrico, lectura/escritura de imágenes, dibujo de bboxes |
| `numpy` | Manipulación de arrays de imagen y tensores |
| `onnxruntime` | Inferencia del modelo exportado a ONNX |
| `PyYAML` | Carga de toda la configuración en `configs/` |
| `scikit-learn` | `StratifiedGroupKFold` para el re-split sin leakage |
| `imagehash` + `Pillow` | Perceptual hashing para detección de duplicados |
| `matplotlib` | Generación de gráficos en los reportes de `dataset_analysis/` |
| `requests` | Descarga/reintento de imágenes desde exports `.ndjson` de Ultralytics HUB |
| `python-dotenv` | Carga de variables de entorno desde `.env` |
| `pytest`, `ruff`, `mypy` | Testing, linting y type-checking (grupo `dev` de `pyproject.toml`) |

---

## 11. Flujo de trabajo end-to-end (referencia rápida de comandos)

```bash
# 1. Inspeccionar el export crudo de Ultralytics HUB antes de convertir
python scripts/inspect_ndjson_schema.py --input dataset.ndjson

# 2. Analisis del dataset (repetir cada script relevante de dataset_analysis/)
python -m balsa_vision.dataset_analysis.roboflow_source_leakage --root-dir <dataset> --ndjson <archivo.ndjson> --output-dir reports/dataset_analysis

# 3. Corregir el split (elimina el leakage)
python -m balsa_vision.dataset_analysis.resplit_by_source --root-dir <dataset> --output-dir <dataset_resplit>

# 4. Preprocesamiento: crop + CLAHE
python -m balsa_vision.preprocess.panel_crop_dataset --root-dir <dataset_resplit> --ndjson <archivo.ndjson> --output-dir <dataset_cropped>
python -m balsa_vision.preprocess.clahe_dataset --input-dir <dataset_cropped> --output-dir <dataset_preprocessed>

# 5. Entrenamiento (un experimento del matriz OFAT)
python -m balsa_vision.training.run_experiment --experiment-id <id> --model yolo11n.pt --data-root <dataset_preprocessed> --hyp configs/augmentation/hyp_balsa_defects_full.yaml

# 6. Inferencia local (modo folder, sobre imagenes ya en disco, requiere modelo .onnx)
python scripts/infer.py --source folder --folder <ruta_imagenes> --config-dir configs
```

---

## 12. Contacto y continuidad

Este proyecto fue desarrollado íntegramente en este repositorio hasta la fecha de este README. La persona que lo desarrolló (Axel Anzules) deja la empresa el mismo día de esta entrega. No hay más contexto que el documentado aquí, en el código (docstrings extensos en cada script, escritos deliberadamente para este propósito de continuidad), y en los comentarios inline de `configs/training/hyp.yaml`.

**Recomendación de onboarding para quien tome el proyecto:** leer, en orden, `src/balsa_vision/dataset_analysis/roboflow_source_leakage.py`, `src/balsa_vision/preprocess/panel_cropper.py`, y `configs/training/hyp.yaml` — esos tres archivos, con sus docstrings, explican el 80% de las decisiones no obvias del proyecto.
