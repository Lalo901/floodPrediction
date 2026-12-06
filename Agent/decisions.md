# Bitácora de Decisiones y Hallazgos (ADR Ligero)

Registro corto de decisiones técnicas verificadas durante el proyecto. Sirve como respaldo para la defensa de 15 minutos.

---

## 2026-11-23 — Auditoría inicial del proyecto y alineación al MVP

### Hallazgos verificados en disco
- **Dataset Sen1Floods11 completo:** ubicado en `dataset/data/` y `dataset/splits/flood_handlabeled/` (sin subcarpeta `v1.1`).
  - `HandLabeled`: 446 chips de `S1Hand` (`float32`, VV/VH en dB, con `NaN`s), `S2Hand` (`int16`, 13 bandas L1C), `LabelHand` (`int16`, `{-1, 0, 1}`), `JRCWaterHand` y `S1OtsuLabelHand`.
  - `WeaklyLabeled`: 4,384 chips con etiquetas automáticas.
  - Splits oficiales exactos: 252 train, 89 valid, 90 test, 15 Bolivia.
  - Metadatos completos en `dataset/Sen1Floods11_Metadata.geojson`.
- **Hardware local:** sin GPU NVIDIA (`CPU only`), lo que confirma que el entrenamiento de DeepLabV3+ debe correr en Google Colab.
- **Problemas detectados en la versión anterior (archivada en `_legacy/`):**
  - Conflicto de arquitectura (Gradio + DuckDB + 2 entornos mamba vs Streamlit + SQLite + Docker).
  - `random_forest_balanced.joblib` pesaba **2.0 GB** (inviable en Hugging Face Space).
  - Scripts antiguos tenían bugs críticos con `-1` (NoData) y `NaN`s en S1 (`CrossEntropyLoss` sin `ignore_index=-1`, bitwise `&`/`|` sobre `-1`, normalización incorrecta sobre dB).

### Decisiones tomadas
1. **SDD liviano en `Agent/`:** separar contrato estable (`spec.md`), plan vivo (`plan.md`) y bitácora (`decisions.md`), con `AGENTS.md` breve en la raíz.
2. **Solo `HandLabeled` (446 chips) para el MVP:** descartar los 4,384 `WeaklyLabeled` para evitar entrenar sobre ruido automático de umbrales y evitar multiplicar por 10× las descargas de terreno en GEE. Mantenerlos en disco sin borrar como trabajo futuro.
3. **Métrica principal congelada:** **Flood IoU** (clase 1 = agua), descartando `label == -1` y acumulando `TP/FP/FN` globalmente por split y por evento.
4. **Modelos livianos para CPU del Space:** limitar complejidad de RF para mantenerlo `< 50 MB`; usar `DeepLabV3+` con encoder `resnet34` exportado a **ONNX** (`onnxruntime`).
5. **Respaldo seguro:** código y modelos antiguos movidos a `_legacy/` (excluido de git) sin tocar `dataset/`.

---

## 2026-11-23 — EDA `HandLabeled` (446 chips) y Baseline Oficial S1 Otsu

Ejecutado con `training/eda_and_baseline.py` y `core/metrics.py` (ignorando estrictamente `label == -1`). **0 archivos faltantes** en los 446 chips (`S1Hand`, `S2Hand`, `LabelHand`, `JRCWaterHand`, `S1OtsuLabelHand`).

### Resumen por split (piso a superar)

| Split | Chips | S1 NaN % | Label `-1` % | Agua % (válidos) | Otsu Flood IoU | Otsu F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 252 | 2.01% | 13.26% | 9.51% | 0.4513 | 0.6219 | 0.5691 | 0.6855 |
| `valid` | 89 | 0.94% | 13.01% | 11.03% | **0.5056** | 0.6716 | 0.6329 | 0.7155 |
| `test` | 90 | 2.38% | 13.04% | 12.51% | **0.5458** | 0.7062 | 0.6811 | 0.7332 |
| `bolivia` | 15 | 10.33% | 27.07% | 15.86% | **0.6972** | 0.8216 | 0.7809 | 0.8667 |

### Hallazgos clave para modelado y presentación
- **Fallo físico de SAR puro en zonas áridas:** `Pakistan` (IoU `0.1518`, Precision `0.1627`) y `Somalia` (IoU `0.1506`, Precision `0.1710`) sufren falsos positivos masivos porque la arena/suelo seco plano tiene baja retrodispersión radar similar al agua. Esto justifica físicamente incorporar **HAND/Slope (Config A)** y **Sentinel-2 NDWI/MNDWI (Config B)**.
- **`NaN`s críticos en S1:** 46 chips tienen `NaN`s en `S1Hand` (incluyendo **8 de los 15 chips de Bolivia**, 10.33% de píxeles). Todo modelo debe limpiar/enmascarar `NaN`s antes de inferencia.
- **Mapeo de nombres:** en `Sen1Floods11_Metadata.geojson` el evento figura como `Cambodia` (`Colombia` no tiene chips `HandLabeled`), mientras que los archivos usan el prefijo `Mekong_*`.

---

## 2026-11-23 — Prueba de Paridad GEE (Decisión Día 3): **APROBADA (PASS)**

Ejecutado con `training/gee_parity_check.py` (proyecto `flood-mapper-mvp`) comparando `S1Hand` y `S2Hand` locales contra `COPERNICUS/S1_GRD` y `COPERNICUS/S2_HARMONIZED` (L1C) vía `ee.data.computePixels` en grilla exacta 512×512:

| Chip | S1 VV corr (MAE dB) | S1 VH corr (MAE dB) | S2 B2–B12 corr |
|---|---:|---:|---:|
| `Bolivia_195474` | **1.0000** (`0.000`) | **1.0000** (`0.000`) | **0.9954 – 0.9982** |
| `Ghana_103272` | **1.0000** (`0.000`) | **1.0000** (`0.000`) | **1.0000** |
| `Spain_1167260` | 0.7367 *(3 escenas en ±1d)* | 0.6974 *(3 escenas en ±1d)* | **0.9718 – 0.9964** |

### Decisiones derivadas
- **GEE en vivo continúa en el MVP** (Fase 3), siempre manteniendo modo offline + subida de GeoTIFF como respaldo.
- Para inferencia S2 en vivo usar siempre **`COPERNICUS/S2_HARMONIZED` (L1C)** — no `S2_SR_HARMONIZED` (L2A) — para preservar paridad exacta con `S2Hand`.
- Para DEM usar el asset vigente **`COPERNICUS/DEM/GLO30_2024_1`** (el antiguo `GLO30` figura deprecado en GEE).

---

## 2026-11-23 — Entrenamiento y Ablación de Modelos de Árboles (Fase 2)

Entrenamiento ejecutado con `training/train_trees.py` optimizando **Flood IoU** en `valid` vía Optuna, calibrando threshold en 100% de `valid` y evaluando una sola vez en `test` (90 chips) y `bolivia` (15 chips).

### Tabla Comparativa de Modelos (Registrados en SQLite `data/flood.db`)

| Modelo | Configuración | Features | Val IoU | Test IoU | Test F1 | Test Prec | Test Rec | Bolivia IoU | Tamaño |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline Otsu** | S1 (VH) | 1 | 0.5056 | 0.5458 | 0.7062 | 0.6811 | 0.7332 | 0.6972 | — |
| `lightgbm_S1_only` | Solo S1 | 8 | 0.5904 | 0.6217 | 0.7667 | 0.7930 | 0.7421 | 0.6039 | **0.34 MB** |
| `lightgbm_A` | S1 + Terreno | 11 | 0.5859 | 0.6318 | 0.7744 | 0.8185 | 0.7347 | 0.5644 | **0.43 MB** |
| `rf_A` | S1 + Terreno | 11 | 0.5925 | **0.6366** | 0.7779 | 0.8256 | 0.7355 | 0.5659 | **8.88 MB** |
| `lightgbm_B` | S1 + S2 + Terreno | 21 | 0.8752 | **0.8869** | 0.9401 | 0.9490 | 0.9313 | **0.8338** | **0.38 MB** |
| `rf_B` | S1 + S2 + Terreno | 21 | 0.8832 | **0.8926** | 0.9433 | 0.9526 | 0.9341 | **0.8338** | **7.24 MB** |

### Conclusiones de la Ablación (verificadas por evento)
1. **Terreno (Config A vs Solo S1 en árboles):** sumar `Slope + HAND + DEM_rel` mejora claramente llanuras aluviales húmedas como `Paraguay` (`0.56 -> 0.65`, `+9 pts`) y sube `+1.0 a +1.5 pts` el Test global (`0.622 -> 0.637`), **pero no resuelve zonas áridas planas** (`Pakistan`: `0.16`, `Somalia`: `0.27–0.28`) porque la arena seca también yace en zonas de `HAND` bajo, y reduce `-4 pts` en `Bolivia` (`0.604 -> 0.564`) por leve sobreajuste tabular a la topografía de otros países.
2. **Salto decisivo con Sentinel-2 (Config B):** agregar Sentinel-2 L1C + `NDWI`/`MNDWI`/`AWEI` resuelve el fallo físico del SAR en zonas áridas (`Pakistan`: `0.16 -> 0.87`, `Somalia`: `0.27 -> 0.91`) y eleva el Test global a **`0.8926`** (Bolivia **`0.8338`**).
3. **Contexto espacial en DeepLabV3+ (Config A):** supera ampliamente a los árboles en Test (`0.6889`) y recupera por completo la generalización en Bolivia (`0.6949`, `+12.9 pts` sobre árboles A).
4. **Modelos ultra livianos para CPU en Space:** Random Forest pasó de los **2.0 GB** legacy a **7.2–8.9 MB** y LightGBM pesa **< 0.5 MB**. Todos quedaron empaquetados bajo `FloodModel` en `models/` y registrados en SQLite.

---

## 2026-11-23 — DeepLabV3+ Config A (Colab GPU -> ONNX) y Validación Fase 3

### DeepLabV3+ (`resnet34`, Config A: 11 canales S1 + Terreno)
Entrenado en Google Colab (GPU T4, 40 épocas, crops 256×256, `MaskedBCEDiceLoss` ignorando `-1`):
- **Valid (thr=0.475):** `IoU = 0.6773`, `F1 = 0.8076`
- **Test (90 chips):** **`IoU = 0.6889`**, `F1 = 0.8158`, `Prec = 0.8157`, `Rec = 0.8159` (**+5.2 pts** sobre `rf_A` y **+14.3 pts** sobre Otsu)
- **Bolivia (15 chips, OOD):** **`IoU = 0.6949`**, `F1 = 0.8200`, `Prec = 0.8219`, `Rec = 0.8181` (**+12.9 pts** sobre árboles en Config A)
- **Exportación ONNX:** PyTorch 2.x con `dynamo=True` separaba los pesos en `.onnx.data` (0.27 MB + 85 MB). Se re-exportó con `dynamo=False` (`opset_version=17`) obteniendo un único archivo autocontenido `deeplabv3plus_A.onnx` (**89.8 MB**), verificado con `onnxruntime` CPU.
### DeepLabV3+ (`resnet34`, Config B: 21 canales S1 + S2 + Terreno)
Entrenado en Google Colab (GPU T4, 40 épocas, re-export autocontenido `dynamo=False`, `90.0 MB`):
- **Valid (thr=0.575):** `IoU = 0.8240`, `F1 = 0.9035`
- **Test (90 chips):** `IoU = 0.8311`, `F1 = 0.9078`, `Prec = 0.9144`, `Rec = 0.9013`
- **Bolivia (15 chips, OOD):** `IoU = 0.7937`, `F1 = 0.8850`, `Prec = 0.9414`, `Rec = 0.8350`
- **Conclusión honesta DL vs Árboles:** en **Config A (SAR ruidoso)** gana claramente DeepLabV3+ (`0.6889` test / `0.6949` Bolivia vs `0.637` / `0.566` de RF A); en **Config B (con índices ópticos S2 limpios sobre 252 chips)** ganan **RF B (`0.8926`)** y **LightGBM B (`0.8869`)** con `< 8 MB` y mucha mayor velocidad en CPU.

### Validación End-to-End Fase 3 y Correcciones de Auditoría
- Aplicadas todas las correcciones de `Agent/auditoria.md` sin requerir reentrenar ningún modelo:
  - `core/inference.py`: sliding window ONNX con solapamiento (`overlap=32`) y ventana coseno.
  - `core/data.py`: clip exacto al polígono en GEE, Cloud Score+ sobre el polígono para nubes S2, `dem_rel` a escala métrica fija (~510 m), unión JRC+MERIT para agua permanente, sanitización de nombres y `GEE_PROJECT_ID` solo desde entorno.
  - `app/main.py` + `app/layers.py`: capa **Mapa de Errores (TP/FP/FN)**, ocultado botón fantasma en modo GEE, `event_id` y rutas relativas en SQLite, rotación automática de `data/outputs/`.
  - `Dockerfile` actualizado con `.[gee,ai]`, links relativos portables en `AGENTS.md`/`Agent/plan.md`, `ruff check` limpio y suite `pytest` compatible con CI.

- **Verificación CPU (`training/register_onnx.py`, `Bolivia_103757`, 512×512 con sliding window + overlap 32):**
  - `deeplabv3plus_A` (SQLite `id=6`): **`0.79s`** en CPU (`IoU = 0.8024`, `F1 = 0.8904`).
  - `deeplabv3plus_B` (SQLite `id=7`): **`0.76s`** en CPU (`IoU = 0.8540`, `F1 = 0.9212`).
  - Los **7 modelos** del MVP están activos y verificados en `data/flood.db`.

---

## 2026-11-24 — Fase 4 Bloque 1: Módulo Extensible de Asistente IA (`ai/`)

### Arquitectura y decisiones
- **Desacoplamiento total:** lógica de IA aislada en `ai/` (`security.py`, `providers.py`, `tools.py`, `agent.py`, **0 imports de Streamlit**) y vista en `app/assistant_panel.py`, permitiendo reutilizar el mismo núcleo en CLI, API o plugins futuros.
- **Multi-proveedor extensible:** `AnthropicProvider` nativo + `OpenAICompatibleProvider` cubriendo **Google Gemini** (`generativelanguage.googleapis.com/v1beta/openai/`), **OpenAI**, **OpenRouter**, **Groq**, **cualquier endpoint OpenAI HTTPS personalizado** y **Ollama / LM Studio local** (solo `APP_MODE=local`, con auto-descubrimiento `/api/tags`).
- **Herramientas acotadas + auditoría:** 7 herramientas en whitelist (`get_analysis_summary`, `get_top_hotspots`, `get_zonal_stats`, `filter_by_min_area`, `compare_models`, `list_registered_models`, `get_export_info`), cero ejecución libre de código, 100% registradas en SQLite (`tool_calls`).
- **Modo rápido CPU + fallback local:** `force_single_turn=True` (por defecto en modelos locales sin GPU como `gemma4-ajustado:latest` 8B) y fallback automático cuando un modelo no soporta tool calling nativo.
- **Seguridad verificada (`tests/test_ai_module.py`):** anti-SSRF en `validate_endpoint_url` (bloquea `169.254.169.254`, loopback y RFC1918 en `APP_MODE=space`), redacción automática de API keys en errores y `__repr__`, confirmación de privacidad para proveedores externos y límite de 4 rondas de tools.
- **Fix modelos "thinking" en Ollama (`gemma4-ajustado:latest`):** se agregó `disable_thinking=True` (`extra_body={"think": False}`) + fallback a `reasoning_content`/`reasoning` y reintento automático a solo-texto cuando un modelo no soporta visión multimodal.

---

## 2026-11-25 — UX GIS de Escritorio sin Iconos, Conectores GIS y Administrador de Complementos

### Decisiones y mejoras implementadas
- **Interfaz map-first sin iconos (`app/main.py`):** mapa interactivo visible desde el arranque (>80% del ancho con `Datos` abierto, 100% al cerrar), barra superior uniforme con menús desplegables `st.popover` de ancho fijo (`390 px`) para `Herramientas`, `Complementos` y `Ayuda`, `LayerControl` compacto oscuro (`215 × 215 px`) con scroll vertical, control rápido de opacidad (`40–100%`) y enfoque directo a Focos Críticos `#1–#5` (`zoom=15`).
- **Buscador geográfico (`core/geocoding.py`):** geocodificación por país/provincia/ciudad (Nominatim HTTPS con caché 1 h) y coordenadas directas `lat, lon` offline.
- **Mapas base verificados sin API key:** `Satélite` (Esri Imagery), `Calles` (OSM), `Relieve` (Esri NatGeo World Map, ~110–267 ms por tile vs ~1,456 ms de OpenTopoMap) y `Oscuro` (Esri Dark Gray Base + Reference, reemplazando CARTO tras cierre de tiles sin API key).
- **Conectores GIS y Plugins (`core/exports_gis.py`, `plugins/manager.py`, `app/plugins_panel.py`):** exportación directa de estilos QGIS (`.qml`), capas MapLibre/GeoLibre (`.json`), buffer métrico UTM (`+50/+100/+250/+500 m`), Reporte Ejecutivo (`.md`) y catálogo open-source en lista blanca (`whitebox`, `osmnx`, `rasterstats`, `contextily`, `leafmap`) instalable únicamente en `APP_MODE=local` con confirmación en 2 pasos.
- **Historial navegable + latencia:** tabla clicable (`on_select="rerun"`) con `Cargar en el Mapa` (offline + GeoTIFF guardados en `data/outputs/` sin duplicar filas SQLite), validación anti path-traversal (`_safe_output_file`) y caché de overlays PNG/buffers (`26 passed` en `pytest`, `0` avisos en `ruff`).

---

## 2026-12-06 — Modelos Ópticos Independientes (`Config S2_only`), GeoPDF Imprimible, Cortina Vertical y Argenmap (IGN)

### Motivación
En eventos reales de Argentina (p. ej. Zárate–Campana mayo 2025), Sentinel-1 tuvo baches orbitales de 12 días (`15/05` → `27/05`), mientras Sentinel-2 pasó totalmente despejado el `22/05` (`0.0%` nubes). Para aprovechar esas pasadas ópticas sin inventar bandas SAR ni sobreestimar agua en sombras urbanas, se incorporó búsqueda independiente `S2` en GEE (`<= 50%` nubes tile, con override opcional `35%–50%` y bloqueo duro `> 50%`) y se entrenaron 2 modelos supervisados dedicados en **`Config S2_only`** (13 features: `Slope`, `HAND`, `DEM_rel` + 6 bandas S2 L1C + `NDWI`, `MNDWI`, `NDVI`, `AWEI`), sobre los mismos 446 chips `HandLabeled` de `Sen1Floods11` (ignorando `-1`).

### Tabla Comparativa — Config `S2_only` (Solo Sentinel-2 + Terreno)

| Modelo | Tipo | Features | Val IoU | Test IoU | Test F1 | Test Prec | Test Rec | Bolivia IoU (OOD) | Tamaño |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s2_mndwi_terrain` | Físico-estadístico (baseline) | 4 | — | — | — | — | — | `0.7050` | `0.00 MB` |
| `lightgbm_S2_only` | LightGBM (Optuna 20 trials) | 13 | 0.8769 | **0.8869** | 0.9401 | 0.9493 | 0.9310 | **0.8360** | **0.36 MB** |
| `rf_S2_only` | Random Forest (Optuna 12 trials) | 13 | **0.8809** | **0.8923** | **0.9431** | **0.9542** | **0.9323** | **0.8351** | **5.42 MB** |

### Hallazgos y mejoras GIS integradas
- **Salto de precisión óptica (+13 pts en Bolivia):** `rf_S2_only` (`0.8923` Test IoU, `5.42 MB`) y `lightgbm_S2_only` (`0.8360` Bolivia OOD IoU, récord global en Bolivia con apenas `0.36 MB`) prácticamente igualan a `Config B` multimodal sin requerir Sentinel-1, manteniendo aislamiento estricto de modelos por sensor en la interfaz.
- **GeoPDF ISO 32000 imprimible (`core/exports_gis.py`):** lámina clara de impresión con imagen satelital lindera (`Esri World Imagery` re-muestreada exactamente de Web Mercator a WGS84), contorno punteado del ROI, título dinámico por geocodificación inversa (`core/geocoding.py`), barra de escala gráfica, `CRS: EPSG:4326` al pie y panel `REFERENCIAS`.
- **Visor GIS operativo (`app/main.py`):** cortina vertical arrastrable (`Cortina`) que recorta `.leaflet-overlay-pane` sobre el mapa base, mapa base oficial **`Argenmap (IGN)`**, `S1 SAR` en escala de grises radar, recorte estricto de terreno/S2 al AOI y validación anti-subida de máscaras de salida en `load_uploaded_geotiff`.

---

<!-- Próximas entradas esperadas:
## YYYY-MM-DD — Fase 4 Bloque 2: Bootstrap HF Hub, Docker y Deploy en Hugging Face Space
-->

