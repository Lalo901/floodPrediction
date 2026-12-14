---
title: Flood Mapper MVP
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---

# 🌊 Flood Mapper MVP

Sistema de detección de **agua superficial e inundaciones** sobre imágenes **Sentinel-1 (SAR)** y **Sentinel-2 (óptico L1C)** combinadas con variables de terreno relativo (**Slope**, **HAND**, **DEM relativo**), entrenado offline sobre los 446 chips `HandLabeled` de **Sen1Floods11** y desplegable con **Streamlit + Docker / Hugging Face Space**.

> **Nota científica:** La aplicación detecta **agua superficial presente** en una escena satelital en una fecha dada; **no** predice zonas de riesgo futuro ni reemplaza un análisis hidrológico profesional.

---

## Resultados Verificados (Sen1Floods11 `HandLabeled`, ignorando `label == -1`)

Métrica principal: **Flood IoU** (índice Jaccard de la clase agua acumulado globalmente). Todos los hiperparámetros y umbrales se calibraron exclusivamente en `valid` (89 chips) y se evaluaron una sola vez en `test` (90 chips) y en `Bolivia` (15 chips, evento geográfico no visto).

| Modelo | Configuración | Features | Val IoU | **Test IoU** | Test F1 | **Bolivia IoU** | Peso |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline Otsu** (oficial S1) | Solo S1 (VH) | 1 | 0.5056 | 0.5458 | 0.7062 | 0.6972 | — |
| `lightgbm_S1_only` | Solo S1 (ablación) | 8 | 0.5904 | 0.6217 | 0.7667 | 0.6039 | 0.34 MB |
| `lightgbm_A` | **Config A** (S1 + Terreno) | 11 | 0.5859 | 0.6318 | 0.7744 | 0.5644 | 0.43 MB |
| `rf_A` | **Config A** (S1 + Terreno) | 11 | 0.5925 | 0.6366 | 0.7779 | 0.5659 | 8.88 MB |
| **`deeplabv3plus_A`** (`resnet34` ONNX) | **Config A** (S1 + Terreno) | 11 | **0.6773** | **0.6889** | **0.8158** | **0.6949** | 85.7 MB |
| `deeplabv3plus_B` (`resnet34` ONNX) | **Config B** (S1 + S2 + Terreno) | 21 | 0.8240 | 0.8311 | 0.9078 | 0.7937 | 85.8 MB |
| `lightgbm_B` | **Config B** (S1 + S2 + Terreno) | 21 | 0.8752 | 0.8869 | 0.9401 | 0.8338 | 0.38 MB |
| **`rf_B`** | **Config B** (S1 + S2 + Terreno) | 21 | **0.8832** | **0.8926** | **0.9433** | **0.8338** | 7.24 MB |
| `lightgbm_S2_only` | **S2_only** (S2 + Terreno) | 13 | 0.8769 | 0.8869 | 0.9401 | **0.8360** | 0.36 MB |
| `rf_S2_only` | **S2_only** (S2 + Terreno) | 13 | 0.8809 | 0.8923 | 0.9431 | 0.8351 | 5.42 MB |

- **Config A (operativa todo-clima):** funciona bajo nubes densas usando radar SAR + terreno (`COPERNICUS/DEM/GLO30_2024_1` + `MERIT Hydro hnd`). Aquí **`DeepLabV3+ A`** lidera claramente (`+5.2` pts en Test y `+12.9` pts en Bolivia sobre árboles) porque aprovecha el contexto espacial frente al ruido SAR, e infiere un chip `512×512` en **`0.79 s` en CPU** vía ONNX Runtime.
- **Config B (despejado S1 + S2 + Terreno) y S2_only (solo óptico + Terreno):** incorporan 6 bandas Sentinel-2 L1C + índices `NDWI`, `MNDWI`, `NDVI`, `AWEI`, resolviendo zonas áridas (`Pakistan`: `0.16 → 0.87`, `Somalia`: `0.27 → 0.91`). Con señal óptica limpia, **`RF` / `LightGBM`** superan a `DeepLabV3+ B` con una fracción del tamaño (`0.36–7.24 MB` vs `85.8 MB`) e inferencia en `< 1 s` en CPU. En la app, Config B se habilita con cobertura de nubes `≤ 35%` (con opción manual hasta `50%` y advertencia si no hay pasada radar S1, habilitando los modelos `S2_only`).

---

## Características de la App

- **3 fuentes de datos unificadas ([`core/data.py`](core/data.py)):**
  - **Modo Offline:** chips `HandLabeled` de Sen1Floods11 (y escenas demo precargadas) con cálculo de **Flood IoU en vivo** y capa **Mapa de Errores accesible para daltonismo (`TP` azul / `FP` naranja / `FN` magenta)** contra `LabelHand`.
  - **Subida de GeoTIFF:** S1 (`VV`, `VH` en dB) + opcional S2 con validación y co-registro de CRS/resolución + enriquecimiento automático de terreno vía GEE.
  - **Polígono en vivo (Google Earth Engine):** dibujo en mapa `streamlit-folium` (máx. 20 km/lado), clip exacto al polígono, máscara de nubes **Cloud Score+** y descarga de terreno (`Copernicus DEM 30 m`, `MERIT Hydro HAND 90 m`) + agua permanente (`JRC GSW ≥ 80%` + `MERIT`).
- **Visor operativo, postproceso y cartografía SIG ([`app/main.py`](app/main.py), [`core/postproc.py`](core/postproc.py), [`core/analytics.py`](core/analytics.py), [`core/exports_gis.py`](core/exports_gis.py)):**
  - **Perfil 1 de capas operativas** siempre visible (`Agua detectada`, `Agua permanente`, `Franja cota baja` con Buffer UTM + HAND, `S2 RGB Natural`) y **cajón colapsable de capas técnicas** (`S1 SAR`, `MNDWI`, `NDWI`, `Probabilidad`, `HAND`, `Pendiente`, etc.) a un clic sin recargar el mapa.
  - **Tooltips translúcidos interactivos** con área exacta en hectáreas, probabilidad del modelo y coordenadas WGS84, **cortina vertical comparativa** y mapa base oficial **Argenmap (IGN)**.
  - **Comparación directa de 2 modelos** en una sola corrida (`Δ ha`, `Δ Flood IoU` y capa de consenso/discrepancia).
  - Desglose de **Probabilidad del modelo (`P ≥ 0,8`)**, **5 mayores cuerpos de agua** con coordenadas interiores (*polylabel*) y cálculo de **hectáreas en CRS métrico UTM**.
  - Exportación **GeoPDF multicapa a 300 DPI (ISO 32000)** listo para imprimir y formatos estándar **GeoTIFF**, **GeoJSON** y **GeoPackage (`.gpkg`)** compatibles con herramientas **SIG (QGIS, ArcGIS, etc.)**, además de persistencia en **SQLite (`data/flood.db`)**.
  - Pestaña **Modelos** didáctica (con desplegables de variables de entrada, guía de lectura y detalle técnico completo) y **Asistente IA opcional** (BYOK / Ollama local).

📘 **Guía completa de uso para operadores y usuarios finales:** [DOCUMENTACION.md](DOCUMENTACION.md)

---

## Instalación y Ejecución Local

Requiere **Python 3.11 o 3.12**. Las dependencias están declaradas en [`pyproject.toml`](pyproject.toml) (no requiere `requirements.txt` separado).

### Opción A — Con `pip` estándar (sin herramientas extra)

```bash
# 1. Crear y activar entorno virtual (Python 3.11 o 3.12)
python3.12 -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate

# 2. Instalar la aplicación y sus librerías desde pyproject.toml
pip install --upgrade pip
pip install -e ".[train,gee,ai,dev]"

# 3. Configurar variables de entorno (opcional, solo para GEE en vivo o Asistente IA)
cp .env.example .env

# 4. Inicializar la base de datos SQLite
python -m core.db

# 5. Ejecutar los tests automatizados
pytest -q

# 6. Lanzar la aplicación Streamlit
APP_MODE=local streamlit run app/main.py
```

### Opción B — Con [`uv`](https://docs.astral.sh/uv/) (más rápido)

```bash
uv venv --python 3.12
uv pip install -e ".[train,gee,ai,dev]"
cp .env.example .env
.venv/bin/python -m core.db
.venv/bin/pytest -q
APP_MODE=local .venv/bin/streamlit run app/main.py
```

> **Nota importante sobre pesos y datos:** Por buenas prácticas de versionado (`.gitignore`), el repositorio y el paquete ZIP no incluyen pesos binarios (`*.joblib`, `*.onnx`), el dataset `Sen1Floods11` (~4 GB) ni credenciales de Google Earth Engine (`.env`).
> - Para re-entrenar los árboles en pocos minutos tras descargar `Sen1Floods11`: `.venv/bin/python training/train_trees.py`.
> - Para habilitar descargas en vivo desde Google Earth Engine: autenticar una cuenta gratuita con `earthengine authenticate` y configurar `GEE_PROJECT` en `.env`.

## Ejecución con Docker

```bash
docker build -t flood-mapper .
docker run -p 8501:8501 -e APP_MODE=local flood-mapper
```

---

## Estructura del Repositorio

```text
├── AGENTS.md                 # Reglas operativas del repositorio
├── DOCUMENTACION.md          # Guía de uso para usuarios finales
├── Agent/
│   ├── spec.md               # Especificación técnica y contratos
│   ├── plan.md               # Plan por fases y estado actual
│   ├── decisions.md          # Bitácora de decisiones y resultados
│   └── auditoria.md          # Auditoría técnica, científica y de seguridad
├── app/                      # Interfaz Streamlit + streamlit-folium (main, layers, assistant_panel)
├── core/                     # db, registry, metrics, features, data, inference, postproc, analytics
├── ai/                       # Módulo extensible de IA (security, providers, tools, agent) — BYOK + Ollama local
├── training/                 # EDA, baseline Otsu, paridad GEE, terreno, árboles y script Colab DL
├── tests/                    # Suite pytest (unitarios + integración E2E)
├── Dockerfile
└── pyproject.toml
```

> Los pesos entrenados (`*.joblib`, `*.onnx`), el dataset `Sen1Floods11` y los secretos (`.env`, claves GEE) están excluidos de git vía `.gitignore`.

---

## Dataset y Atribución

Los modelos fueron entrenados y evaluados exclusivamente sobre los 446 chips etiquetados manualmente (`HandLabeled`) de **Sen1Floods11**:

- **Autores / Paper:** Derrick Bonafilia, Beth Tellman, Tyler Anderson y Erica Issenberg (2020). *"Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1"*, **IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW 2020)**, pp. 835–845.
  - Paper oficial: <https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html>
- **Repositorio oficial e instrucciones de descarga:** <https://github.com/cloudtostreet/Sen1Floods11>
- **Descarga directa (Google Cloud Storage público):** `gs://sen1floods11` (vía `gsutil -m rsync -r gs://sen1floods11/v1.1/ ./dataset/`)
- **Capas auxiliares de terreno y agua permanente:** Copernicus DEM GLO-30 (`COPERNICUS/DEM/GLO30_2024_1`, ESA) y MERIT Hydro v1.0.1 (`MERIT/Hydro/v1_0_1`, Yamazaki et al., 2019), consultadas vía Google Earth Engine.
