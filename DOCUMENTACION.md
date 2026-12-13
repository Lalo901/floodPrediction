# Guía de Uso — Flood Mapper MVP (`DOCUMENTACION.md`)

Manual práctico para operar la aplicación web **Flood Mapper MVP** (Streamlit), interpretar sus mapas y métricas, y exportar resultados geoespaciales.

> **Alcance científico importante:** Esta herramienta detecta **agua superficial presente en una fecha satelital específica**. **No** predice riesgo de inundación futuro ni reemplaza un estudio hidrológico o la verificación en terreno.

---

## Vista general de la interfaz

La interfaz sigue una estética GIS de escritorio limpia, priorizando el mapa desde el inicio:
- **Barra superior:** vistas principales (**Mapa**, **Modelos**, **Historial**), botones acoplables (**Datos**, **Asistente IA**) y menús desplegables uniformes (**Herramientas**, **Complementos**, **Ayuda**).
- **Panel izquierdo (`Datos`):** configuración paso a paso (**1. Fuente de Datos → 2. Modelo → 3. Postproceso**). Puede ocultarse para trabajar con el mapa al 100 % del ancho.
- **Barra del mapa:** buscador geográfico por país, provincia, ciudad o coordenadas `lat, lon`, selector de mapa base (**Satélite**, **Argenmap (IGN)**, **Calles**, **Relieve**, **Oscuro**), opacidad rápida (`40–100 %`), enfoque directo a los 5 mayores cuerpos de agua (`#1–#5`), deslizador **Cortina**, **Referencias** y **GeoPDF**.

---

## 1. Fuente de Datos (`Datos`)

1. **Offline (Sen1Floods11):**
   - Carga escenas reales preprocesadas del benchmark internacional **Sen1Floods11** (`HandLabeled`, chips de 512×512 píxeles a ~10 m).
   - Permite elegir el **Split** (`bolivia`, `test`, `valid` o `demo`), filtrar por evento y seleccionar un chip concreto.
   - En los splits de Sen1Floods11 se dispone de la etiqueta manual (`LabelHand`), habilitando **IoU de este chip** y la capa **Errores (TP/FP/FN)**. En `demo` se guardan recortes propios (por ejemplo, escenas de Argentina) para usarlos sin conexión.
2. **Subir GeoTIFF:**
   - Permite analizar recortes satelitales propios con validación automática de CRS y alineación de grilla a `EPSG:4326`:
     - **Sentinel-1 (obligatorio):** `.tif` de 2 bandas (`VV` y `VH` en dB).
     - **Sentinel-2 (opcional):** `.tif` de 6 bandas (`B2, B3, B4, B8, B11, B12`) o 13 bandas L1C (se reproyecta automáticamente a la grilla de S1 si difieren en proyección o resolución).
     - **Descargar Slope/HAND desde GEE (opcional):** si Earth Engine está activo, descarga el terreno relativo alineado al recorte.
3. **Polígono en vivo (GEE):** *(cuando Google Earth Engine está configurado y `ENABLE_GEE=true`)*
   - Dos modos de extensión espacial:
     - **Alta precisión (A):** hasta `20 × 20 km` (máx. `400 km²`, ~10 m/px).
     - **Macro-cuenca (B):** hasta `35 km/lado` (máx. `900 km²`, ~20–30 m/px).
   - Permite dibujar un rectángulo/polígono o crear un **recuadro rápido de 10 × 10 km** sobre la zona buscada, buscar escenas satelitales (**Sentinel-1 GRD** y **Sentinel-2 L1C `S2_HARMONIZED`** con máscara de nubes **Cloud Score+** `cs_cdf ≥ 0,60` dentro del polígono), elegir fecha y ejecutar el modelo.
   - Tras ejecutar una escena GEE (con S1+S2 o solo S2) o un GeoTIFF, el bloque **Exportación** permite guardarla con nombre personalizado en `data/stacks/` para reabrirla sin conexión desde **Offline → Split `demo`**.

---

## 2. Modelos Entrenados

Todos los modelos se entrenaron offline sobre los **446 chips `HandLabeled`** de Sen1Floods11 (descartando siempre `label == -1`); la app solo realiza inferencia en CPU (`~0,8–1,5 s`). Se organizan en **3 configuraciones**:

| Configuración | Sensores usados | Cuándo usarla | Modelos disponibles |
|---|---|---|---|
| **Config A** | Sentinel-1 (SAR) + Terreno (`Slope`, `HAND`, `DEM_rel`) | **Con nubes, tormentas o de noche** (el radar atraviesa nubes). | **`deeplabv3plus_A`** *(ONNX ~86 MB, mejor contexto espacial)*, `rf_A` (8,9 MB), `lightgbm_A` (0,4 MB) |
| **Config B** | Sentinel-1 + Sentinel-2 L1C (`NDWI`/`MNDWI`/`NDVI`/`AWEI`) + Terreno | **Cielo despejado con pasada S1 y S2 cercanas** (≤ 3 días). | **`rf_B`** (7,2 MB), **`lightgbm_B`** (0,4 MB), `deeplabv3plus_B` (~86 MB) |
| **Config S2_only** | Solo Sentinel-2 L1C + Terreno | **Cielo despejado sin pasada SAR reciente** (evita baches orbitales de S1). | **`rf_S2_only`** (5,4 MB), **`lightgbm_S2_only`** (0,36 MB · mayor IoU en Bolivia: `0,836`) |
| **Ablación** | Solo Sentinel-1 (sin terreno ni S2) | Referencia científica para medir el aporte del terreno. | `lightgbm_S1_only` (0,34 MB) |

- **Control automático de nubes y desfase:** por defecto Config B requiere ≤ 35 % de nubes en S2 sobre el polígono y desfase S1–S2 ≤ 3 días (existe un override diagnóstico opcional entre 35 % y 50 % con advertencia explícita; por encima de 50 % queda bloqueado y en GEE conmuta automáticamente a Config A).
- **Comparar con M2:** permite correr **dos modelos simultáneamente** sobre la misma escena, generando tabla comparativa (`Δ ha`, `Δ IoU chip`, tiempos) y capa de **Consenso / Discrepancia**.

---

## 3. Postproceso

Aplicado de forma homogénea a todos los modelos:
- **Restar agua permanente (`JRC 30 m` + `MERIT 90 m`):** separa cauces y lagos permanentes del agua superficial detectada.
- **Filtro mediana (`1`, `3` o `5` px):** limpia píxeles aislados ("sal y pimienta"); `3 px` es el valor por defecto.
- **Área mínima de polígono (`MMU`):** filtra manchas pequeñas (por defecto `0,10 ha`). Las superficies se calculan siempre reproyectando las geometrías a coordenadas métricas **UTM locales**.

---

## 4. Visor Interactivo, Métricas y Exportación

### Indicadores y metadatos
- **Barra de estado del sensor:** informa el modo operativo activo (multimodal despejado, óptico despejado, todo-clima SAR o advertencia de nubosidad/incertidumbre) y recuerda que **sin agua detectada no implica ausencia total** (posible omisión bajo vegetación).
- **Metadatos obligatorios:** escena, modelo, fechas S1/S2, órbita, `%` de nubes S2, **área válida observada vs encuadre total (`ha`, zona UTM)**, desfase S1–S2 y tiempo en CPU.
- **Tarjetas KPI:**
  - **Agua detectada (ha)** con subconjunto **`Prob. ≥ 0,8`** (la probabilidad de corte propia del modelo define el agua; `P ≥ 0,8` indica el núcleo de mayor probabilidad del modelo).
  - **Agua permanente (ha)**, **% Área válida**, **Polígonos** y —solo en modo demostración con `LabelHand`— **IoU de este chip** (con `Recall`, `F1` y conteos `TP / FP / FN / TN`).

### Capas y controles del mapa
- **Agua detectada (polígonos interactivos):** al pasar el mouse o hacer clic muestra sector, hectáreas, probabilidad media y coordenadas WGS84; en el pie del mapa se visualizan coordenadas del cursor (`MousePosition`), barra de escala y botón pantalla completa (`Fullscreen`).
- **Agua permanente (azul marino)**, **5 mayores cuerpos de agua** (puntos naranjas ubicados mediante *Pole of Inaccessibility* `polylabel`, con tabla y enlace directo a Google Maps), **Franja de cota baja** opcional (`Buffer UTM + HAND ≤ 2 m & Pendiente ≤ 5°`, activable desde **Herramientas**), **S2 RGB**, **S1 SAR**, **MNDWI / NDWI**, **HAND**, **Pendiente**, **Probabilidad** y **Cortina** vertical arrastrable.
- **Validación en modo demostración (`LabelHand`, ignorando `-1`):**
  - **Ground Truth:** verde.
  - **Errores (paleta apta para daltonismo):** **Azul = TP** (acierto), **Naranja = FP** (exceso / falso positivo), **Magenta = FN** (omisión / falso negativo).

### Exportación GIS y GeoPDF multicapa
- **GeoPDF multicapa ISO 32000 (`300 DPI` por defecto o `150 DPI`):** abre desde **GeoPDF** o **Herramientas**. Incluye **capas activables/desactivables (`/OCGs`)** en QGIS, Okular o Adobe Reader, **polígonos vectoriales con atributos clicables (`/UserProperties`: sector, hectáreas, probabilidad, modelo, lat/lon)**, grilla en grados y minutos sexagesimales (`S/O`), mapa regional de **Localización**, marcadores numerados `1–5` con sus hectáreas, bloque de **Validación** únicamente en modo demostración y pie cartográfico completo (`CRS: EPSG:4326`, fuentes, autor, fecha y advertencia de verificación en terreno).
- **Raster y Vector:** **GeoTIFF** (2 bandas: máscara + probabilidad), **GeoJSON**, **GeoPackage (`.gpkg`)**, **Estilo QGIS (`.qml`)**, **Capa MapLibre/GeoLibre (`.json`)**, **Franja de cota baja (`.geojson`)** y **Reporte Ejecutivo (`.md`)**.

---

## 5. Asistente IA (Opcional)

Se activa desde el botón **Asistente IA** en la barra superior:
- **Proveedores:** **Ollama / LM Studio local** (solo `APP_MODE=local`, sin salida de datos) y proveedores **BYOK** (Anthropic, Google Gemini, OpenAI, OpenRouter, Groq o endpoint OpenAI-compatible HTTPS con protección anti-SSRF).
- **Seguridad y auditoría:** las API keys viven solo en memoria de sesión (nunca en SQLite ni archivos). El asistente opera únicamente mediante **7 herramientas acotadas** (`get_analysis_summary`, `get_top_hotspots`, `get_zonal_stats`, `filter_by_min_area`, `compare_models`, `list_registered_models`, `get_export_info`) registradas en `tool_calls`.

---

## 6. Ejecución local rápida

```bash
APP_MODE=local .venv/bin/streamlit run app/main.py
```

1. En **Datos → Offline (Sen1Floods11)**, dejá `bolivia` → `Bolivia_103757` y modelo **`rf_B`** y pulsá **Ejecutar Detección**.
2. Inspeccioná el mapa interactivo, probá la **Cortina**, revisá **Referencias** y exportá el **GeoPDF multicapa (300 DPI)**.
3. Para una escena real en Argentina, cambiá a **Polígono en vivo (GEE)** (o **Offline → Split `demo`** si ya guardaste un recorte) y compará **Satélite** contra **Argenmap (IGN)**.
