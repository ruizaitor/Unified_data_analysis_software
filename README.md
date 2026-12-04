# Herramienta de Preprocesamiento y Análisis Espectral (`spectral-platform`)

> **Versión con datos simulados.** Los 12 ficheros ópticos de referencia en `dataFiles/` conservan
> sus nombres, ejes de longitud de onda, dimensiones y metadatos instrumentales,
> pero sus intensidades son perfiles sintéticos reproducibles. El manifiesto
> [`dataFiles/SIMULATED_DATA.json`](dataFiles/SIMULATED_DATA.json) y
> [`docs/simulated_data.md`](docs/simulated_data.md) describen el alcance y el método de generación.

Plataforma modular en Python para la **ingesta, estandarización, almacenamiento canónico y análisis de datos espectroscópicos** (v1 centrada en **espectroscopía óptica** mediante el paquete `spectral/`, con soporte heredado y hoja de ruta v2 para **espectrometría de masas**). Su objetivo es convertir ficheros heterogéneos generados por distintos instrumentos científicos a un **formato común trazable**, sirviendo como base para cálculos analíticos, visualización interactiva, despliegue cloud y entrenamiento de modelos de **Deep Learning**.

🌐 **Aplicación Web:** [https://spectral-platform-283822119258.europe-west1.run.app/login?next=/](https://spectral-platform-283822119258.europe-west1.run.app/login?next=/)

---

## 🚀 Quick Start (Inicio Rápido)

### 1. Requisitos e Instalación

Requiere **Python >= 3.9**. Se recomienda crear un entorno virtual e instalar el paquete en modo editable con todas sus dependencias opcionales definidas en [`pyproject.toml`](pyproject.toml):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Instalación completa recomendada (incluye storage, ml y dev)
pip install -e ".[all]"

# Alternativa equivalente mediante requirements.txt
pip install -r requirements.txt
```

También puedes instalar únicamente los extras necesarios según el caso de uso (`pip install -e ".[storage]"`, `".[ml]"` o `".[dev]"`).

### 2. Uso desde la CLI

Desde la raíz del proyecto, utiliza [`main.py`](main.py) para indexar en el catálogo DuckDB/Parquet/Zarr y procesar un directorio de datos:

```powershell
# Analizar e indexar dataFiles (almacén por defecto: .spectral_store), sin ventanas emergentes
python main.py --data-dir "dataFiles" --no-plot

# Especificar directorio de almacén canónico y forzar reindexación SHA-256 completa
python main.py --data-dir "dataFiles" --storage-dir ".spectral_store" --reindex --no-plot

# Ejecutar la suite completa de tests
pytest -v
```

### 3. Uso como Librería en Python (`spectral` API Canónica y `SPECTRAL_PROCESSOR`)

Puedes utilizar la API modular [`spectral/`](spectral/) con catálogo indexado en DuckDB, persistencia Parquet/Zarr, funciones analíticas ópticas puras, remuestreo seguro y preparación de datasets para PyTorch:

```python
import numpy as np
from spectral.catalog import SpectralCatalogIndexer
from spectral.query import SpectralQuery
from spectral.analysis.optical import (
    subtract_blank,
    correct_baseline,
    compute_optical_snr,
    compute_replicate_rsd,
)
from spectral.resample import SpectralGridResampler
from spectral.ml import SpectralDataset

# 1. Indexación incremental idempotente en Parquet/Zarr + catálogo DuckDB
indexer = SpectralCatalogIndexer(".spectral_store")
indexer.index_directory("dataFiles")

# 2. Consultas seguras parametrizadas por condiciones físicas ópticas
query = SpectralQuery(indexer)
lamp_df = (
    query.filter(sample_type="calibration_lamp", grating_l_mm=3600.0)
    .filter_wavelength_approx(target_nm=388.0, tolerance_nm=5.0)
    .to_dataframe()
)

# 3. Cálculos analíticos ópticos inmutables y remuestreo sin extrapolación silenciosa
resampler = SpectralGridResampler(method="pchip", out_of_bounds_policy="nan_mask")
# (ejemplo sobre vectores wl, sample_I, blank_I obtenidos del repositorio)
# net_I = subtract_blank(wl, sample_I, wl, blank_I)
# corr_I = correct_baseline(wl, net_I, method="polynomial", degree=2)
# snr = compute_optical_snr(wl, corr_I, signal_window=(385.0, 392.0), noise_window=(350.0, 370.0))
# rsd = compute_replicate_rsd(wl, replicate_matrix_I)

# 4. Auditoría de consistencia entre réplicas y splits agrupados sin fuga de datos (PyTorch)
audit = query.audit_group_consistency("W_lamp")
train_ds, val_ds, test_ds = SpectralDataset.create_grouped_splits(
    query,
    target_wl=np.linspace(300.0, 900.0, 256),
    interpolation="pchip",
)
```

Asimismo, se mantiene 100 % compatible el motor clásico en memoria ([`SPECTRAL_PROCESSOR`](SPECTRAL_PROCESSOR/)):

```python
from SPECTRAL_PROCESSOR.main import process_directory
from SPECTRAL_PROCESSOR.utils.plot import plot_spectra

# Ingesta y normalización al formato común en memoria
dataset = process_directory("dataFiles")
grupo = dataset[".SPE"]["W_lamp"]
print("Dimensiones de I:", grupo.I.shape)
print("Metadatos consolidados:", grupo.metadata)
```

---

## 🎯 Lógica y Objetivo del Proyecto

En el laboratorio y la investigación físico-química, las mediciones suelen registrarse en formatos muy diversos: binarios propietarios de cámaras científicas (`.SPE` v2 y v3 de Princeton Instruments), hojas de cálculo de espectrómetros de fibra óptica (`.XLSX`/`.XLS` de AvaSpec Mini), series temporales de masas en cuadrupolo (`.CSV`) o datos crudos con calibración externa (`.RAW`/`run.info`).

La plataforma unifica estos flujos en cuatro pilares:

1. **Ingesta Automática e Idempotente**: Clasificación automática por extensión y raíz nominal de réplica, e indexación determinista basada en checksums SHA-256 (`spectrum_id`) para evitar duplicados.
2. **Transformación a Esquema Canónico**: Validación estricta mediante [`CanonicalMetadata`](spectral/models/canonical_metadata.py) + `OpticalParams` (Pydantic) con ejes explícitos (`axis_id`) y unidades del SI integradas en cada campo (`integration_time_s`, `central_wavelength_nm`, `grating_l_mm`), manteniendo compatibilidad con [`SpectralData`](SPECTRAL_PROCESSOR/models/spectral_data.py) y [`Spectrum`](spectrum/spectrum.py).
3. **Cálculo Trazable de Figuras de Mérito**: Funciones analíticas puras e inmutables para sustracción de blanco/corriente de oscuridad, corrección de línea base y eficiencia de red, relación señal/ruido (SNR) y estabilidad entre réplicas ($\text{RSD} = \text{std}/\text{mean}$), junto con utilidades para cuadrupolo.
4. **Visualización Adaptativa**: Renderizado automático según dimensionalidad para espectros 1D, réplicas superpuestas, mapas de calor 2D y cubos de imágenes espectrales 3D con navegación interactiva.

---

### ☁️ Aplicación Web, Arquitectura Cloud y Deep Learning

El sistema cuenta con una **[Aplicación Web desplegada en Google Cloud Run](https://spectral-platform-283822119258.europe-west1.run.app/login?next=/)** y una arquitectura local/cloud desacoplada orientada al entrenamiento reproducible de modelos de **Redes Neuronales / Deep Learning**:

- **Estandarización Canónica de Metadatos**: Los parámetros instrumentales se validan mediante modelos tipados extensibles (`CanonicalMetadata`), permitiendo emplear condiciones físicas como *features* de condicionamiento, etiquetas o filtros de homogeneización.
- **Almacenamiento Columnar y Tensorial Desacoplado**: El catálogo relacional en **DuckDB** puede reconstruirse íntegramente a partir de los ficheros fuente de verdad en **Parquet** (espectros 1D) y **Zarr** (cubos 2D/3D), compatibles con almacenamiento de objetos en la nube (GCS, S3, Azure Blob) mediante `fsspec`.
- **Canalización Directa a PyTorch**: [`SpectralDataset`](spectral/ml/dataset.py) conecta de forma perezosa y segura para multiproceso con `SpectralQuery`, aplicando normalización calculada exclusivamente sobre el subconjunto de entrenamiento (*train-only scaling*) y particionado agrupado sin fuga de datos (`has_leakage = False`).

---

## 📚 Documentación Detallada

Consulta la documentación técnica del repositorio para profundizar en cada subsistema:

- 🏛️ **[Arquitectura del Proyecto (`docs/architecture.md`)](docs/architecture.md)**: Diseño por capas, separación de responsabilidades, modelo canónico y flujo de datos.
- ⚙️ **[Operaciones: Visualización y Figuras de Mérito (`docs/operations.md`)](docs/operations.md)**: Renderizado adaptativo y formulación matemática de las operaciones analíticas ópticas y de masas.
- 📄 **[Formatos de Datos Soportados (`docs/formats.md`)](docs/formats.md)**: Especificaciones técnicas de los formatos de entrada (`.SPE` 2.x/3.x, `.XLSX`, `.CSV`, `.RAW`).
- 🔬 **[Inventario Óptico y Contratos (`docs/optical_inventory.md`)](docs/optical_inventory.md)**: Auditoría estructural de los 12 ficheros ópticos de referencia y curvas `PRINCETON/`, ejes de longitud de onda (`wl`), mapeo a `CanonicalMetadata` y reglas Parquet vs. Zarr.
- 🧪 **[Datos Ópticos Simulados (`docs/simulated_data.md`)](docs/simulated_data.md)**: Alcance, propiedades conservadas, semilla reproducible (`20261204`) y uso de [`tools/generate_simulated_optical_data.py`](tools/generate_simulated_optical_data.py).
- 🛡️ **[Gobernanza y Reglas de Seguridad (`docs/agents.md`)](docs/agents.md)**: Invariantes de inmutabilidad, compartimentación estricta (cero acoplamiento UI en dominio), seguridad SQL parametrizada y contratos de pruebas.
- 🗺️ **Planes de Diseño y Hoja de Ruta**:
  - [`Plataforma espectroscópica revisión de diseño y plan de actuación.md`](Plataforma%20espectrosc%C3%B3pica%20revisi%C3%B3n%20de%20dise%C3%B1o%20y%20plan%20de%20actuaci%C3%B3n.md)
  - [`Plan de actuación - Espectrometría de Masas (v2).md`](Plan%20de%20actuaci%C3%B3n%20-%20Espectrometr%C3%ADa%20de%20Masas%20(v2).md)

---

### 🛠️ Herramientas y Tecnologías Utilizadas

#### 1. Almacenamiento, Catálogo y Validación
- **DuckDB (`duckdb`)**: Motor SQL columnar *in-process* embebido que actúa como catálogo derivado reconstruible y motor de consultas parametrizadas.
- **Apache Arrow / Parquet (`pyarrow`)**: Persistencia columnar inmutable para espectros 1D y metadatos canónicos, con soporte de lectura selectiva y `fsspec`.
- **Zarr (`zarr`)**: Almacenamiento particionado (*chunked tensors*) para imágenes espectrales 2D y cubos 3D multi-frame sin saturar la memoria RAM.
- **Pydantic (`pydantic` >= 2.0)**: Validación estricta y serialización determinista de metadatos (`CanonicalMetadata`, `OpticalParams`).

#### 2. Cálculo Científico, Machine Learning y Calidad
- **NumPy & SciPy (`numpy`, `scipy`)**: Operaciones analíticas vectorizadas en `float64` y remuestreo espectral continuo (`pchip`, `cubic_spline`, `linear`) con políticas explícitas fuera de soporte (`nan_mask`, `clip_overlap`, `raise`).
- **PyTorch (`torch`)**: Dataset [`SpectralDataset`](spectral/ml/dataset.py) y particionador determinista [`splits.py`](spectral/ml/splits.py) agrupado por `group_id` / condición experimental.
- **Pytest (`pytest`)**: Suite automatizada de pruebas unitarias e integración para validación de metadatos, *round-trip* de almacenamiento, consultas SQL, análisis óptico, splits ML y CLI.

---

## 📂 Estructura del Repositorio

```plaintext
Unified_data_analysis_software/
├── main.py                              # Punto de entrada CLI (indexación DuckDB + resumen/plots)
├── pyproject.toml                       # Definición del paquete spectral-platform y extras
├── requirements.txt                     # Instalación rápida equivalente a -e .[all]
├── README.md                            # Documentación principal del proyecto
│
├── docs/                                # Documentación técnica y gobernanza
│   ├── architecture.md                  # Arquitectura técnica por capas y contratos
│   ├── operations.md                    # Visualización y formulación de figuras de mérito
│   ├── formats.md                       # Especificación de formatos soportados
│   ├── optical_inventory.md             # Inventario óptico y mapeo a esquema canónico
│   ├── simulated_data.md                # Documentación de los perfiles ópticos sintéticos
│   └── agents.md                        # Reglas de inmutabilidad, seguridad y arquitectura
│
├── spectral/                            # Paquete modular canónico (v1 · Espectroscopía Óptica)
│   ├── models/canonical_metadata.py     # Modelos Pydantic (CanonicalMetadata, OpticalParams)
│   ├── parsers/                         # Parsers canónicos (spe_parser.py, xlsx_parser.py)
│   ├── storage/                         # Persistencia Parquet, Zarr, AxisStore y repositorio
│   ├── catalog/indexer.py               # Indexador incremental SHA-256 hacia DuckDB
│   ├── query/query_engine.py            # Motor de consultas SQL parametrizadas (SpectralQuery)
│   ├── analysis/optical.py              # Sustracción de blanco, línea base, SNR, RSD y red
│   ├── resample/resampler.py            # SpectralGridResampler (linear, cubic_spline, pchip)
│   └── ml/                              # SpectralDataset (PyTorch) y splits sin data leakage
│
├── SPECTRAL_PROCESSOR/                  # Motor clásico compatible de procesamiento en memoria
│   ├── main.py                          # Orquestación process_directory
│   ├── models/spectral_data.py          # Dataclass SpectralData (wl, I, metadata, filenames)
│   ├── parsers/                         # Parsers base, SPE y XLSX en memoria
│   └── utils/                           # Clasificador 2 capas, ordenación, metadatos y plot.py
│
├── speFormatter/                        # Decodificador binario de bajo nivel para SPE v2 y v3
│   ├── spe.py                           # Lectura de cabeceras binarias, payloads y XML footer
│   ├── helperFiles/speHelper.py         # Mapa de offsets y unidades físicas
│   └── speHandler/                      # Tablas de referencia de formato SPE2 y SPE3
│
├── spectrum/                            # Abstracción basada en pandas.DataFrame (Spectrum)
├── tools/
│   └── generate_simulated_optical_data.py # Generador reproducible de intensidades sintéticas
├── tests/                               # Suite pytest (metadatos, fases 1–5 y CLI)
├── PRINCETON/                           # Curvas de eficiencia de redes (2400 y 3600 l/mm)
├── dataFiles/                           # Ficheros ópticos con intensidades simuladas + MASAS/
│   └── SIMULATED_DATA.json              # Manifiesto de semillas y rangos de simulación
├── Suavizador_cuadrupolo.py             # Análisis heredado de cuadrupolo y clase chronogram
└── spectralFormatter.py                 # Utilidades heredadas para lectura de .raw / run.info
```

---

## 📈 Figuras de Mérito: Implementadas (v1) y Hoja de Ruta (v2)

### Implementadas en `spectral.analysis.optical` (v1 · Espectroscopía Óptica)
- **Sustracción de Blanco / Corriente de Oscuridad (`subtract_blank`)**: Resta trazable en 1D/2D/3D con promediado automático de réplicas de blanco.
- **Corrección de Línea de Base (`correct_baseline`)**: Ajuste polinómico o por ventanas espectrales libres de picos.
- **Relación Señal/Ruido Óptica (`compute_optical_snr`)**: Soporte explícito de $\text{SNR}_{\text{mean}} = \overline{I}_{\text{neto}} / \sigma_{\text{bkg}}$ y $\text{SNR}_{\text{peak}} = I_{\text{neto, max}} / \sigma_{\text{bkg}}$, reportando fondo medio, $\sigma_{\text{bkg}}$ y estimación de *shot noise*.
- **Estabilidad y Reproducibilidad entre Réplicas (`compute_replicate_rsd`)**: Cálculo punto a punto y global de $\text{RSD} = \text{std} / \text{mean}$ con control seguro de divisiones por cero.
- **Corrección por Eficiencia de Red (`load_grating_efficiency`, `apply_grating_efficiency_correction`)**: Compensación de respuesta instrumental usando las curvas de `PRINCETON/` sin extrapolación fuera de rango.

### Módulos Heredados y Hoja de Ruta (v2 · Espectrometría de Masas)
- **Ratios Isotópicos (`ratio_iso`)**: Disponible actualmente en [`Suavizador_cuadrupolo.py`](Suavizador_cuadrupolo.py) y planificado para su integración canónica en `spectral/` (v2).
- **Ingesta Canónica ICP-MS / Cuadrupolo y Límites de Detección (LOD)**: Soporte unificado para `.CSV`/`.RAW`, *mass binning* discreto y umbrales analíticos IUPAC ($3\sigma / m$) detallados en el [Plan de actuación v2](Plan%20de%20actuaci%C3%B3n%20-%20Espectrometr%C3%ADa%20de%20Masas%20(v2).md).
