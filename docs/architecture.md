# Arquitectura del Proyecto y Seguridad de Datos

Este documento describe la arquitectura técnica, los principios de seguridad de datos y código, los componentes del sistema y el flujo de datos de la plataforma espectroscópica (enfocada en su **v1 en Espectroscopía Óptica**, con puntos de extensión preparados para **v2 Espectrometría de Masas**).

---

## 1. Principios Arquitectónicos y de Gestión Segura de Datos

El núcleo del diseño arquitectónico responde a cinco reglas inquebrantables de seguridad de datos y compartimentación de código:

1. **Inmutabilidad del Dato Crudo**: Los ficheros originales (`.SPE`, `.XLSX`) jamás se modifican ni sobrescriben. Cualquier preprocesamiento (sustracción de blanco, línea de base, remuestreo) genera artefactos derivados trazables con su configuración y el hash SHA-256 de entrada.
2. **Fuente de Verdad vs. Índice Derivado**:
   - **Fuente de verdad (*Source of Truth*)**: Ficheros **Apache Parquet** (para espectros 1D y series de réplicas) y **Zarr** (para imágenes espectrales 2D e hipercubos 3D) con metadatos canónicos incrustados.
   - **Catálogo DuckDB**: Índice relacional derivado y 100% reconstruible en cualquier momento escaneando los ficheros Parquet/Zarr. Esto garantiza compatibilidad nativa con almacenamiento en la nube (S3/GCS/Azure Blob mediante `httpfs` y `fsspec`).
3. **Eje Espectral Explícito (`axis_id`)**: No se asume rejilla uniforme. El vector real calibrado de longitudes de onda se almacena deduplicado en una tabla de ejes indexada por `axis_id` (hash determinista del array $\lambda$), mientras que `axis_min`, `axis_max`, `central_wavelength_nm` y `axis_points` actúan como campos derivados para filtrado rápido.
4. **Esquema Canónico con Uniones Discriminadas**: `CanonicalMetadata` (Pydantic) define un núcleo común de identificación, eje y trazabilidad junto con un bloque `instrument_params` discriminado por `instrument_type` (`OpticalParams` en v1; `QuadrupoleParams` y `ToFParams` en v2).
5. **Compartimentación Estricta y Puerta Única de Acceso**: Los cálculos y `SpectralDataset` de PyTorch consumen la capa de consulta `SpectralQuery` y el módulo de almacenamiento.

```mermaid
flowchart TD
    subgraph INGESTA["1. Descubrimiento e Ingesta Segura"]
        A[Directorio / Bucket con datos crudos inmutables] --> B[file_classifier & file_sorter]
        B --> C[BaseSpectrumParser: SpeParser / XLSXParser]
        C --> D[Validación Pydantic: CanonicalMetadata + OpticalParams]
    end

    subgraph STORAGE["2. Fuente de Verdad y Catálogo"]
        D -->|1D / Réplicas| E1[(Parquet Store + Tabla de Ejes axis_id)]
        D -->|Imágenes 2D / Cubos 3D| E2[(Zarr Store Chunked)]
        E1 & E2 --> F[(Índice Derivado: DuckDB Catalog)]
    end

    subgraph QUERY["3. Acceso Unificado"]
        F & E1 & E2 --> G[SpectralQuery: SQL Parametrizado & Filtros]
    end

    subgraph CONSUMERS["4. Consumidores Desacoplados"]
        G --> H1[spectral.analysis: Blanco, Línea Base, SNR, RSD]
        G --> H2[spectral.resample: SpectralGridResampler]
        G & H2 --> I2[spectral.ml: SpectralDataset PyTorch sin fuga de datos]
    end
```

---

## 2. Estructura de Paquetes del Repositorio

```plaintext
Prueba-Cristian/
├── spectral/                      # Paquete modular principal (v1 Óptica)
│   ├── models/                    # CanonicalMetadata, OpticalParams, esquemas tipados
│   ├── parsers/                   # BaseSpectrumParser, SpeParser, XLSXParser
│   ├── storage/                   # Lectores/escritores Parquet, Zarr y tabla de ejes (axis_id)
│   ├── catalog/                   # Indexador incremental idempotente en DuckDB
│   ├── query/                     # SpectralQuery (filtrado seguro parametrizado)
│   ├── analysis/                  # Funciones puras: sustracción de blanco, baseline, SNR, RSD
│   ├── resample/                  # SpectralGridResampler (interpolación óptica lineal/spline/PCHIP)
│   └── ml/                        # SpectralDataset (PyTorch), group splits sin fuga, normalización
├── SPECTRAL_PROCESSOR/            # Motor existente compatible (en convergencia gradual con spectral/)
├── speFormatter/                  # Motor binario de bajo nivel para SPE 2.x y 3.x
├── tests/                         # Suite pytest (unitarios, round-trip, numéricos e integración)
└── docs/                          # Documentación de arquitectura, agentes, formatos y operaciones
```

---

## 3. Reglas de Seguridad para Entrenamiento de Redes Neuronales (PyTorch)

- **Prevención de fuga de datos (*Data Leakage*)**: Las particiones `train / val / test` se realizan obligatoriamente agrupando por `group_id` / `sample_name`, asegurando que dos réplicas de la misma muestra jamás caigan en particiones distintas.
- **Seguridad Multiproceso (`DataLoader` con `num_workers > 0`)**: Las conexiones a DuckDB y manejadores de archivo se inicializan de forma perezosa (*lazy*) dentro de cada proceso worker.
- **Bucle Caliente Libre de Overhead**: La validación con Pydantic ocurre durante la ingesta; el `Dataset` consume tensores en memoria mapeada (`pyarrow.memory_map` / Zarr) y una matriz numérica precalculada para el vector de condiciones `C`.
