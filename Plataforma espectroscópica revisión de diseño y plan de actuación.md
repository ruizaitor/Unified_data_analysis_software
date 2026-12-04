# Plataforma espectroscópica: revisión de diseño y plan de actuación (v1 · Espectroscopía Óptica)

*Documento de diseño y planificación · octubre de 2026*  
*Alcance de esta fase: **Datos Ópticos** (`.SPE`, `.XLSX`). Para la expansión posterior a Espectrometría de Masas, véase [`Plan de actuación - Espectrometría de Masas (v2).md`](Plan%20de%20actuaci%C3%B3n%20-%20Espectrometr%C3%ADa%20de%20Masas%20(v2).md).*

> Documento histórico: la interfaz web descrita en este plan ya no forma parte del proyecto.

## 1. Resumen y Alcance de la v1

El proyecto es una plataforma modular en Python para la ingesta, estandarización y preprocesamiento de datos espectroscópicos, con un formato común que sirva de base para cálculo analítico, visualización interactiva y entrenamiento de redes neuronales. La arquitectura propuesta (metadatos tipados con Pydantic, catálogo en DuckDB, tensores en Parquet/Zarr, conector a PyTorch) es coherente y está orientada a cloud.

**Decisión estratégica de alcance:** En esta primera versión (**v1**) nos centramos exclusivamente en **espectroscopía óptica** (cámaras científicas Princeton Instruments `.SPE` v2/v3 y espectrómetros de fibra óptica AvaSpec `.XLSX`/`.XLS`). La espectrometría de masas (cuadrupolo y ToF) introduce complejidades específicas (ejes $m/z$ discretos, calibración parabólica en tiempo de vuelo, segmentación temporal de transitorios y ratios isotópicos) que se abordarán en la **v2**, dejando desde ahora los puntos de extensión arquitectónicos listos para no tener que rediseñar el núcleo.

Este documento recoge:

1. Una revisión crítica del diseño enfocada en datos ópticos y las decisiones que conviene fijar ahora.
2. Un plan de actuación detallado por fases para completar el ciclo óptico de extremo a extremo (ingesta → catálogo → consulta → cálculo → UI → PyTorch).

## 2. Lo que está bien

- Separar metadatos (DuckDB) de tensores (Parquet/Zarr) es el enfoque correcto.
- Tipar los metadatos con Pydantic y usarlos como features de condicionamiento, etiquetas o filtros de homogeneización para IA.
- Hacer que el catálogo sea la única puerta de entrada para la UI, los cálculos y el entrenamiento evita inconsistencias entre consumidores.
- Mantener parsers por instrumento que heredan de [`BaseSpectrumParser`](SPECTRAL_PROCESSOR/parsers/base.py) y devuelven un esquema común aísla la complejidad de cada formato.

## 3. Decisiones de diseño a fijar antes de programar

### 3.1 Almacenamiento en Datos Ópticos: cuándo Parquet y cuándo Zarr

Fijamos la siguiente regla para los formatos ópticos de la v1:

| Tipo de dato óptico                                           | Formato | Organización                                                                                                   |
| ------------------------------------------------------------- | ------- | -------------------------------------------------------------------------------------------------------------- |
| Espectros 1D (emisión, absorción, lámparas, réplicas `.SPE`/`.XLSX`) | Parquet | Una fila por espectro; columna de intensidades como lista de tamaño fijo, o referencia a eje compartido        |
| Series de repeticiones 1D / cinéticas ópticas                 | Parquet | Filas indexadas por `group_id` y `replicate_index`                                                             |
| Imágenes espectrales 2D e hipercubos 3D (`.SPE` multi-frame / CCD 2D) | Zarr    | Chunks alineados con el patrón de acceso (por frame `(1, H, W)` o por banda espectral)                         |

### 3.2 DuckDB es un índice derivado, no la fuente de verdad

Un fichero `.duckdb` no es cloud-native: admite un único escritor y no se lee bien por *range requests* como catálogo vivo. El diseño robusto es:

- **Fuente de verdad:** ficheros Parquet/Zarr con sus metadatos incrustados (más un manifiesto por lote).
- **Catálogo DuckDB:** reconstruible en cualquier momento reescaneando la fuente de verdad.
- **Cloud:** DuckDB lee Parquet remoto con `httpfs`. Si más adelante se necesita un catálogo transaccional, valorar DuckLake o Iceberg.

Con esto, la migración a cloud se reduce a cambiar la ruta base del almacenamiento.

### 3.3 Eje espectral explícito

`axis_min`, `axis_max`, `axis_points` y `axis_resolution` asumen una rejilla uniforme. Los espectrómetros ópticos con calibración polinómica (dispersión no lineal en redes de difracción) no tienen un paso $\Delta\lambda$ constante píxel a píxel. Decisión adoptada:

- Guardar el **array real de longitudes de onda** en una tabla de ejes con un `axis_id` determinista (hash del vector $\lambda$) compartido entre espectros con la misma calibración, evitando duplicar el eje en cada fila.
- Mantener `axis_min`, `axis_max`, `central_wavelength_nm` y `axis_points` como campos **derivados** en el catálogo para filtrar rápido.
- `axis_resolution` se registra como resolución media nominal ($\text{nm/píxel}$), nunca como sustituto del vector de calibración real.

### 3.4 Crudo inmutable, procesado derivado

El dato crudo no se modifica jamás. Corrección de línea de base, sustracción de blancos/corriente de oscuridad (*dark*), normalización de eficiencia de red y remuestreo producen artefactos derivados que registran su configuración (parámetros, versión de código, hash de entrada). Esto garantiza reproducibilidad y permite regenerar datasets de entrenamiento.

## 4. Modelo `CanonicalMetadata` (Enfoque Óptico v1)

### 4.1 Campos troncales

- **Identificación:** `spectrum_id`, `group_id`, `sample_name`, `replicate_index`, `sample_type` (`sample`, `blank`, `dark`, `calibration_lamp`), `instrument_type` (`spe_princeton`, `avaspec_xlsx`).
- **Condiciones físicas ópticas (`OpticalParams`):** `integration_time_s`, `accumulations`, `grating_l_mm`, `central_wavelength_nm`, `analog_gain`, `em_gain`, `detector_temp_c`, `slit_width_um`.
- **Eje espectral:** `axis_id`, `axis_type` (`wavelength`), `axis_unit` (`nm`, `cm-1`, `eV`), `intensity_unit` (`counts`, `cps`, `absorbance`), `axis_min`, `axis_max`, `axis_points`, `axis_resolution`.
- **Dimensiones del detector:** `frame_width`, `frame_height`, `num_frames`, `data_classification` (`single`, `overlay`, `repetitions`, `chronogram`, `spectral_image`, `spectral_image_repetitions`).
- **Trazabilidad:** `source_file`, `acquisition_time` (ISO 8601 con zona horaria), `checksum` (SHA-256), `blank_ref`, `schema_version`, `parser_version`, `extra: dict`.

### 4.2 Uniones discriminadas preparadas para el futuro

Para que la futura incorporación de espectrometría de masas (v2) no obligue a llenar la tabla óptica de nulos ni a migrar esquemas:

- Se define un **núcleo común** (`BaseCanonicalMetadata`: identificación, eje, dimensiones, trazabilidad).
- Un bloque **`instrument_params`** tipado como unión discriminada por `instrument_type`. En la **v1** implementamos `OpticalParams` (cubriendo cámaras CCD/ICCD Princeton y espectrómetros compactos AvaSpec). En la **v2** se registrarán `QuadrupoleParams` y `ToFParams` sin tocar el núcleo.
- Una vista plana en DuckDB para filtrado rápido en la UI y una tabla numérica precalculada de condiciones experimentales para entrenamiento de redes neuronales.

## 5. Cálculo óptico y remuestreo

- **Remuestreo en espectros ópticos (`SpectralGridResampler`):** Al tratarse de señales espectrales continuas en longitud de onda, se emplean estrategias de interpolación (lineal, spline cúbico o PCHIP para evitar oscilaciones de Runge en picos estrechos de emisión atómica/lámparas).
- La arquitectura del remuestreador se diseña mediante el patrón *Strategy* (`ResampleStrategy`), dejando la interfaz lista para incorporar el modo *binning* conservativo cuando se aborde espectrometría de masas en la v2.
- Gestión explícita de bordes cuando un espectro no cubre todo el grid destino $\lambda_{\text{común}}$: recortar al solapamiento común, rellenar con `NaN` + máscara de validez booleana para la red neuronal, o rechazar; prohibido extrapolar fuera del rango medido.
- **Figuras de mérito ópticas en `spectral.analysis`:**
  - Sustracción de fondo / corriente de oscuridad (*dark* / *blank*) vinculada mediante `blank_ref`.
  - Corrección de línea de base (polinómica / ventana libre de picos).
  - Relación Señal/Ruido ($\text{SNR}$) óptica documentando explícitamente la definición empleada (altura neta de pico sobre desviación típica del fondo en región limpia).
  - Estabilidad entre réplicas ($\text{RSD} = \text{std}/\text{mean}$) por longitud de onda o integrada en banda.
  - Corrección de eficiencia espectral de red de difracción (integrando las curvas de eficiencia de `PRINCETON/` para redes de 2400 y 3600 l/mm).

## 6. Conector con PyTorch: puntos críticos

- **Fuga de datos:** dividir train/val/test por `group_id` / muestra (o sesión experimental), nunca separando réplicas de una misma adquisición (`W_lamp_0..7` deben ir juntas al mismo split).
- **DuckDB y `DataLoader` con `num_workers>0`:** abrir la conexión de forma perezosa dentro de cada worker (`worker_init_fn`).
- **Pydantic fuera del bucle caliente:** se valida al ingestar; para el vector de condiciones `C` (ej. tiempo de integración, ganancia, red) se usa una tabla numérica precalculada y normalizada.
- **Sin duplicar memoria:** PyArrow con `memory_map` para espectros 1D en Parquet y lectura por chunks en Zarr para imágenes espectrales 2D/3D.
- **Normalización de features:** media y desviación estándar calculadas exclusivamente sobre el conjunto de entrenamiento y persistidas junto al checkpoint del modelo.

## 7. Plan de actuación detallado (v1 · Óptico)

### 7.1 Principios de ejecución

1. **El esquema sale de los datos ópticos reales.** Se inventarían los `.SPE` (v2 y v3, 1D y 3D) y `.XLSX` antes de congelar el modelo.
2. **Corte vertical antes que ensanchar.** `SpeParser` completo de extremo a extremo antes de adaptar `XLSXParser`.
3. **Contratos congelados antes de paralelizar.** El esquema canónico óptico y las firmas de API se fijan antes de lanzar varios agentes a la vez.
4. **Todo con tests.** Cada parser y cada cálculo óptico se entrega con sus tests unitarios y de regresión.

### 7.2 Visión general de fases (v1 · Óptico)

| Fase | Contenido (Alcance Óptico)                           | Agente principal                                      | Duración orientativa |
| ---- | ---------------------------------------------------- | ----------------------------------------------------- | -------------------- |
| 0    | Saneamiento arquitectónico, inventario óptico y contratos | `architecture-guardian` + `data-structure-supervisor` | 1 semana             |
| 1    | Esquema canónico óptico, `SpeParser`, `XLSXParser` y Parquet/Zarr | `data-structure-supervisor`                           | 2–3 semanas          |
| 2    | Indexación DuckDB y motor de consultas `SpectralQuery` | `query-engine-engineer`                               | 2 semanas            |
| 3    | Cálculo analítico óptico y `SpectralGridResampler` (interpolación) | `scientific-calculations-agent`                       | 2 semanas            |
| 4    | UI interactiva para exploración, filtrado y visualización óptica | `ui-visualization-agent`                              | 2–3 semanas          |
| 5    | Conector PyTorch (`SpectralDataset`)                 | `query-engine-engineer` + `data-structure-supervisor` | 1–2 semanas          |
| 6    | Endurecimiento y preparación cloud                   | todos                                                 | 1–2 semanas          |

### 7.3 Fase 0: saneamiento arquitectónico, inventario óptico y contratos

**Objetivo:** blindar la arquitectura base, inventariar los ficheros ópticos reales y fijar contratos antes de reescribir la capa de persistencia.

**Tareas**

- **[Completado]** Eliminar acoplamientos bloqueantes (`TkAgg` global, `input()` en `file_sorter`, `print` en `__repr__`), crear `pyproject.toml` y definir contrato abstracto [`BaseSpectrumParser`](SPECTRAL_PROCESSOR/parsers/base.py).
- Inventariar todos los ficheros ópticos disponibles en [`dataFiles/`](dataFiles) y [`PRINCETON/`](PRINCETON):
  - `.SPE` v2.x y v3.x: espectros simples (`Gain5.SPE`, `Testfile_Single_SPE3.spe`), réplicas (`W_lamp_0..7.SPE`) e hipercubos 3D (`imagen_espectral_310.SPE`).
  - `.XLSX`: series de espectrómetro compacto AvaSpec (`blanco.xlsx`).
- Construir la tabla de correspondencia *campo del instrumento (SPE2, SPE3, AvaSpec) → campo canónico (`CanonicalMetadata` + `OpticalParams`)*.
- Definir y congelar: `CanonicalMetadata` v0.1, el esquema Parquet (1D), la estructura Zarr (2D/3D), la tabla de ejes (`axis_id`) y las firmas de `SpectralQuery`.

**Entregables:** tabla de correspondencia de metadatos ópticos, contratos congelados en código (`models/`), suite inicial de `pytest`.

### 7.4 Fase 1: esquema canónico óptico, parsers y persistencia

**Objetivo:** que cualquier fichero `.SPE` o `.XLSX` termine como Parquet (1D) o Zarr (2D/3D) con metadatos canónicos validados.

**Subfase 1A: corte vertical con `.SPE` 1D (semana 1)**

- Implementar `CanonicalMetadata` y `OpticalParams` en Pydantic.
- Adaptar [`SpeParser`](SPECTRAL_PROCESSOR/parsers/spe_parser.py) para emitir el esquema canónico unificado (convirtiendo tiempos a segundos, normalizando claves de longitud de onda y ganancia).
- Escritor Parquet con metadatos incrustados, tabla de ejes deduplicada (`axis_id`) y `spectrum_id` determinista.
- Test de ida y vuelta (*round-trip*): parsear `.SPE` → guardar en Parquet → leer → verificar igualdad numérica exacta en intensidades y longitudes de onda.

**Subfase 1B: `.XLSX` e hipercubos `.SPE` en Zarr (semana 2–3)**

- Adaptar [`XLSXParser`](SPECTRAL_PROCESSOR/parsers/xlsx_parser.py) al esquema canónico (convirtiendo `Integration Time [msec]` a `integration_time_s`, estandarizando promedios y timestamps).
- Implementar escritor/lector Zarr para imágenes espectrales 2D y cubos multi-frame 3D (`imagen_espectral_310.SPE`), referenciado desde el catálogo.
- Validación estricta con informes de error claros por archivo.

**Criterios de aceptación**

- Reingestar el mismo directorio dos veces no duplica registros (`spectrum_id` idempotente).
- Todos los archivos `.SPE` y `.XLSX` de `dataFiles/` pasan el test de ida y vuelta.

### 7.5 Fase 2: indexación y motor de consultas (`SpectralQuery`)

**Objetivo:** localizar, filtrar y agrupar mediciones ópticas por configuración experimental de forma instantánea.

**Tareas**

- **Indexador incremental:** escanea directorios o prefijos de almacenamiento, verifica checksums SHA-256 y actualiza el catálogo DuckDB. Capaz de reconstruir el catálogo desde cero a partir de los Parquet/Zarr.
- **`SpectralQuery`:** API fluida y segura (SQL parametrizado) con filtros por parámetros ópticos:
  - Ejemplos: `instrument_type`, `grating_l_mm`, `central_wavelength_nm` (con tolerancia), `integration_time_s__gte`, `sample_type`, rangos de fechas y clasificación dimensional.
- **Consolidación y auditoría de réplicas:** agrupación por `group_id` o metadatos comunes, reportando explícitamente los campos con *mismatch* (p. ej. barridos de longitud de onda central en `W_lamp_0..7.SPE` vs réplicas idénticas).
- **Vinculación muestra ↔ blanco/dark:** resolución automática o explícita mediante `blank_ref` (coincidencia de tiempo de integración, ganancia y red).

**Criterios de aceptación**

- Reconstruir el catálogo desde los ficheros Parquet/Zarr produce exactamente el mismo estado.
- Consultas combinadas sobre parámetros ópticos responden en `< 100 ms` para miles de espectros.

### 7.6 Fase 3: cálculo analítico óptico y remuestreo

**Objetivo:** disponer de un módulo `spectral.analysis` y `spectral.resample` puro, testeado y listo para alimentar tanto la UI como redes neuronales.

**Tareas**

- Implementar operaciones ópticas puras (sin efectos colaterales ni mutación de entradas):
  - Sustracción de blanco / corriente de oscuridad (*dark subtraction*).
  - Corrección de línea de base.
  - Cálculo de SNR óptica, ruido RMS de fondo y estabilidad entre réplicas ($\text{RSD} = \text{std}/\text{mean}$).
  - Corrección por curva de respuesta/eficiencia de red (`PRINCETON/`).
- Implementar **`SpectralGridResampler`** (modo óptico continuo):
  - Interpolación lineal, spline cúbico y PCHIP hacia un grid común $\lambda_{\text{común}} \in [\lambda_{\min}, \lambda_{\max}]$ con $N$ puntos.
  - Generación de máscaras de validez para espectros con cobertura parcial.
  - Caché de tensores remuestreados para no recalcular en cada época de entrenamiento.

**Criterios de aceptación**

- Tests numéricos sobre espectros sintéticos con SNR y línea de base conocidos.
- Ninguna operación altera el `SpectralData` crudo original.

### 7.7 Fase 4: interfaz de usuario (UI Óptica)

**Objetivo:** explorar el catálogo óptico, filtrar por metadatos de medida, visualizar espectros/imágenes y exportar datasets sin escribir código.

**Entregas incrementales**

1. **Explorador de catálogo y panel de filtros ópticos** conectado a `SpectralQuery` (filtro por instrumento, red de difracción l/mm, rango de $\lambda$ central, tiempo de integración, tipo de muestra).
2. **Inspector de grupos y alertas de *mismatch*:** vista tabular que resalta cuándo un grupo de archivos varía en longitud de onda central, resolución o ganancia.
3. **Visualizador 1D interactivo:** superposición de espectros y réplicas, banda de incertidumbre ($\mu \pm \sigma$), comparativa muestra vs blanco, zoom y cursor HUD de coordenadas $(\lambda, I)$.
4. **Visualizador 2D/3D bajo demanda:** mapas de calor e hipercubos espectrales cargados por frame desde Zarr.
5. **Panel de preprocesamiento y exportación:** previsualización de sustracción de blanco/remuestreo a grid común y exportación del subconjunto filtrado a Parquet/NumPy o receta JSON reproducible.

**Decisión de arquitectura UI:** la UI consume exclusivamente `SpectralQuery` y los servicios de `analysis`/`resample`, sin abrir archivos ni conexiones SQL directas, facilitando su futura exposición vía FastAPI.

### 7.8 Fase 5: conector con redes neuronales (`SpectralDataset`)

**Objetivo:** alimentar entrenamientos en PyTorch directamente desde consultas al catálogo óptico.

**Tareas**

- **`SpectralDataset(torch.utils.data.Dataset)`** que recibe un `SpectralQuery` y una configuración de `SpectralGridResampler`, devolviendo tuplas `(X, C, Y)`:
  - `X`: tensor de intensidades alineadas en el grid común $\lambda_{\text{común}}$.
  - `C`: vector numérico normalizado de condiciones de medida (`integration_time_s`, `grating_l_mm`, `analog_gain`, `em_gain`, etc.).
  - `Y`: etiqueta o variable objetivo.
- **Particionado sin fuga de datos (*group split*):** split train/val/test agrupado por `group_id` / muestra.
- **Soporte multi-worker seguro:** apertura perezosa de recursos por worker y lectura con `memory_map`.
- Script de ejemplo de entrenamiento extremo a extremo (p. ej. autoencoder espectral o clasificador/regresor condicionado por metadatos).

### 7.9 Fase 6: endurecimiento y preparación cloud

- Verificar lectura y consulta sobre almacenamiento de objetos (S3/GCS/MinIO) usando `fsspec` y `httpfs`.
- Ajustar tamaños de *row groups* en Parquet y *chunks* en Zarr.
- Documentar la guía de extensión para conectar la **v2 (Espectrometría de Masas)**.

## 8. Estrategia de pruebas (v1)

| Nivel        | Qué se prueba                                                                 | Herramienta                  |
| ------------ | ----------------------------------------------------------------------------- | ---------------------------- |
| Unitario     | `SpeParser` (v2/v3, 1D/3D) y `XLSXParser` con ficheros de `dataFiles/`        | `pytest`                     |
| Ida y vuelta | Parsear → Parquet/Zarr → leer → comparar fidelidad numérica                   | `pytest` + `numpy.testing`   |
| Numérico     | Sustracción de blanco, SNR, RSD e interpolación frente a soluciones analíticas | `pytest`                     |
| Integración  | Ingesta óptica → catálogo DuckDB → `SpectralQuery` → `SpectralDataset`        | `pytest`                     |

## 9. Hitos (v1 · Espectroscopía Óptica)

| Hito | Contenido                        | Se considera alcanzado cuando                                                            |
| ---- | -------------------------------- | ---------------------------------------------------------------------------------------- |
| H0   | Base arquitectónica y contratos  | Fase 0 saneada, `CanonicalMetadata` (`OpticalParams`) y esquemas Parquet/DuckDB fijados |
| H1   | Corte vertical `.SPE`            | Un `.SPE` recorre ingesta → Parquet → DuckDB → consulta → lectura verificada             |
| H2   | Ingesta óptica completa          | `.SPE` (1D/2D/3D) y `.XLSX` persistidos en Parquet/Zarr con tests de ida y vuelta        |
| H3   | Consulta y cálculo óptico        | `SpectralQuery`, figuras de mérito ópticas e interpolador validados                      |
| H4   | UI óptica operativa              | Filtrado por metadatos ópticos, visualización 1D/2D/3D y exportación funcionando         |
| H5   | Pipeline PyTorch extremo a extremo | Modelo neuronal entrenado desde una consulta filtrada sin fuga entre réplicas          |

## 10. Próximos pasos inmediatos

1. Completar el inventario de metadatos de los ficheros `.SPE` y `.XLSX` actuales en `dataFiles/`.
2. Implementar `CanonicalMetadata` v0.1 con `OpticalParams` en Pydantic.
3. Ejecutar la Subfase 1A (corte vertical con `SpeParser` → Parquet → DuckDB).
