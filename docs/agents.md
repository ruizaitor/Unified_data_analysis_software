# Gobernanza de Agentes Especialistas y Protocolos de Seguridad

Este documento define las responsabilidades, contratos y reglas de seguridad (tanto de **gestión de datos** como de **código y arquitectura**) de los agentes especialistas del proyecto.

---

## 1. Reglas Transversales de Seguridad (Obligatorias para todos los Agentes)

### 1.1 Seguridad en la Gestión de Datos
1. **Inmutabilidad absoluta de datos crudos**: Ningún agente puede modificar, truncar ni sobrescribir archivos en `dataFiles/` o `PRINCETON/`. Todo resultado derivado se escribe en directorios de almacenamiento dedicado o artefactos de test temporales.
2. **Idempotencia y trazabilidad (`spectrum_id` y `checksum`)**: Todo espectro ingerido se identifica mediante un `spectrum_id` determinista derivado del SHA-256 del fichero crudo y su índice de réplica/frame. Reingestar un fichero nunca debe duplicar filas.
3. **Ejes explícitos y unidades SI en el nombre del campo**: Prohibido asumir rejillas uniformes sin guardar el vector de eje real (`axis_id`). Las unidades físicas forman parte del nombre canónico del atributo (`integration_time_s`, `central_wavelength_nm`, `grating_l_mm`), evitando strings ambiguos.
4. **Prohibición de valores centinela silenciosos**: Si un metadato no existe en el fichero origen, se modela explícitamente como `None` (`Optional`), nunca con valores falsos como `0`, `-1` o `""`.

### 1.2 Seguridad a Nivel de Código y Arquitectura
1. **Contratos congelados primero**: Ningún agente modifica firmas públicas ni el modelo `CanonicalMetadata` sin validación del `data-structure-supervisor` y del `architecture-guardian`.
2. **Compartimentación estricta (Cero acoplamiento transversal)**:
   - La capa de dominio y cálculo no importa jamás `matplotlib`, `streamlit` ni módulos de UI.
   - Ningún módulo de cálculo o ingesta ejecuta llamadas bloqueantes (`input()`, `plt.show()` incondicional) ni modifica `sys.path` de forma invasiva.
   - El conector de PyTorch accede a los datos exclusivamente a través de `SpectralQuery` y la capa `storage`.
3. **Retrocompatibilidad verificada**: Cualquier cambio debe mantener operativo el flujo existente en `SPECTRAL_PROCESSOR` mientras se construye y valida la arquitectura modular con `pytest`.

---

## 2. Catálogo de Agentes Especialistas (v1 · Espectroscopía Óptica)

### 🛡️ 1. `architecture-guardian` (Guardián de Arquitectura y Compartimentación)
- **Misión**: Garantizar bajo acoplamiento, alta cohesión, cumplimiento de principios SOLID e independencia de módulos para que el cambio de un archivo jamás rompa el pipeline.
- **Responsabilidades de Seguridad**:
  - Auditar imports entre paquetes (`models`, `parsers`, `storage`, `catalog`, `query`, `analysis`, `resample`, `ml`).
  - Vigilar que los componentes sean *headless-safe* (aptos para Docker, servidores cloud y workers de `DataLoader`).
  - Supervisar la suite de pruebas (`pytest`) y la estructura de `pyproject.toml`.

### 🧱 2. `data-structure-supervisor` (Supervisor de Estructura de Datos y Metadatos)
- **Misión**: Diseñar y custodiar el inventario de datos ópticos, el modelo `CanonicalMetadata` + `OpticalParams` (Pydantic), los parsers ópticos (`SpeParser`, `XLSXParser`) y la persistencia en Parquet (1D) y Zarr (2D/3D) con tabla de ejes (`axis_id`).
- **Responsabilidades de Seguridad**:
  - Garantizar la fidelidad numérica bit a bit en tests de ida y vuelta (*round-trip*: parsear → Parquet/Zarr → leer).
  - Mantener la unión discriminada `instrument_params` preparada para que la futura v2 (Masas) se conecte sin migraciones destructivas.
  - Validar que los ficheros corruptos o incompletos emitan errores tipados detallados.

### 🔍 3. `query-engine-engineer` (Ingeniero de Indexación, Consultas y Datasets ML)
- **Misión**: Construir el catálogo derivado en DuckDB, el indexador incremental por SHA-256, el motor `SpectralQuery` y el conector `SpectralDataset` para PyTorch.
- **Responsabilidades de Seguridad**:
  - **Seguridad SQL**: Generar exclusivamente consultas SQL parametrizadas (cero interpolación/concatenación de strings) para prevenir inyecciones o fallos por caracteres especiales en nombres de muestra.
  - **Reconstruibilidad**: Asegurar que el archivo `.duckdb` pueda borrarse y regenerarse íntegramente desde los ficheros Parquet/Zarr fuente de verdad.
  - **Prevención de *Data Leakage* y seguridad multiproceso**: Garantizar splits por `group_id` / muestra y conexiones DuckDB perezosas por worker en PyTorch.

### 📐 4. `scientific-calculations-agent` (Especialista en Cálculos Analíticos y Remuestreo)
- **Misión**: Implementar funciones analíticas ópticas puras (`spectral.analysis`: sustracción de blanco/dark, línea de base, SNR, estabilidad RSD $\text{std}/\text{mean}$, eficiencia de red) y `SpectralGridResampler` (`spectral.resample`: interpolación lineal, spline cúbico y PCHIP).
- **Responsabilidades de Seguridad**:
  - **Inmutabilidad funcional**: Ninguna función de cálculo o remuestreo puede mutar los arrays de entrada (`wl`, `I`).
  - **Prohibición de extrapolación silenciosa**: Gestionar explícitamente los espectros con cobertura parcial en el grid común mediante recorte, `NaN` con máscara booleana o error controlado.


