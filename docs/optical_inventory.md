# Inventario Estructural de Datos Ópticos y Contratos de Metadatos (Fase 0 · v1)

Este documento recoge el inventario estructural de los archivos ópticos simulados disponibles en [`dataFiles/`](../dataFiles) y las curvas instrumentales en [`PRINCETON/`](../PRINCETON), junto con la auditoría de sus ejes espectrales (`wl`), dimensiones tensoriales (`I`), unidades físicas, campos ausentes/centinela, la tabla de correspondencia hacia el esquema canónico [`CanonicalMetadata`](../spectral/models/canonical_metadata.py) v0.1 y las reglas de persistencia Parquet vs. Zarr.

> [!IMPORTANT]
> **Datos simulados:** las intensidades de los 12 archivos ópticos se sustituyeron mediante [`tools/generate_simulated_optical_data.py`](../tools/generate_simulated_optical_data.py). Los ejes, dimensiones, tipos y metadatos instrumentales se conservaron. Los hashes siguientes identifican esta copia simulada; la ingesta no modifica esos archivos.

---

## 1. Resumen del Inventario de Archivos en `dataFiles/` y `PRINCETON/`

### 1.1 Archivos Espectrales en `dataFiles/` (Alcance Óptico v1)

| Archivo | Formato / Versión | Tamaño (bytes) | SHA-256 (`checksum` primeros 16 hex) | Dimensiones `I` (`shape`, `dtype`) | Puntos `wl` | Clasificación (`data_classification`) | Destino Almacenamiento |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- | :--- |
| [`Gain5.SPE`](../dataFiles/Gain5.SPE) | Princeton `.SPE` v2.2 | 6 148 | `6470e0c9227e9db2...` | `(1024,)` · `uint16` | 1 024 | `single` (1D) | **Parquet** + Tabla `axis_id` |
| [`Testfile_Single_SPE3.spe`](../dataFiles/Testfile_Single_SPE3.spe) | Princeton `.SPE` v3.0 | 32 616 | `24ce163eb88b09ac...` | `(512,)` · `float32` | 512 | `single` (1D) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_0.SPE`](../dataFiles/W_lamp_0.SPE) | Princeton `.SPE` v2.2 | 6 148 | `beaa5949d8b644e2...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 0) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_1.SPE`](../dataFiles/W_lamp_1.SPE) | Princeton `.SPE` v2.2 | 6 148 | `5515990d7fd66b83...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 1) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_2.SPE`](../dataFiles/W_lamp_2.SPE) | Princeton `.SPE` v2.2 | 6 148 | `da5ca02512fdf7fc...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 2) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_3.SPE`](../dataFiles/W_lamp_3.SPE) | Princeton `.SPE` v2.2 | 6 148 | `4956065bcba7e1bc...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 3) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_4.SPE`](../dataFiles/W_lamp_4.SPE) | Princeton `.SPE` v2.2 | 6 148 | `f91b0e24914b46a0...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 4) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_5.SPE`](../dataFiles/W_lamp_5.SPE) | Princeton `.SPE` v2.2 | 6 148 | `9399d0784711555c...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 5) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_6.SPE`](../dataFiles/W_lamp_6.SPE) | Princeton `.SPE` v2.2 | 6 148 | `c5a3529e5cb218b0...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 6) | **Parquet** + Tabla `axis_id` |
| [`W_lamp_7.SPE`](../dataFiles/W_lamp_7.SPE) | Princeton `.SPE` v2.2 | 6 148 | `d2d33773b27262bd...` | `(1024,)` · `uint16` | 1 024 | `overlay` / serie `W_lamp` (idx 7) | **Parquet** + Tabla `axis_id` |
| [`imagen_espectral_310.SPE`](../dataFiles/imagen_espectral_310.SPE) | Princeton `.SPE` v2.2 | 5 246 980 | `acb62b5fe5e5a262...` | `(5, 256, 1024)` · `int32` | 1 024 | `spectral_image_repetitions` (3D) | **Zarr** `(1, 256, 1024)` + Tabla `axis_id` |
| [`blanco.xlsx`](../dataFiles/blanco.xlsx) | AvaSpec Mini `.XLSX` | 699 627 | `39efd9cc511e7c75...` | `(1629, 30)` · `float64` | 1 629 | `repetitions` (30 espectros 1D) | **Parquet** (30 filas) + Tabla `axis_id` |

### 1.2 Curvas de Eficiencia y Documentación en `PRINCETON/`

| Archivo | Tipo | Tamaño (bytes) | SHA-256 (primeros 16 hex) | Contenido y Características Técnicas |
| :--- | :--- | ---: | :--- | :--- |
| [`2400l_mm.txt`](../PRINCETON/2400l_mm.txt) | Curva de eficiencia ASCII | 609 530 | `fd95c5f3ee2640da...` | 33 861 pares `Wavelength (nm), Efficiency (%)` separados por coma (cabecera tabulada). Rango $\lambda \in [200.003, 699.999]\text{ nm}$, eficiencia expresada en fracción $[0.030300, 0.7289...]$ para red de **2400 l/mm**. |
| [`3600l_mm.txt`](../PRINCETON/3600l_mm.txt) | Curva de eficiencia ASCII | 643 136 | `924645939ead3240...` | 35 728 pares `Wavelength (nm), Efficiency (%)` separados por coma (cabecera tabulada). Rango $\lambda \in [200.007, 499.998]\text{ nm}$, eficiencia en fracción $[0.259956, 0.5421...]$ para red de **3600 l/mm**. |
| [`eff_princeton.ipynb`](../PRINCETON/eff_princeton.ipynb) | Notebook de caracterización | 482 315 | — | Flujo de trabajo experimental para corrección de respuesta espectral y empalme de tramos de lámpara de tungsteno (`W_lamp_0..7.SPE`). |
| `PRINCETON_2400.png` / `PRINCETON_3600.png` | Gráficos de referencia | — | — | Representación visual de las curvas de eficiencia de las redes de 2400 y 3600 l/mm. |
| `Caracterización espectral Princeton (magnificación x3).docx` | Informe técnico | 1 893 497 | `a8e15caf730c9783...` | Documentación física del sistema óptico Princeton Instruments con magnificación $\times 3$. |

---

## 2. Análisis Técnico por Formato: Metadatos, Unidades y Eje `wl`

### 2.1 Formato Princeton Instruments `.SPE` v2.x (`SPE Version = 2.2`)

Archivos representantes: `Gain5.SPE`, serie `W_lamp_0.SPE` … `W_lamp_7.SPE` e `imagen_espectral_310.SPE`.

1. **Estructura física**:
   - Cabecera binaria fija de **4100 bytes** seguida del bloque continuo de intensidades `Spectra` en el offset `4100`.
   - Tamaño verificado al byte: $\text{Tamaño} = 4100 + (\text{num\_frames} \times \text{frame\_height} \times \text{frame\_width} \times \text{itemsize})$.
     - `Gain5.SPE` y `W_lamp_0..7.SPE`: $4100 + (1 \times 1 \times 1024 \times 2) = 6148\text{ bytes}$ (`uint16`).
     - `imagen_espectral_310.SPE`: $4100 + (5 \times 256 \times 1024 \times 4) = 5246980\text{ bytes}$ (`int32`).
2. **Metadatos presentes y unidades**:
   - `Exposure Time` (offset `10`, `float32`): expresado directamente en **segundos (`s`)**: `1.0 s` en `Gain5.SPE`, `10.0 s` en `W_lamp_0..7.SPE`, `0.5 s` en `imagen_espectral_310.SPE`.
   - `Central Wavelength` (offset `72`, `float32`): en **nanómetros (`nm`)**.
     - En `Gain5.SPE`: `500.0 nm`.
     - En `W_lamp_0..7.SPE`: barrido escalonado de **4 nm por archivo**: `380.0`, `384.0`, `388.0`, `392.0`, `396.0`, `400.0`, `404.0`, `408.0 nm` (no son réplicas idénticas sino un barrido espectral *Step & Glue* de una lámpara de calibración de tungsteno).
     - En `imagen_espectral_310.SPE`: `309.5 nm`.
   - `Grating` (offset `650`, `float32`): densidad de líneas por milímetro (`3600.0 l/mm` en todos los SPE v2.2 del repositorio).
   - `Accumulations` (offset `668`, `int32`): `2` (`Gain5.SPE`), `3` (`W_lamp_0..7.SPE`), `4` (`imagen_espectral_310.SPE`).
   - `Gain` (offset `148`, `int16`): ganancia analógica (`5` en `Gain5.SPE`, `1` en `W_lamp_0..7.SPE`, `150` en `imagen_espectral_310.SPE`).
   - `Detector Temperature` (offset `36`, `float32`): presente en la cabecera binaria WinSpec (`-20.0 °C` en `Gain5.SPE` y `W_lamp_0..7.SPE`, `-30.0 °C` en `imagen_espectral_310.SPE`), aunque no era extraído por `speFormatter/spe.py`.
   - `Laser Wavelength` (offset `3311`, `float64`): `214.0 nm` en `Gain5.SPE` y `W_lamp_0..7.SPE`; en `imagen_espectral_310.SPE` vale **`0.0`** (valor centinela de WinSpec cuando no hay línea láser configurada, que debe mapearse a `None`).
   - `Extended ISO Date and Time` (offsets `20`, `172`, `179`): fecha y hora con zona horaria ISO 8601 (ej. `2026-04-14T10:41:00+02:00`).
3. **Características del eje de longitudes de onda (`wl`)**:
   - En la cabecera binaria WinSpec v2.x existen tanto los extremos (`Initial Spectral Wavelength` en offset `3183` y `Final Spectral Wavelength` en offset `3199`) como los **coeficientes polinómicos de calibración** (`polynom_order = 2` en offset `3101` y 6 coeficientes `float64` $c_0, \dots, c_5$ en offset `3263`).
   - Actualmente `speFormatter/spe.py` construye `wl` con `np.linspace(initial_wl, final_wl, frame_width)` (paso uniforme entre extremos). No obstante, la evaluación del polinomio de grado 2 ($\lambda(x) = c_0 + c_1 x + c_2 x^2$, $x \in [1, 1024]$) coincide exactamente en los extremos pero presenta una desviación cuadrática central de $0.067\text{--}0.094\text{ nm}$ respecto a la recta. Por tanto, almacenar siempre el vector `wl` explícito indexado por `axis_id` es imprescindible.
4. **Campos ausentes en SPE v2.x**:
   - `em_gain` (`None`, no aplica o no registrado en cabecera estándar v2.2 sin EMCCD).
   - `slit_width_um` (`None`, vale `0.0` centinela en offset `750` cuando la rendija es manual y no está motorizada).

---

### 2.2 Formato Princeton Instruments `.SPE` v3.x (`SPE Version = 3.0`)

Archivo representante: [`Testfile_Single_SPE3.spe`](../dataFiles/Testfile_Single_SPE3.spe).

1. **Estructura física**:
   - Cabecera binaria de 4100 bytes + bloque de datos en offset `4100` ($1 \times 1 \times 512 \times 4 = 2048\text{ bytes}$ en `float32`) + pie XML LightField en offset `6148` (`26468 bytes` de metadatos XML con namespaces `spe` y `exp`).
2. **Metadatos presentes, unidades y hallazgo crítico de conversión**:
   - **Hallazgo crítico en tiempo de exposición**: En el XML de LightField (`<Camera><ShutterTiming><ExposureTime>`), el valor almacenado es `2999.9999999999995`, que en el estándar SPE 3.0 de Princeton Instruments está expresado en **milisegundos (`ms`)** ($\approx 3.0\text{ s}$). El parser previo (`speFormatter/spe.py`, línea 184) leía por error el nodo `<ExposureStartedTimeStamp>` (que define la unidad de las marcas de tiempo de exportación CSV como `Microseconds`, `µs`) y etiquetaba `Exposition Time [µs]: 2999.9999999999995`. Al normalizar a `CanonicalMetadata.instrument_params.integration_time_s`, el valor canónico en segundos debe convertirse desde milisegundos (`3.0 s`).
   - `Grating`: extraído de `<Spectrometer><Grating><Selected>[500nm,150][2][0]</Selected>` $\rightarrow$ `150.0 l/mm` (blaze a `500 nm`).
   - `CenterWavelength`: `600.0 nm`.
   - `AnalogGain` y `EMGain`: separados explícitamente en `<Camera><Adc><AnalogGain>High</AnalogGain>` y `<EMGain>1</EMGain>`.
   - `Detector Temperature`: disponible en `<Camera><Sensor><Temperature><Reading>-47</Reading>` (y `<SetPoint>-50</SetPoint>`) en `°C`.
   - `Accumulations`: `<FramesCombined>1</FramesCombined>`.
   - `SensorName`: `'E2V 512 x 512 (CCD 97)(B)(eXcelon)'`.
   - `Origin/@created`: `'2022-04-04T15:11:43.0856027+02:00'`.
3. **Características del eje de longitudes de onda (`wl`)**:
   - Extraído de `<Calibrations><WavelengthMapping><Wavelength>`: vector explícito de 512 valores `float64` en $[546.132178, 653.991058]\text{ nm}$.
   - **Estrictamente no uniforme** (dispersión trigonométrica/polinómica real del espectrómetro): el paso entre píxeles adyacentes varía monótonamente desde $\Delta\lambda_{\min} = 0.21071673\text{ nm}$ hasta $\Delta\lambda_{\max} = 0.21140298\text{ nm}$ ($\sigma_{\Delta\lambda} = 1.986 \times 10^{-4}\text{ nm}$). Asumir una rejilla uniforme introduciría un error sistemático de calibración.
4. **Campos ausentes en SPE v3.x**:
   - `slit_width_um`: no figura nodo de rendija motorizada en este experimento (`None`).

---

### 2.3 Formato AvaSpec Mini `.XLSX` (`blanco.xlsx`)

Archivo representante: [`blanco.xlsx`](../dataFiles/blanco.xlsx).

1. **Estructura física**:
   - Libro Excel (`openpyxl`) cuya hoja activa se titula `'7413488SP'` (número de serie del espectrómetro AvaSpec).
   - Contiene **1629 píxeles espectrales** (filas 6 a 1634) y **30 adquisiciones sucesivas (réplicas)** en las columnas `B` a `AE`.
   - Matriz de intensidades `I` de dimensiones `(1629, 30)` en `float64`, con valores en $[-9.8318, 49612.8866]\text{ counts}$ (incluye valores ligeramente negativos por sustracción electrónica de línea base/dark).
2. **Metadatos presentes y unidades**:
   - Fila 1 (`Integration Time [msec]`): `250` ms en las 30 columnas $\rightarrow$ se convierte a **`integration_time_s = 0.25` s**.
   - Fila 2 (`Number of Averages`): `50` promedios por espectro $\rightarrow$ se mapea a **`accumulations = 50`**.
   - Fila 3 (Cabecera): `Wavelength [nm]` (col A) y `Counts` (cols B..AE) $\rightarrow$ `axis_unit = "nm"`, `intensity_unit = "counts"`.
   - Fila 4 (`Timestamp`): lista de 30 marcas de tiempo relativas del hardware (`0`, `1253141`, …, `39382355`, en unidades de $10\,\mu\text{s}$ internas de AvaSpec).
   - Fila 5 (`Date/Time`): lista de 30 marcas temporales (`2026-01-30 11:51:33` a `2026-01-30 11:58:07`, cadencia de ~13.5 s por espectro).
3. **Características del eje de longitudes de onda (`wl`)**:
   - Vector de 1629 puntos en $[144.567078, 1100.360990]\text{ nm}$.
   - **Fuertemente no uniforme** (calibración polinómica de fábrica del espectrómetro compacto de fibra): el paso por píxel varía entre $\Delta\lambda_{\min} = 0.558343\text{ nm}$ y $\Delta\lambda_{\max} = 0.607285\text{ nm}$ ($\sigma_{\Delta\lambda} = 1.427 \times 10^{-2}\text{ nm}$). Todas las 30 réplicas comparten exactamente el mismo vector `wl` (mismo `axis_id`).
4. **Campos ausentes en AvaSpec `.XLSX`**:
   - Al ser un espectrómetro compacto de configuración fija, el archivo `.xlsx` no incluye `grating_l_mm`, `analog_gain`, `em_gain`, `detector_temp_c` ni `slit_width_um`. Todos ellos se modelan como `None` en `OpticalParams` (prohibido rellenar con `0` o `-1`).

---

## 3. Tabla de Correspondencia: Instrumento $\rightarrow$ Esquema Canónico (`CanonicalMetadata` v0.1)

| Campo Canónico | Ubicación en Modelo | Tipo Pydantic (v0.1) | Origen `.SPE` v2.x (WinSpec) | Origen `.SPE` v3.x (LightField XML) | Origen `.XLSX` (AvaSpec Mini) | Regla de Normalización y Unidades SI |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `spectrum_id` | `CanonicalMetadata` | `str` (SHA-256 hex) | Derivado | Derivado | Derivado | `sha256(f"{checksum}:{replicate_index}")` |
| `group_id` | `CanonicalMetadata` | `str` | Nombre base (`Gain5`, `W_lamp`, `imagen_espectral_310`) | Nombre base (`Testfile_Single_SPE3`) | Nombre base (`blanco`) | Determinista a partir de lote/nombre base sin sufijo `_N` |
| `sample_name` | `CanonicalMetadata` | `str` | Nombre base del fichero | Nombre base del fichero | Nombre base del fichero (`blanco`) | String limpio sin extensión |
| `replicate_index` | `CanonicalMetadata` | `int` ($\ge 0$) | Sufijo numérico (`0..7` en `W_lamp`) o `0` | `0` (o índice de frame si 1D multi-frame) | Índice de columna `0..29` | Entero 0-indexado dentro del grupo |
| `sample_type` | `CanonicalMetadata` | `Literal["sample", "blank", "dark", "calibration_lamp"]` | Inferido/explícito (`W_lamp` $\rightarrow$ `calibration_lamp`) | Inferido/explícito (`sample`) | Inferido de nombre `blanco` $\rightarrow$ `blank` | Enumerado estricto |
| `instrument_type` | `CanonicalMetadata` & `OpticalParams` | `Literal["spe_princeton", "avaspec_xlsx"]` | `"spe_princeton"` | `"spe_princeton"` | `"avaspec_xlsx"` | Discriminador de `instrument_params` |
| `integration_time_s` | `OpticalParams` | `Optional[ float ]` ($> 0$) | `Exposition Time [s]` (offset 10, ya en `s`) | `<ShutterTiming><ExposureTime>` (en `ms` $\div 1000 \rightarrow \text{s}$) | Fila 1 `Integration Time [msec]` ($\div 1000 \rightarrow \text{s}$) | **Siempre en segundos (`s`)**. Prohibido $\le 0$ |
| `accumulations` | `OpticalParams` | `Optional[ int ]` ($\ge 1$) | `Accumulations` (offset 668) | `<FrameCombination><FramesCombined>` | Fila 2 `Number of Averages` | Entero $\ge 1$ |
| `grating_l_mm` | `OpticalParams` | `Optional[ float ]` ($> 0$) | `Grating [l/mm]` (offset 650, ej. `3600.0`) | `<Grating><Selected>` regex `,(\d+)\]` (ej. `150.0`) | No disponible $\rightarrow$ `None` | Líneas por milímetro ($\text{l/mm}$). Si $0 \rightarrow$ `None` |
| `central_wavelength_nm` | `OpticalParams` | `Optional[ float ]` ($> 0$) | `Central Wavelength [nm]` (offset 72) | `<Grating><CenterWavelength>` (`600.0`) | Derivado $(\lambda_0 + \lambda_{-1})/2$ (`622.464`) | En nanómetros (`nm`). Si $\le 0 \rightarrow$ `None` |
| `analog_gain` | `OpticalParams` | `Optional[ str ]` | `str(Gain)` (offset 148: `"1"`, `"5"`, `"150"`) | `<Adc><AnalogGain>` (`"High"`) | No disponible $\rightarrow$ `None` | Representación normalizada de ganancia analógica |
| `em_gain` | `OpticalParams` | `Optional[ int ]` ($\ge 1$) | No disponible $\rightarrow$ `None` | `<Adc><EMGain>` (`1`) | No disponible $\rightarrow$ `None` | Ganancia EM entera ($\ge 1$) o `None` |
| `detector_temp_c` | `OpticalParams` | `Optional[ float ]` | Offset 36 `float32` (`-20.0`, `-30.0`) o `None` | `<Sensor><Temperature><Reading>` (`-47.0`) | No disponible $\rightarrow$ `None` | Temperatura del sensor en `°C` |
| `slit_width_um` | `OpticalParams` | `Optional[ float ]` ($> 0$) | Offset 750 (si $> 0$, si `0.0` $\rightarrow$ `None`) | `<Spectrometer>` slit tag o `None` | No disponible $\rightarrow$ `None` | Ancho de rendija en micrómetros ($\mu\text{m}$) |
| `laser_wavelength_nm` | `OpticalParams` | `Optional[ float ]` ($> 0$) | `Laser Wavelength [nm]` (si `0.0` $\rightarrow$ `None`) | `<WavelengthLaserLine>` (`532.0`, si `0` $\rightarrow$ `None`) | No disponible $\rightarrow$ `None` | Longitud de onda láser en `nm` (`0.0` centinela $\rightarrow$ `None`) |
| `background_correction` | `OpticalParams` | `Optional[ bool ]` | `Background Correction` (offset 150) | `<BackgroundCorrection><Enabled>` | `None` | Booleano explícito o `None` |
| `detector_name` | `OpticalParams` | `Optional[ str ]` | `f"CCD_{CCD}"` (offset 40, ej. `"CCD_50"`) | `<SensorName>` (`"E2V 512 x 512..."`) | Nombre de hoja Excel (`"7413488SP"`) | Identificador del detector/espectrómetro |
| `axis_id` | `CanonicalMetadata` | `str` (SHA-256 hex) | Hash de `wl` | Hash de `wl` | Hash de `wl` | `sha256(np.ascontiguousarray(wl, dtype="<f8").tobytes())` |
| `axis_type` | `CanonicalMetadata` | `Literal["wavelength", "wavenumber", "energy", "mass_charge", "time"]` | `"wavelength"` | `"wavelength"` | `"wavelength"` | En v1 Óptica: `"wavelength"` |
| `axis_unit` | `CanonicalMetadata` | `Literal["nm", "cm-1", "eV", "u", "s"]` | `"nm"` | `"nm"` | `"nm"` | Unidad canónica del eje |
| `intensity_unit` | `CanonicalMetadata` | `Literal["counts", "cps", "absorbance", "transmittance", "relative"]` | `"counts"` | `"counts"` | `"counts"` (Fila 3 `Counts`) | Unidad física de la señal $I$ |
| `axis_min` | `CanonicalMetadata` | `float` | `float(np.min(wl))` | `float(np.min(wl))` | `float(np.min(wl))` | Valor mínimo real de `wl` |
| `axis_max` | `CanonicalMetadata` | `float` | `float(np.max(wl))` | `float(np.max(wl))` | `float(np.max(wl))` | Valor máximo real de `wl` |
| `axis_points` | `CanonicalMetadata` | `int` ($\ge 1$) | `len(wl)` (`1024`) | `len(wl)` (`512`) | `len(wl)` (`1629`) | Número de puntos del eje espectral |
| `axis_resolution` | `CanonicalMetadata` | `Optional[ float ]` | $(\lambda_{\max} - \lambda_{\min}) / N$ | $(\lambda_{\max} - \lambda_{\min}) / N$ | $(\lambda_{\max} - \lambda_{\min}) / N$ | Resolución media nominal ($\text{nm/píxel}$), **nunca sustituto de `wl`** |
| `frame_width` | `CanonicalMetadata` | `int` ($\ge 1$) | `Frame Width` (`1024`) | `Frame Width` (`512`) | `Frame Width` (`1629`) | Dimensión espectral horizontal |
| `frame_height` | `CanonicalMetadata` | `int` ($\ge 1$) | `Frame Height` (`1` o `256`) | `Frame Height` (`1`) | `1` | Dimensión espacial vertical ($>1 \Rightarrow$ imagen espectral) |
| `num_frames` | `CanonicalMetadata` | `int` ($\ge 1$) | `Number of Frames` (`1` o `5`) | `Number of Frames` (`1`) | `1` por espectro individual (30 en archivo) | Número de frames del registro |
| `data_classification` | `CanonicalMetadata` | `Literal["single", "overlay", "repetitions", "chronogram", "spectral_image", "spectral_image_repetitions"]` | Según dimensiones | `"single"` | `"repetitions"` | Clasificación estructural canónica |
| `source_file` | `CanonicalMetadata` | `str` | Nombre o ruta relativa normalizada | Nombre o ruta relativa normalizada | Nombre o ruta relativa normalizada | Trazabilidad al archivo inmutable |
| `acquisition_time` | `CanonicalMetadata` | `Optional[ datetime ]` | `Extended ISO Date and Time` | `Origin/@created` | Fila 5 `Date/Time[idx]` | `datetime` ISO 8601 (con zona horaria cuando exista) |
| `checksum` | `CanonicalMetadata` | `str` (64 hex chars) | SHA-256 del `.SPE` | SHA-256 del `.spe` | SHA-256 del `.xlsx` | Hash criptográfico del fichero crudo completo |
| `blank_ref` | `CanonicalMetadata` | `Optional[ str ]` | `None` (o `spectrum_id` del blanco asociado) | `None` | `None` | Referencia trazable al blanco/dark compatible |

---

## 4. Regla de Almacenamiento (Parquet vs. Zarr) y Tabla de Ejes (`axis_id`)

### 4.1 Cuándo usar Apache Parquet y cuándo Zarr

| Categoría Dimensional | Condición Geométrica | Formato Fuente de Verdad | Diseño de Esquema y Chunking | Ejemplos en `dataFiles/` |
| :--- | :--- | :--- | :--- | :--- |
| **Espectros 1D y Series de Réplicas** | `frame_height == 1` | **Apache Parquet** | Una fila por espectro individual (`spectrum_id` único). Columna `intensities` (`list<float64>` o `fixed_size_list`) + referencia a `axis_id` + metadatos canónicos serializados en columnas y en el header KV de Parquet. | `Gain5.SPE` (1 fila), `Testfile_Single_SPE3.spe` (1 fila), `W_lamp_0..7.SPE` (8 filas con mismo `group_id="W_lamp"`), `blanco.xlsx` (30 filas con `replicate_index=0..29` y mismo `axis_id`). |
| **Imágenes Espectrales 2D e Hipercubos 3D** | `frame_height > 1` | **Zarr** | Grupo Zarr indexado por `spectrum_id`. Array `intensities` con shape `(num_frames, frame_height, frame_width)` y chunks alineados por fotograma `(1, frame_height, frame_width)` para lectura rápida bajo demanda en PyTorch. Atributos `.zattrs` con el JSON de `CanonicalMetadata`. | `imagen_espectral_310.SPE` (`shape=(5, 256, 1024)`, chunks `(1, 256, 1024)`, `dtype=int32`). |

### 4.2 Tabla Deduplicada de Ejes Espectrales (`axes.parquet`)

Para evitar duplicar el vector de longitudes de onda en miles de réplicas (por ejemplo, las 30 repeticiones de `blanco.xlsx` comparten exactamente los mismos 1629 valores `float64`) y prohibir la suposición de rejilla uniforme:

- **Cálculo de `axis_id`**: Se normaliza el vector 1D `wl` a un array contiguo `numpy.float64` en orden little-endian (`<f8`), eliminando `-0.0`, y se calcula el digest SHA-256 de sus bytes crudos.
- **Esquema de la tabla de ejes**:
  - `axis_id` (`string`, PK)
  - `axis_type` (`string`: `"wavelength"`)
  - `axis_unit` (`string`: `"nm"`)
  - `axis_points` (`int64`)
  - `axis_min` (`float64`)
  - `axis_max` (`float64`)
  - `is_uniform` (`bool`: indica si $\max|\Delta\lambda - \overline{\Delta\lambda}| < 10^{-7}$)
  - `values` (`list<float64>`: vector exacto bit a bit)

### 4.3 Auditoría de `axis_id` en los Archivos Reales de `dataFiles/`

| Archivo(s) | `axis_points` | Rango `wl` $[\lambda_{\min}, \lambda_{\max}]$ (nm) | ¿Uniforme? | `axis_id` (primeros 16 caracteres hex) | Observaciones |
| :--- | ---: | :--- | :---: | :--- | :--- |
| `Gain5.SPE` | 1 024 | $[497.884361, 501.926727]$ | Sí (lineal SPE2) / Polinómico grado 2 en header | `d42480eb85c6b0ca...` | $\lambda_c = 500.0\text{ nm}$, red $3600\text{ l/mm}$ |
| `Testfile_Single_SPE3.spe` | 512 | $[546.132178, 653.991058]$ | **No** ($\Delta\lambda \in [0.2107, 0.2114]$) | `54173c022a92f5fb...` | Vector explícito XML LightField, red $150\text{ l/mm}$ |
| `W_lamp_0.SPE` .. `W_lamp_7.SPE` | 1 024 | $[375.411168, 411.989268]$ (8 ventanas) | Sí por ventana (8 ejes distintos) | 8 hashes `axis_id` únicos | Barrido de $\lambda_c \in \{380, 384, \dots, 408\}\text{ nm}$ (**mismatch legítimo de $\lambda_c$ en el grupo**) |
| `imagen_espectral_310.SPE` | 1 024 | $[304.020815, 314.845541]$ | Sí (lineal SPE2) / Polinómico grado 2 en header | `24c51e5b2ab16197...` | Hipercubo 3D `(5, 256, 1024)`, $\lambda_c = 309.5\text{ nm}$ |
| `blanco.xlsx` (30 espectros) | 1 629 | $[144.567078, 1100.360990]$ | **No** ($\Delta\lambda \in [0.5583, 0.6073]$) | `727319b04fb5f87b...` (compartido por las 30 réplicas) | Deduplicación 30:1 en la tabla de ejes |

