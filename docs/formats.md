# Formatos de Datos Soportados y Planificados

Este documento describe las características de los distintos formatos de archivo de entrada que procesa la herramienta, la procedencia de los instrumentos y cómo se extraen sus variables físicas.

---

## 1. Princeton Instruments (`.SPE`)

Formato binario propietario ampliamente utilizado en cámaras CCD espectroscópicas y detectores ICCD de Princeton Instruments (e.g., PIXIS, ProEM, IsoPlane).

### Versión 2.X (SPE 2.0 - 2.5)
- **Estructura**: Cabecera binaria de tamaño fijo (4100 bytes) seguida de los datos espectrales crudos.
- **Variables extraídas**:
  - Píxeles de ancho (`Frame Width`) y alto (`Frame Height`).
  - Número de repeticiones (`Number of Frames`).
  - Tipo de datos (`Numpy Type`, `Item Size`).
  - Longitud de onda inicial, final y central calculada.
  - Tiempo de exposición, ganancia analógica y recuento de acumulaciones.
  - Parámetros de red de difracción (`Grating [l/mm]`).
  - Timestamp ISO decodificado de fecha y hora local/UTC.

### Versión 3.X (SPE 3.0+)
- **Estructura**: Cabecera binaria básica, datos de imagen/espectro y un bloque final en formato XML codificado en UTF-8 con esquemas estandarizados (`spe` y `exp`).
- **Variables extraídas**:
  - Calibración espectral punto a punto (`WavelengthMapping`).
  - Metadatos completos de dispositivos (Cámara, Espectrómetro, Red seleccionada).
  - Tiempos precisos con unidades (`LightUnit`, `ExposureStartedTimeStamp`).
  - Corrección de fondo activa y combinación de fotogramas (`FramesCombined`).

---

## 2. Espectrómetros Avaspec Mini (`.XLSX` / `.XLS`)

Hojas de cálculo generadas por el software de control de espectrómetros de fibra óptica compactos (e.g., Avantes AvaSpec).

- **Estructura del archivo**:
  - **Nombre de la hoja activa**: Identificador/número de serie del instrumento (ej: `7413488SP`).
  - **Fila 1**: Tiempo de integración (`Integration Time [msec]`).
  - **Fila 2**: Número de promedios promediados por lectura (`Number of Averages`).
  - **Fila 3**: Encabezados de columnas (`Wavelength [nm]` en columna A, `Counts` en columnas sucesivas).
  - **Fila 4**: Timestamp experimental.
  - **Fila 5**: Fecha y hora legible de la adquisición.
  - **Filas 6+**: Datos numéricos continuos (Columna A: Longitud de onda calibrada; Columnas B+: Cuentas de intensidad por espectro).
- **Procesamiento automático**: Cálculo del número de puntos, detección de espectros múltiples por archivo, longitud de onda central y resolución media en $\text{nm/píxel}$.

---

## 3. Espectrometría de Masas con Cuadrupolo (`.CSV`)

Datos de monitoreo isotópico y análisis transitorio procedentes de espectrómetros de masas con plasma acoplado por inducción (ICP-MS) o fuentes de descarga luminiscente (GD-MS).

- **Estructura**:
  - Filas de cabecera con parámetros de adquisición (tiempo de dwell, configuración del cuadrupolo).
  - Columna temporal (`Time [Sec]`).
  - Columnas de señal por isótopo registrado (e.g. `Li7`, `Th232`, `U238`) en cuentas por segundo (cps).
- **Tratamiento en el proyecto**: Ingesta en objetos `chronogram`, segmentación de blancos previos y ventana analítica activa.

---

## 4. Archivos Crudos de Espectrometría ToF (`.RAW` / `run.info`)

Estructura de archivos de espectrometría de masas por tiempo de vuelo (Time-of-Flight MS).

- **`run.info`**: Archivo de configuración en texto con diccionario serializado que contiene:
  - Información de segmentos (`SegmentInfo`).
  - Número de acumulaciones y periodos de adquisición en nanosegundos (`AcquisitionPeriodNs`).
  - Retardo de disparo (`AcquisitionTriggerDelayNs`).
  - Coeficientes de calibración de masas ($c_1, c_2$) para la transformación parabólica:
    $$\text{Mass} = (t \cdot c_2 + c_1)^2$$
- **`1.raw`**: Registros serializados con sumas acumuladas de conteo (ADC a CPS).

