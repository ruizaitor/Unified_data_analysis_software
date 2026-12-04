# Plan de actuación: expansión a Espectrometría de Masas (v2 · Cuadrupolo y ToF)

*Documento de diseño y planificación · octubre de 2026*  
*Prerrequisito: Plataforma base completada en la **v1 (Espectroscopía Óptica)** — véase [`Plataforma espectroscópica revisión de diseño y plan de actuación.md`](Plataforma%20espectrosc%C3%B3pica%20revisi%C3%B3n%20de%20dise%C3%B1o%20y%20plan%20de%20actuaci%C3%B3n.md).*

> Documento histórico: la interfaz web mencionada en este plan ya no forma parte del proyecto.

## 1. Resumen y Justificación de Separación

La espectrometría de masas —tanto en analizadores de **cuadrupolo** (ICP-MS / GD-MS registrados en `.CSV` dentro de `dataFiles/MASAS/`) como de **tiempo de vuelo (ToF)** (`.RAW` + `run.info`)— presenta particularidades físicas y estructurales muy distintas de la espectroscopía óptica continua:

1. **Naturaleza discreta y multicanal del eje $m/z$:** En cuadrupolo se monitorizan isótopos discretos (`Li7`, `Th232`, `U238`) a lo largo del tiempo (cronogramas transitorios), mientras que en ToF el eje primario medido es tiempo de vuelo en nanosegundos convertido mediante una ley parabólica no uniforme a relación masa/carga ($m/z$).
2. **Prohibición física de interpolar en $m/z$:** A diferencia de un espectro óptico continuo, interpolar entre canales $m/z$ carece de sentido físico y altera el número de cuentas; requiere estrategias de *binning* conservativo o alineamiento por centroide isotópico.
3. **Cálculos analíticos específicos:** Segmentación de ventanas temporales (blanco previo de gas/ácido frente a ventana de ablación/señal estable), cálculo de ratios isotópicos (`ratio_iso`), corrección de deriva instrumental frente a patrón interno y límites de detección IUPAC ($\text{LOD} = 3\sigma_{\text{blank}} / m$).

Gracias al diseño de uniones discriminadas (`instrument_params`) y al patrón de estrategia en `SpectralGridResampler` establecidos en la **v1**, la integración de masas en esta **v2** se realiza de forma aditiva sin romper el catálogo ni la UI óptica.

---

## 2. Decisiones de Diseño Específicas para Masas

### 2.1 Organización del almacenamiento (Parquet vs Zarr en MS)

| Tipo de dato de Masas                                         | Formato | Organización                                                                                             |
| ------------------------------------------------------------- | ------- | -------------------------------------------------------------------------------------------------------- |
| Espectros de masas 1D (scans individuales o acumulados ToF)   | Parquet | Una fila por espectro con referencia a `axis_id` ($m/z$) e intensidades en cuentas o `cps`               |
| Cronogramas isotópicos de cuadrupolo (`.CSV`, tiempo $\times$ isótopos) | Parquet | Tabla columnar con eje temporal `Time [s]`, canales isotópicos monitorizados y metadatos de ventana      |
| Series temporales ToF de alta frecuencia (2D: tiempo $\times$ canal ToF) | Zarr    | Chunks bidimensionales alineados por ventana temporal y segmento de masa                                 |

### 2.2 Ejes en Espectrometría de Masas

- **Cuadrupolo (`.CSV`):** Posee dos ejes ortogonales:
  - Un eje discreto de **canales isotópicos / $m/z$** (ej. `['Li7', 'B11', 'Th232', 'U238']` con sus masas nominales/exactas).
  - Un eje temporal de adquisición (`Time [s]`) para seguimiento de señales transitorias.
- **Tiempo de Vuelo — ToF (`.RAW` / `run.info`):**
  - El eje nativo es el índice de bin temporal $t$ con periodo `AcquisitionPeriodNs` y retardo `AcquisitionTriggerDelayNs`.
  - La transformación a relación masa/carga se rige por la calibración parabólica:
    $$\frac{m}{z} = (t \cdot c_2 + c_1)^2$$
  - Se almacena el vector $m/z$ resultante en la tabla de ejes (`axis_id`) junto con los coeficientes de calibración $(c_1, c_2)$ en `ToFParams` para permitir recalibraciones sin perder el crudo.

### 2.3 Extensión del Modelo `CanonicalMetadata`

Se añaden dos miembros a la unión discriminada `instrument_params`:

- **`QuadrupoleParams` (`instrument_type = "quadrupole_ms"`):**
  - `dwell_time_ms`: tiempo de residencia por isótopo.
  - `isotopes`: lista estandarizada de isótopos registrados (ej. `["7Li", "232Th", "238U"]`).
  - `internal_standard_isotope`: isótopo de referencia interna (opcional).
  - `blank_window_s`: tupla `(t_start, t_end)` de la región de blanco previo en el cronograma.
  - `signal_window_s`: tupla `(t_start, t_end)` de la ventana analítica activa.
  - `plasma_power_w`, `nebulizer_flow_l_min`, `extraction_voltage_v` (opcionales según equipo).
- **`ToFParams` (`instrument_type = "tof_ms"`):**
  - `acquisition_period_ns`: periodo de muestreo del digitalizador.
  - `trigger_delay_ns`: retardo de disparo.
  - `num_accumulations` / `segments`: acumulaciones por espectro.
  - `calib_c1`, `calib_c2`: coeficientes de calibración de masas.
  - `detector_mode`: `"ADC"` o `"CPS"`.

---

## 3. Cálculo Analítico de Masas y Remuestreo Conservativo

### 3.1 Estrategia de Remuestreo en `SpectralGridResampler`

- **Prohibición de interpolación continua en $m/z$:** El remuestreador bloquea por validación cualquier intento de aplicar `linear`, `spline` o `pchip` cuando `axis_type == "mass_charge"`.
- **Estrategia `MassBinningStrategy`:**
  - Para espectros de perfil ToF: integración/suma o promedio ponderado por solapamiento de intervalos sobre bins $\Delta(m/z)$ fijos, garantizando la **conservación estricta de cuentas totales** ($\sum I_{\text{origen}} = \sum I_{\text{remuestreado}}$).
  - Para datos centroidados / cuadrupolo: asignación exacta a tabla de masas canónica de isótopos (vector de características de dimensión fija por lista de isótopos seleccionados).
- **Remuestreo en el eje temporal (Cronogramas):** Interpolación o *downsampling* por promediado de ventana temporal para uniformizar la cadencia de muestreo entre distintos experimentos transitorios.

### 3.2 Migración y Formalización de `Suavizador_cuadrupolo.py` y `spectralFormatter.py`

Toda la lógica científica actualmente contenida en los scripts monolíticos [`Suavizador_cuadrupolo.py`](Suavizador_cuadrupolo.py) y [`spectralFormatter.py`](spectralFormatter.py) se desacopla de rutas locales y gráficos para integrarse en `spectral.analysis.mass`:

1. **Procesamiento de Cronogramas (`chronogram`):**
   - Suavizado opcional de series temporales (Savitzky-Golay / media móvil configurables sin alterar el dato crudo).
   - Detección automática o parametrizada de escalón de subida/bajada para delimitar la ventana de blanco previo (`blank_window_s`) y la meseta de señal analítica (`signal_window_s`).
2. **Sustracción de Blanco en Transitorios:**
   - Cálculo del fondo medio y desviación estándar ($\sigma_{\text{blank}}$) por isótopo en la ventana de blanco previo y sustracción sobre la ventana de señal neta.
3. **Ratios Isotópicos y Patrón Interno (`ratio_iso`):**
   - Cálculo punto a punto en el tiempo y promedio en ventana de relaciones isotópicas $I(\text{Isótopo}_A) / I(\text{Isótopo}_{\text{ref}})$, propagando la incertidumbre combinada.
4. **Figuras de Mérito de Masas:**
   - Estabilidad temporal de la señal y del ratio isotópico ($\text{RSD} = \text{std}/\text{mean}$) frente a parámetros instrumentales (ángulos, energías, frecuencias).
   - Relación Señal/Ruido ($\text{SNR}$) y Límite de Detección ($\text{LOD} = 3\sigma_{\text{blank}} / \text{sensibilidad}$).
5. **Conversión ToF (`spectralFormatter.py`):**
   - Transformación vectorizada de registros crudos ADC a cuentas por segundo (`CPS`) considerando acumulaciones y ancho de pulso.

---

## 4. Plan de Actuación por Fases (v2 · Masas)

| Fase | Contenido (Alcance Masas)                                      | Agente principal                                      | Duración orientativa |
| ---- | -------------------------------------------------------------- | ----------------------------------------------------- | -------------------- |
| M0   | Inventario de datos de masas (`MASAS/`, `.RAW`) y contratos v2 | `data-structure-supervisor`                           | 1 semana             |
| M1   | Parsers de Masas (`QuadrupoleCSVParser`, `ToFParser`) y esquemas | `data-structure-supervisor`                           | 2 semanas            |
| M2   | Extensión de `SpectralQuery` para filtros isotópicos y ventanas | `query-engine-engineer`                               | 1–2 semanas          |
| M3   | Módulo `spectral.analysis.mass` y `MassBinningStrategy`        | `scientific-calculations-agent`                       | 2 semanas            |
| M4   | Extensión de la UI para cronogramas, ratios y espectros $m/z$  | `ui-visualization-agent`                              | 2 semanas            |
| M5   | Tensores de Masas para PyTorch y retirada de scripts legacy    | `query-engine-engineer` + `architecture-guardian`     | 1 semana             |

### 4.1 Fase M0: Inventario de datos de masas y contratos v2

- Recopilar y documentar los ficheros de cuadrupolo en [`dataFiles/MASAS/`](dataFiles/MASAS) (ej. `linea34.csv` y series adicionales) y muestras de espectrometría ToF (`.RAW` + `run.info`).
- Extraer casos de referencia (*golden outputs*) ejecutando [`Suavizador_cuadrupolo.py`](Suavizador_cuadrupolo.py) sobre datos conocidos para asegurar que la refactorización mantenga paridad numérica exacta.
- Congelar los modelos Pydantic `QuadrupoleParams` y `ToFParams`.

### 4.2 Fase M1: Parsers de Cuadrupolo y ToF

- Implementar `QuadrupoleCSVParser(BaseSpectrumParser)`:
  - Lectura de cabeceras de adquisición, extracción de la columna temporal `Time [Sec]` y columnas de isótopos en `cps`.
  - Normalización de nomenclatura isotópica (`Li7` / `7Li`).
- Implementar `ToFRawParser(BaseSpectrumParser)` rescatando y completando la lógica de [`spectralFormatter.py`](spectralFormatter.py):
  - Parseo seguro de `run.info` (sin usar `eval()` arbitrario; usar `ast.literal_eval` o parser estructurado).
  - Lectura binaria de `.raw`, cálculo del eje $m/z$ parabólico y conversión ADC → CPS.
- Persistir en Parquet/Zarr e indexar en el catálogo DuckDB existente.

### 4.3 Fase M2: Consultas específicas de Masas en `SpectralQuery`

- Añadir filtros por isótopos monitorizados (ej. buscar todas las mediciones que contengan `U238` y `Th232` simultáneamente).
- Filtrado por modo de detector (`ADC`/`CPS`), tiempo de *dwell*, y búsqueda de réplicas para curvas de calibración o barridos paramétricos.

### 4.4 Fase M3: Cálculos de Masas y Remuestreo por Binning

- Implementar el submódulo `spectral.analysis.mass` con funciones puras y tipadas para:
  - Segmentación de cronogramas (blanco vs señal).
  - Cálculo de `ratio_iso`, SNR, RSD ($\text{std}/\text{mean}$) y LOD.
- Añadir `MassBinningStrategy` a `SpectralGridResampler` con tests de propiedad (`hypothesis`) que certifiquen que la suma integrada de cuentas se conserva tras el binning.
- Validar todos los resultados contra los *golden outputs* capturados en la Fase M0 a partir de `Suavizador_cuadrupolo.py`.

### 4.5 Fase M4: Integración en la UI Interactiva

- **Vista de Cronogramas de Cuadrupolo:** gráfico temporal multi-isótopo con selectores interactivos de rango (sliders/brush) para ajustar visualmente la ventana de blanco previo y la ventana de integración de señal.
- **Panel de Ratios Isotópicos y Estabilidad:** tabla y gráficas de evolución de `ratio_iso` y $\text{std}/\text{mean}$ entre archivos de una serie experimental.
- **Vista de Espectros $m/z$ (ToF / Scans):** representación en modo *stick/centroid* o perfil continuo con identificación de picos isotópicos en el cursor HUD.

### 4.6 Fase M5: Integración con Redes Neuronales y Limpieza Legacy

- Extender `SpectralDataset` para soportar:
  - Entradas multicanal isotópicas (series temporales $(C_{\text{isótopos}}, T)$).
  - Espectros ToF binned en rejilla $m/z$ conservativa.
- Una vez verificada la paridad funcional y superados todos los tests de regresión, archivar o retirar los scripts monolíticos antiguos (`Suavizador_cuadrupolo.py` y `spectralFormatter.py`), dejando una arquitectura 100% unificada.

---

## 5. Criterios de Aceptación y Riesgos de la v2

| Riesgo en Masas                                     | Impacto | Mitigación                                                                                   |
| --------------------------------------------------- | ------- | -------------------------------------------------------------------------------------------- |
| Pérdida de cuentas o distorsión de picos al remuestrear | Alto    | Prohibir interpolación en $m/z$; test automático de conservación de suma total en `MassBinningStrategy` |
| Discrepancia numérica respecto a `Suavizador_cuadrupolo.py` | Alto    | Capturar salidas de referencia (*golden tests*) antes de migrar las fórmulas                 |
| Uso de `eval()` al leer diccionarios en `run.info`  | Medio   | Sustituir por `ast.literal_eval` y validación con Pydantic                                   |
| Selección errónea de ventana temporal de blanco/señal | Medio   | Guardar los límites `(t_start, t_end)` en los metadatos derivados y permitir ajuste visual en la UI |

