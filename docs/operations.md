# Operaciones: Visualización y Figuras de Mérito

Este documento describe con detalle matemático y funcional las dos operaciones nucleares que se desarrollan a partir del formato de datos común: la **visualización gráfica adaptativa** y los **cálculos analíticos de figuras de mérito**.

Para la descripción de la arquitectura del software, clasificación de archivos y modelo de datos, consulta [docs/architecture.md](architecture.md).

---

## 1. Visualización Espectral Adaptativa (`utils/plot.py`)

El subsistema de visualización inspecciona dinámicamente las dimensiones geométricas y temporales de la matriz de intensidades $I$ y las longitudes de onda $\lambda$ contenidas en el objeto `SpectralData`. Con base en ello, selecciona y ejecuta automáticamente una de tres estrategias gráficas:

```mermaid
flowchart TD
    A[SpectralData] --> B{frame_height > 1?}
    B -- No --> C[1. Gráfico de Líneas _plot_lines]
    B -- Sí --> D{num_frames > 1?}
    D -- No --> E[2. Mapa de Calor Estático _plot_heatmap]
    D -- Sí --> F[3. Visor Navegable Interactivo _plot_navigable_heatmap]
```

---

### 1.1. Gráficos de Líneas 1D (`_plot_lines`)

Diseñado para espectros convencionales donde la dimensión espacial vertical del detector es unitaria (`frame_height == 1`).

#### Algoritmo de correspondencia $(\lambda, I)$:
1. **Correspondencia unívoca ($n_{\lambda} == n_{I}$)**:
   - Ocurre cuando cada espectro dispone de su propio vector calibrado de longitudes de onda.
   - Se traza cada par $(x_i, y_i) = (\lambda_{:, i}, I_{:, i})$ asignando una gradiente del mapa de color continuo `viridis`:
     $$c_i = \text{colormap}_{\text{viridis}}\left(\frac{i}{\min(\text{max\_lines}, n_I) - 1}\right)$$
2. **Espectros múltiples con eje compartido ($n_I > n_{\lambda}$)**:
   - Se calcula el factor de réplicas por longitud de onda:
     $$k = \lfloor n_I / n_{\lambda} \rfloor, \quad \text{sobrantes} = n_I \pmod{n_{\lambda}}$$
   - Si existen columnas sobrantes, se descartan para evitar asimetrías tensoriales.
   - El vector $\lambda$ se expande mediante repetición horizontal (`np.repeat(wl, k, axis=1)`).
   - Se asignan colores discretos cíclicos con `tab10` para agrupar visualmente las réplicas bajo un mismo perfil espectral.
3. **Gestión de legibilidad**:
   - Para no saturar el área de trazado, la leyenda solo se genera automáticamente si el número total de curvas es $n_I \le 20$.
   - El eje X se parametriza en nanómetros ($\lambda\text{ [nm]}$), el eje Y en cuentas del detector ($I\text{ [cts]}$), y se activa una rejilla métrica de contraste.

---

### 1.2. Mapas de Calor 2D Estáticos (`_plot_heatmap`)

Diseñado para imágenes espectrales monocuadro (`frame_height > 1`, `num_frames == 1`), donde una dimensión representa la dispersión espectral y la otra la coordenada espacial vertical del detector.

#### Configuración de la transformación y escala:
- **Ejes físicos (`extent`)**:
  - Eje horizontal (longitud de onda calibrada): $[\lambda_0, \lambda_{\text{end}}]$.
  - Eje vertical (altura espacial del sensor en píxeles): $[0, H]$, donde $H = \text{frame\_height}$.
- **Transformación de imagen**:
  - Matriz de intensidad 2D $I \in \mathbb{R}^{H \times W}$.
  - Se visualiza con `origin='lower'` para hacer coincidir el píxel vertical inferior con el origen de coordenadas espaciales.
  - Paleta radiométrica `inferno` con interpolación `nearest` para preservar la resolución nativa sin suavizados artificiales que enmascaren píxeles calientes o líneas finas.
  - Barra de color calibrada con la magnitud física de fotoconteo ($I\text{ [cts]}$).

---

### 1.3. Visor Navegable Interactivo (`_plot_navigable_heatmap`)

Diseñado para series temporales o cinéticas de imágenes espectrales (`frame_height > 1`, `num_frames > 1`), con tensor tridimensional $I \in \mathbb{R}^{N_{\text{frames}} \times H \times W}$.

#### Mecanismos de renderizado y control:
1. **Normalización Global de Rango Dinámico**:
   - A diferencia de visualizadores estándar que recalculan el mapa de color cuadro a cuadro, el visor fija los límites de brillo globalmente:
     $$v_{\min} = \min_{t, y, x} I(t, y, x), \quad v_{\max} = \max_{t, y, x} I(t, y, x)$$
   - Esto evita variaciones ilusorias de intensidad debidas al autoescalado y permite evaluar cuantitativamente la atenuación o incremento de la señal entre fotogramas.
2. **Control Reactivo por Teclado**:
   - Se captura el evento `key_press_event` de Matplotlib manteniendo un estado mutable del índice de fotograma activo:

| Tecla | Acción | Lógica de Actualización |
| :--- | :--- | :--- |
| `→` (Derecha) | Fotograma siguiente | `idx = min(idx + 1, n_frames - 1)` |
| `←` (Izquierda) | Fotograma anterior | `idx = max(idx - 1, 0)` |
| `Home` | Primer fotograma | `idx = 0` |
| `End` | Último fotograma | `idx = n_frames - 1` |

3. **Refresco Eficiente en Memoria**:
   - En lugar de destruir y recrear la figura en cada interacción, se actualiza el buffer de imagen existente mediante `im.set_data(I[idx])` y se invoca `fig.canvas.draw_idle()`, proporcionando una respuesta fluida sin sobrecarga de memoria.

---

### 1.4. Zoom Interactivo y Cursor con Coordenadas HUD (`_attach_zoom_and_cursor`)

Todas las modalidades gráficas (líneas 1D, mapas de calor 2D y visores 3D) integran un motor interactivo desacoplado:

#### 1. Zoom Continuo Centrado en Cursor (Rueda del Ratón)
- **Evento**: `scroll_event`.
- **Comportamiento**: Calcula un factor de escala base ($s = 1.25$ para alejamiento / $s = 0.8$ para acercamiento) preservando el punto focal donde se sitúa el puntero $(x_0, y_0)$:
  $$x_{\min}' = x_0 - (x_0 - x_{\min}) \cdot s, \quad x_{\max}' = x_0 + (x_{\max} - x_0) \cdot s$$
  $$y_{\min}' = y_0 - (y_0 - y_{\min}) \cdot s, \quad y_{\max}' = y_0 + (y_{\max} - y_0) \cdot s$$
- **Restauración Instantánea**: Al hacer **doble clic** en cualquier punto de los ejes (`button_press_event.dblclick`), la vista regresa de inmediato a los límites originales de la adquisición.

#### 2. Retícula Dinámica (Crosshair) y Recuadro HUD
- **Evento**: `motion_notify_event`.
- **Retícula**: Dos líneas guía (`axvline`, `axhline`) en estilo punteado con opacidad equilibrada que siguen al puntero sin obstruir los picos espectrales.
- **Detección Automática de Magnitud Física**:
  - Si el conjunto de datos proviene de espectrometría de masas / cuadrupolo / ToF:
    $$\text{Recuadro}: \quad \begin{cases} m/z: & X \text{ u} \\ I: & Y \text{ cps} \end{cases}$$
  - Si el conjunto de datos es óptico / espectroscópico:
    $$\text{Recuadro}: \quad \begin{cases} \lambda: & X \text{ nm} \\ I: & Y \text{ cts} \end{cases}$$
  - En mapas de calor bidimensionales, reporta además la coordenada espacial discreta del píxel sensor ($Y\text{ px}$) y el valor matricial real interpolado en dicha celda.
- **Diseño Ergonómico**: Caja con bordes redondeados (`boxstyle="round,pad=0.45"`), fondo antracita (`#1e1e1e`), tipografía monoespaciada de alto contraste y borde en azul eléctrico (`#00aaff`). Al salir del área de los ejes, el cursor y el recuadro se ocultan automáticamente.

#### 3. Detección Automática de Límites de Representación (`_detect_data_limits`, `_detect_heatmap_limits`)
- **Filtrado de Valores No Finitos**: Discrimina automáticamente valores `NaN` o $\pm\infty$ en $\lambda$ e $I$.
- **Ajuste del Eje Horizontal ($X$)**:
  - Calcula $x_{\min} = \min(\lambda)$ y $x_{\max} = \max(\lambda)$.
  - Aplica un ajuste sin espacios vacíos ficticios, evitando que el espectro quede comprimido por orígenes artificiales en cero ($x=0$).
- **Ajuste Ergonómico del Eje Vertical ($Y$)**:
  - Calcula la amplitud $\Delta y = y_{\max} - y_{\min}$.
  - Introduce márgenes proporcionales ($\text{pad}_{\text{bottom}} = 4\%$, $\text{pad}_{\text{top}} = 4\%$):
    $$y_{\text{lim\_min}} = y_{\min} - 0.04 \cdot \Delta y, \quad y_{\text{lim\_max}} = y_{\max} + 0.04 \cdot \Delta y$$
  - Garantiza que la línea base y los máximos de emisión se observen íntegramente sin chocar contra el borde de la ventana.
- **Mapas de Calor**: Fija el eje $X$ en $[x_{\min}, x_{\max}]$ y el eje espacial $Y$ en $[0, \text{Frame Height}]$, calculando el rango dinámico de color ($v_{\min}, v_{\max}$) con funciones de mínimo/máximo sobre valores finitos.

---

## 2. Cálculos Analíticos y Figuras de Mérito

A partir de los tensores normalizados y los metadatos integrados, el sistema ejecuta cálculos analíticos orientados a evaluar la calidad de los datos, el rendimiento instrumental y la incertidumbre de medida.

---

### 2.1. Sustracción de Fondo y Señal Neta

Para corregir la corriente oscura del detector o la emisión continua de la fuente (e.g. plasma o descarga luminiscente), se define una ventana temporal o espectral previa a la excitación $[t_{\text{ini\_bkg}}, t_{\text{end\_bkg}}]$:

1. **Localización de Puntos de Corte**:
   Se emplea la función de distancia mínima euclídea `find_nearest`:
   $$j_{\text{corte}} = \arg\min_j |t_j - t_{\text{objetivo}}|$$

2. **Cálculo del Fondo Medio por Canal**:
   $$\overline{\text{bkg}}_i = \frac{1}{N_{\text{bkg}}} \sum_{j = j_{\text{ini\_bkg}}}^{j_{\text{end\_bkg}}} I_i(t_j)$$

3. **Señal Neta Transitoria**:
   $$I_{\text{neto}, i}(t) = I_i(t) - \overline{\text{bkg}}_i$$

---

### 2.2. Estimación del Ruido y Relación Señal/Ruido (SNR)

El ruido instrumental se evalúa a partir de la fluctuación estocástica del fondo:

1. **Desviación Estándar del Fondo**:
   $$\sigma_{\text{bkg}, i} = \sqrt{\frac{1}{N_{\text{bkg}} - 1} \sum_{j = j_{\text{ini\_bkg}}}^{j_{\text{end\_bkg}}} \left(I_i(t_j) - \overline{\text{bkg}}_i\right)^2}$$

2. **Ruido Cuadrático (Shot Noise)**:
   $$\text{Ruido}_i = \sqrt{\sigma_{\text{bkg}, i}}$$

3. **Relación Señal/Ruido (SNR)**:
   Calculada sobre el pico de máxima emisión o sobre el promedio en la zona analítica $[t_{\text{ini}}, t_{\text{end}}]$:
   $$\text{SNR}_i = \frac{\overline{I}_{\text{neto}, i}}{\sigma_{\text{bkg}, i}}$$

---

### 2.3. Ratios Isotópicos Transitorios y Normalizados (`ratio_iso`)

En espectrometría de masas y fluorescencia atómica, la fluctuación del transporte de muestra o de la potencia del plasma se compensa normalizando frente a un isótopo o línea de referencia interna ($I_{\text{ref}}$, e.g. $^{238}\text{U}$):

1. **Cálculo del Ratio Puntual**:
   $$R_i(t) = \frac{I_i(t) - \overline{\text{bkg}}_i}{I_{\text{ref}}(t) - \overline{\text{bkg}}_{\text{ref}}}$$

2. **Filtrado de Valores No Físicos**:
   - Si la señal corregida es $\le 0$, el denominador es nulo o se produce división por cero ($\infty$), el valor se reemplaza por `NaN` para no desvirtuar los estadísticos posteriores.

3. **Dispersión del Ratio en Estado Estacionario**:
   Se calcula la desviación estándar temporal del ratio en la meseta analítica:
   $$\sigma_{R, i} = \text{std}\left(R_i(t)\right)_{t \in [t_{\text{ini}}, t_{\text{end}}]}$$

4. **Perfil Normalizado de Señal**:
   Para comparar la dinámica de desorción o ablación de distintos elementos independientemente de su concentración absoluta:
   $$R_{i, \text{norm}}(t) = \frac{R_i(t)}{\max_{t \in [t_{\text{ini}}, t_{\text{end}}]} R_i(t)}$$

---

### 2.4. Evaluación de Estabilidad Instrumental: Figura de Mérito $\text{std}/\text{mean}$

Para evaluar la reproducibilidad de un diseño de interfase (por ejemplo, el efecto del dispositivo suavizador en ablación láser frente al ángulo de incidencia o caudal), se construye la figura de mérito combinada:

$$\text{FoM}_i = \frac{\sigma_{R, i}}{\overline{I}_{\text{neto}, i}} = \frac{\text{std}\left(R_i\right)}{\text{mean}\left(I_i\right)}$$

- **Significado físico**: Cuantifica la dispersión residual del ratio normalizada por la intensidad neta disponible. Valores menores indican una mayor estabilidad y reproducibilidad analítica.
- **Mapeo de condiciones experimentales**: Permite representar curvas de $\text{FoM}$ frente a matrices de parámetros operativos (e.g. ángulo del cabezal $0^\circ \dots 40^\circ$, frecuencia $1\text{ Hz} \dots 10\text{ Hz}$ y tamaño de spot $10\,\mu\text{m} \dots 40\,\mu\text{m}$).

---

### 2.5. Calibraciones Espectrales y Físicas Derivadas

Los parsers calculan automáticamente parámetros ópticos y espectrométricos esenciales durante la ingesta:

1. **Longitud de Onda Central y Rango**:
   $$\lambda_{\text{central}} = \frac{\lambda_{\text{inicial}} + \lambda_{\text{final}}}{2}$$
   $$\text{Rango} = [\lambda_{\text{inicial}}, \lambda_{\text{final}}]$$

2. **Resolución Espectral por Píxel**:
   $$\Delta\lambda = \frac{|\lambda_{\text{final}} - \lambda_{\text{inicial}}|}{N_{\text{píxeles}}}$$

3. **Calibración Parabólica Tiempo de Vuelo a Masa ($m/z$)** *(Planificado para v2 - Masas)*:
   Para detectores ToF donde la adquisición registra tiempos de llegada en nanosegundos ($t$):
   $$\text{Masa} = \left(t \cdot c_2 + c_1\right)^2$$
   donde $c_1$ y $c_2$ son los coeficientes de calibración extraídos de `run.info`.

