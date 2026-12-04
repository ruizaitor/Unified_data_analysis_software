import os
import matplotlib

# Configurar backend interactivo de forma segura sólo si no se ha fijado explícitamente
if not os.environ.get("MPLBACKEND"):
    try:
        matplotlib.use('TkAgg')
    except Exception:
        pass

import matplotlib.pyplot as plt
import numpy as np


def _detect_data_limits(wl, I, pad_x=0.005, pad_y=0.04):
    """
    Calcula de forma automática y precisa los límites óptimos de representación
    en ambos ejes (longitud de onda / masa en X, e intensidad en Y).
    Filtra valores finitos y aplica un margen ergonómico vertical para evitar
    que los picos o la línea base toquen los bordes de la ventana.
    """
    wl_clean = wl[np.isfinite(wl)]
    I_clean = I[np.isfinite(I)]

    if len(wl_clean) == 0:
        x_min, x_max = 0.0, 1.0
    else:
        x_min, x_max = float(np.min(wl_clean)), float(np.max(wl_clean))

    if len(I_clean) == 0:
        y_min, y_max = 0.0, 1.0
    else:
        y_min, y_max = float(np.min(I_clean)), float(np.max(I_clean))

    # Evitar singularidades si todos los valores son iguales
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0
    if y_min == y_max:
        y_min -= 1.0
        y_max += 1.0

    # Margen horizontal ajustado para llenar la ventana
    dx = x_max - x_min
    x_lim = (x_min - dx * pad_x, x_max + dx * pad_x)

    # Margen vertical para no recortar la línea base ni los picos
    dy = y_max - y_min
    y_lim = (y_min - dy * pad_y, y_max + dy * pad_y)

    return x_lim, y_lim


def _detect_heatmap_limits(wl, height):
    """Detecta los límites exactos de coordenadas para mapas de calor e imágenes espectrales."""
    wl_clean = wl[np.isfinite(wl)]
    if len(wl_clean) == 0:
        x_min, x_max = 0.0, 1.0
    else:
        x_min, x_max = float(np.min(wl_clean)), float(np.max(wl_clean))

    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0

    x_lim = (x_min, x_max)
    y_lim = (0, height)
    return x_lim, y_lim


def _get_axis_labels(sd):
    """Detecta las unidades y etiquetas físicas (óptico vs espectrometría de masas)."""
    meta = sd.metadata if hasattr(sd, "metadata") and sd.metadata else {}
    
    # Comprobar si corresponde a masas / cuadrupolo / ToF
    is_mass = False
    for k in meta.keys():
        if any(term in k.lower() for term in ["mass", "m/z", "isotope", "quadrupole"]):
            is_mass = True
            break
    if hasattr(sd, "filenames") and sd.filenames:
        if any(term in sd.filenames[0].lower() for term in ["mass", "linea", "csv"]):
            is_mass = True

    if is_mass:
        x_name = "m/z"
        x_unit = "u"
        y_name = "I"
        y_unit = "cps"
    else:
        x_name = "λ"
        x_unit = meta.get("Wavelength Units", "nm")
        y_name = "I"
        y_unit = "cts"

    return x_name, x_unit, y_name, y_unit


def _attach_zoom_and_cursor(fig, ax, x_name, x_unit, y_name, y_unit, x_lim, y_lim, is_heatmap=False, get_data_func=None):
    """
    Añade funcionalidades interactivas:
    1. Fijación y restauración de límites automáticos exactos (orig_xlim, orig_ylim).
    2. Zoom interactivo continuo con la rueda del ratón centrado en el cursor.
    3. Reset del zoom a escala original con doble clic.
    4. Cursor reticular (crosshair) sutil que sigue al ratón.
    5. Recuadro flotante (HUD/Tooltip) con coordenadas exactas (λ o m/z, e Intensidad).
    """
    # Establecer de forma estricta los límites óptimos calculados
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    orig_xlim = x_lim
    orig_ylim = y_lim

    # Líneas reticulares guía inicializadas en el centro para no alterar los límites de datos
    mid_x = (x_lim[0] + x_lim[1]) / 2.0
    mid_y = (y_lim[0] + y_lim[1]) / 2.0
    vline = ax.axvline(x=mid_x, color='#666666', linestyle='--', linewidth=0.8, alpha=0.7)
    hline = ax.axhline(y=mid_y, color='#666666', linestyle='--', linewidth=0.8, alpha=0.7)
    vline.set_visible(False)
    hline.set_visible(False)

    # Recuadro flotante con estilo HUD (fondo oscuro, borde azul eléctrico)
    annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(15, 15),
        textcoords="offset points",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1e1e1e", ec="#00aaff", lw=1.2, alpha=0.92),
        color="#ffffff",
        fontsize=9,
        family="monospace",
        fontweight="semibold"
    )
    annot.set_visible(False)

    def on_motion(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            if annot.get_visible():
                annot.set_visible(False)
                vline.set_visible(False)
                hline.set_visible(False)
                fig.canvas.draw_idle()
            return

        x = event.xdata
        y = event.ydata

        # Actualizar retícula
        vline.set_xdata([x, x])
        hline.set_ydata([y, y])
        vline.set_visible(True)
        hline.set_visible(True)

        # Generar texto de coordenadas
        if is_heatmap and get_data_func:
            matrix, wl_arr, height = get_data_func()
            y_pixel = int(np.clip(y, 0, height - 1))
            x_pixel = int(np.clip(np.argmin(np.abs(wl_arr - x)), 0, len(wl_arr) - 1))
            val = matrix[y_pixel, x_pixel]
            text = f"{x_name}: {x:.2f} {x_unit}\nY: {y_pixel} px\n{y_name}: {val:.1f} {y_unit}"
        else:
            text = f"{x_name}: {x:.2f} {x_unit}\n{y_name}: {y:.2f} {y_unit}"

        annot.xy = (x, y)
        annot.set_text(text)
        annot.set_visible(True)
        fig.canvas.draw_idle()

    def on_scroll(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        base_scale = 1.25
        scale_factor = 1 / base_scale if event.button == 'up' else base_scale

        cur_xlim = ax.get_xlim()
        cur_ylim = ax.get_ylim()
        xdata, ydata = event.xdata, event.ydata

        x_left = xdata - cur_xlim[0]
        x_right = cur_xlim[1] - xdata
        y_bottom = ydata - cur_ylim[0]
        y_top = cur_ylim[1] - ydata

        ax.set_xlim([xdata - x_left * scale_factor, xdata + x_right * scale_factor])
        ax.set_ylim([ydata - y_bottom * scale_factor, ydata + y_top * scale_factor])
        fig.canvas.draw_idle()

    def on_click(event):
        # Doble clic restaura el zoom inicial óptimo
        if event.dblclick and event.inaxes == ax:
            ax.set_xlim(orig_xlim)
            ax.set_ylim(orig_ylim)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect('motion_notify_event', on_motion)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('button_press_event', on_click)


def plot_spectra(data, figsize=(10, 6), max_lines=100):
    """
    Plot inteligente:
    - frame_height == 1 → líneas
    - frame_height > 1, num_frames == 1 → heatmap estático
    - frame_height > 1, num_frames > 1  → heatmap navegable (← →)
    """
    for group_name, sd in data.items():
        frame_height = sd.metadata.get("Frame Height", 1)
        num_frames = sd.metadata.get("Number of Frames", 1)

        if frame_height > 1:
            if num_frames > 1:
                _plot_navigable_heatmap(group_name, sd, figsize)
            else:
                _plot_heatmap(group_name, sd, figsize)
        else:
            _plot_lines(group_name, sd, figsize, max_lines)


def _plot_lines(name, sd, figsize, max_lines):
    fig, ax = plt.subplots(figsize=figsize)

    wl = sd.wl
    I = sd.I
    x_name, x_unit, y_name, y_unit = _get_axis_labels(sd)

    n_wl_cols = wl.shape[1] if wl.ndim > 1 else 1
    n_I_cols = I.shape[1] if I.ndim > 1 else 1

    if n_wl_cols == n_I_cols:
        n_plot = min(max_lines, n_I_cols)
        colors = plt.cm.viridis(np.linspace(0, 1, n_plot))

        for i in range(n_plot):
            x = wl[:, i] if wl.ndim > 1 else wl.flatten()
            y = I[:, i] if I.ndim > 1 else I
            ax.plot(x, y, color=colors[i], alpha=0.7, label=f"Spectrum {i+1}")

    elif n_I_cols > n_wl_cols:
        spectra_per_wl = n_I_cols // n_wl_cols
        sobrantes = n_I_cols % n_wl_cols
        wl = np.repeat(wl, spectra_per_wl, axis=1)

        if sobrantes > 0:
            print(f"  ⚠️  {n_I_cols} columnas I / {n_wl_cols} columnas wl "
                  f"= {n_I_cols / n_wl_cols:.2f}")
            print(f"      Descartando últimas {sobrantes} columnas de I.")
            I = I[:, :n_wl_cols * spectra_per_wl]
            n_I_cols = I.shape[1]

        colors = plt.cm.tab10(np.linspace(0, 1, n_wl_cols))

        for wl_idx in range(n_I_cols):
            x = wl[:, wl_idx] if wl.ndim > 1 else wl.flatten()
            color = colors[wl_idx % len(colors)]
            y = I[:, wl_idx] if I.ndim > 1 else I
            ax.plot(x, y, color=color, alpha=0.5, label=f"Spectrum {wl_idx+1}")

    if n_I_cols <= 20:
        ax.legend(fontsize=8)

    # Detección y fijación automática y precisa de los límites de ambos ejes
    x_lim, y_lim = _detect_data_limits(wl, I)

    ax.set_xlabel(f"{x_name} ({x_unit})")
    ax.set_ylabel(f"{y_name} ({y_unit})")
    ax.set_title(f"{name}  (Zoom: Rueda | Reset: Doble clic | Hover: Coordenadas)")
    ax.grid(True, linestyle=":", alpha=0.6)

    _attach_zoom_and_cursor(fig, ax, x_name, x_unit, y_name, y_unit, x_lim, y_lim, is_heatmap=False)

    plt.tight_layout()
    plt.show(block=True)


def _plot_heatmap(name, sd, figsize):
    """Heatmap estático para imagen espectral de 1 frame."""
    fig, ax = plt.subplots(figsize=figsize)

    wl = sd.wl.flatten()
    I = sd.I.squeeze()  # (height, width)
    x_name, x_unit, y_name, y_unit = _get_axis_labels(sd)

    height = I.shape[0]
    x_lim, y_lim = _detect_heatmap_limits(wl, height)

    im = ax.imshow(
        I,
        aspect='auto',
        origin='lower',
        extent=[x_lim[0], x_lim[1], y_lim[0], y_lim[1]],
        cmap='inferno',
        interpolation='nearest'
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"{y_name} ({y_unit})")

    ax.set_xlabel(f"{x_name} ({x_unit})")
    ax.set_ylabel("Pixel Y")
    ax.set_title(f"{name}  (Zoom: Rueda | Reset: Doble clic | Hover: Coordenadas)")

    def get_data():
        return I, wl, height

    _attach_zoom_and_cursor(fig, ax, x_name, x_unit, y_name, y_unit, x_lim, y_lim, is_heatmap=True, get_data_func=get_data)

    plt.tight_layout()
    plt.show(block=True)


def _plot_navigable_heatmap(name, sd, figsize):
    """
    Heatmap navegable con flechas para imagen espectral con repeticiones.
    
    I shape: (n_frames, height, width)
    
    Controles:
        ← →  : repetición anterior / siguiente
        Home : primera repetición
        End  : última repetición
        Rueda: zoom centrado en cursor
        Doble clic: restaurar zoom
    """
    wl = sd.wl.flatten()
    I = sd.I  # (n_frames, height, width)
    x_name, x_unit, y_name, y_unit = _get_axis_labels(sd)

    n_frames = I.shape[0]
    height = I.shape[1]
    x_lim, y_lim = _detect_heatmap_limits(wl, height)

    # Escala global para comparar repeticiones cuantitativamente
    vmin = float(np.nanmin(I))
    vmax = float(np.nanmax(I))

    state = {'idx': 0}

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(
        I[0],
        aspect='auto',
        origin='lower',
        extent=[x_lim[0], x_lim[1], y_lim[0], y_lim[1]],
        cmap='inferno',
        interpolation='nearest',
        vmin=vmin,
        vmax=vmax
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"{y_name} ({y_unit})")
    ax.set_xlabel(f"{x_name} ({x_unit})")
    ax.set_ylabel("Pixel Y")
    title = ax.set_title(f"{name} — Repetition 1/{n_frames} (← → | Zoom: Rueda | Hover)")

    def on_key(event):
        idx = state['idx']

        if event.key == 'right':
            idx = min(idx + 1, n_frames - 1)
        elif event.key == 'left':
            idx = max(idx - 1, 0)
        elif event.key == 'home':
            idx = 0
        elif event.key == 'end':
            idx = n_frames - 1
        else:
            return

        state['idx'] = idx
        im.set_data(I[idx])
        title.set_text(f"{name} — Repetition {idx + 1}/{n_frames} (← → | Zoom: Rueda | Hover)")
        fig.canvas.draw_idle()

    def get_data():
        return I[state['idx']], wl, height

    fig.canvas.mpl_connect('key_press_event', on_key)
    _attach_zoom_and_cursor(fig, ax, x_name, x_unit, y_name, y_unit, x_lim, y_lim, is_heatmap=True, get_data_func=get_data)

    plt.tight_layout()
    plt.show(block=True)