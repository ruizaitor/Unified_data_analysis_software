import os
import re
from collections import defaultdict

# Re-exportar sort_filepaths desde file_sorter para mantener compatibilidad
from .file_sorter import sort_filepaths

def classify_files(directory: str) -> dict:
    """
    Clasifica archivos en dos capas:
      Capa 1: extensión (.spe, .xlsx, .txt)
      Capa 2: nombre base (todo antes de _número final)

    Input:  "/path/to/directory"
    Output: {
        '.spe': {
            'W_lamp': ['W_lamp_0.spe', 'W_lamp_1.spe'],
            'Dark':   ['Dark_0.spe']
        },
        '.xlsx': { ... }
    }
    """
    classified = defaultdict(lambda: defaultdict(list))

    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)

        if not os.path.isfile(filepath):
            continue

        # Capa 1: extensión
        name, ext = os.path.splitext(filename)
        ext = ext.upper() # Normaliza a mayúsculas
        if not ext:
            continue

        # Capa 2: nombre base (quitar sufijo numérico)
        base_name = extract_base_name(name)

        classified[ext][base_name].append(filepath)

    return dict(classified)

def classify_spectral_data(num_frames=1, num_files=1,
                           frame_height=1,
                           is_chronogram=False, n_repetitions=1):
    """
    Clasifica el tipo de dato espectral según sus dimensiones.
    
    frame_height > 1  → imagen espectral (heatmap)
    frame_height == 1 → espectro (líneas)
    num_frames > 1    → repeticiones de la medida
    """
    is_spectral_image = frame_height > 1
    has_multiple_frames = num_frames > 1
    has_multiple_files = num_files > 1

    # ── Espectro simple ──
    if not is_spectral_image and not has_multiple_frames and not has_multiple_files:
        return {
            "plot_type": "single",
            "dimensions": ["λ", "I"],
            "shared_wl": True,
            "n_repetitions": 1,
            "n_timepoints": 1,
            "num_files": num_files,
        }

    # ── Varios archivos, 1 frame cada uno ──
    if not is_spectral_image and not has_multiple_frames and has_multiple_files:
        return {
            "plot_type": "overlay",
            "dimensions": ["λ", "I", "File"],
            "shared_wl": False,
            "n_repetitions": num_files,
            "n_timepoints": 1,
            "num_files": num_files,
        }

    # ── Múltiples frames, sin imagen ──
    if not is_spectral_image and has_multiple_frames:
        if is_chronogram:
            if num_frames % n_repetitions != 0:
                print(f"\n  ⚠️  AVISO: {n_repetitions} repeticiones no es "
                      f"divisor de {num_frames} frames totales.")
                print(f"      Se descartarán los últimos "
                      f"{num_frames % n_repetitions} frames.\n")

            n_timepoints = num_frames // n_repetitions
            return {
                "plot_type": "chronogram",
                "dimensions": ["λ", "I", "Time", "Repetition"],
                "shared_wl": True,
                "n_repetitions": n_repetitions,
                "n_timepoints": n_timepoints,
                "total_frames": num_frames * num_files,
                "discarded_frames": num_frames % n_repetitions,
                "num_files": num_files,
            }
        else:
            return {
                "plot_type": "repetitions",
                "dimensions": ["λ", "I", "Repetition"],
                "shared_wl": True,
                "n_repetitions": num_frames * num_files,
                "n_timepoints": 1,
                "total_frames": num_frames * num_files,
                "num_files": num_files,
            }

    # ── Imagen espectral, 1 frame ──
    if is_spectral_image and not has_multiple_frames:
        return {
            "plot_type": "spectral_image",
            "dimensions": ["λ", "I", "Y"],
            "shared_wl": True,
            "n_repetitions": 1,
            "n_timepoints": 1,
            "num_files": num_files,
        }

    # ── Imagen espectral + múltiples frames (repeticiones de la imagen) ──
    else:
        return {
            "plot_type": "spectral_image_repetitions",
            "dimensions": ["λ", "I", "Y", "Repetition"],
            "shared_wl": True,
            "n_repetitions": num_frames,
            "n_timepoints": 1,
            "total_frames": num_frames * num_files,
            "num_files": num_files,
        }

def extract_base_name(name: str) -> str:
    """
    Extrae el nombre base antes del último _número.

    Ejemplos:
        'W_lamp_0'       → 'W_lamp'
        'W_lamp_12'      → 'W_lamp'
        'Dark_003'       → 'Dark'
        'CdSe_temp25_01' → 'CdSe_temp25'
        'Background'     → 'Background'
    """
    match = re.match(r'^(.+?)([_\-\.\s]?\d+)+$', name)
    if match:
        return match.group(1)
    return name
