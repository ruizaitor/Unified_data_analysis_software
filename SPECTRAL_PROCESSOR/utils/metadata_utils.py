import os
import numpy as np


# Keys que SIEMPRE se guardan con append (una por archivo)
_PER_FILE_KEYS = {
    "Extended ISO Date and Time",
    "File Size [bytes]",
}

# Keys que se guardan con append SI hay mismatch
_APPEND_ON_MISMATCH_KEYS = {
    "Central Wavelength [nm]",
    "Range Wavelengths [nm]",
    "Wavelengths",
}

# Keys con tolerancia: solo avisa si diferencia > umbral, guarda el primero
_TOLERANCE_KEYS = {
    "Resolution [nm/pixel]": 0.01,  # Solo avisa si cambia más de 0.01
}


def _values_equal(a, b) -> bool:
    """
    Compara dos valores de metadata de forma segura.
    Maneja numpy arrays, None, escalares, etc.
    """
    try:
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(a, b)
        return a == b
    except Exception:
        return False


def consolidate_metadata(
    metadata_list: list[dict],
    filenames: list[str]
) -> dict:
    """
    Toma metadatos de N archivos del mismo grupo.
    Devuelve UN solo dict consolidado.
    
    Comportamiento por key:
      - _PER_FILE_KEYS:            siempre append
      - _APPEND_ON_MISMATCH_KEYS:  append si hay diferencias
      - _TOLERANCE_KEYS:           guarda primero, avisa solo si diff > umbral
      - Resto:                     guarda primero, avisa si hay mismatch
    """
    if not metadata_list:
        return {}

    base = metadata_list[0]
    base_name = os.path.basename(filenames[0])
    consolidated = {}

    all_keys = set()
    for m in metadata_list:
        all_keys.update(m.keys())

    for key in sorted(all_keys):
        # 1. Siempre append
        if key in _PER_FILE_KEYS:
            consolidated[key] = [m.get(key) for m in metadata_list]
            continue

        base_val = base.get(key)

        # 2. Append si hay mismatch
        if key in _APPEND_ON_MISMATCH_KEYS:
            all_values = [m.get(key) for m in metadata_list]
            has_mismatch = any(
                not _values_equal(v, base_val) for v in all_values[1:]
            )
            if has_mismatch:
                consolidated[key] = all_values  # Guarda todos
            else:
                consolidated[key] = base_val    # Todos iguales, guarda uno
            continue

        # 3. Tolerancia numérica
        if key in _TOLERANCE_KEYS:
            tolerance = _TOLERANCE_KEYS[key]
            consolidated[key] = base_val  # Siempre guarda el primero

            for i, meta in enumerate(metadata_list[1:], 1):
                current_val = meta.get(key)
                if current_val is not None and base_val is not None:
                    diff = abs(float(current_val) - float(base_val))
                    if diff > tolerance:
                        fname = os.path.basename(filenames[i])
                        print(f"  ⚠️  '{key}' varía más de {tolerance}:")
                        print(f"    {base_name}: {base_val}")
                        print(f"    {fname}:    {current_val}")
            continue

        # 4. Resto: guarda primero, avisa si hay mismatch
        consolidated[key] = base_val

        for i, meta in enumerate(metadata_list[1:], 1):
            current_val = meta.get(key)
            if not _values_equal(current_val, base_val):
                fname = os.path.basename(filenames[i])
                print(f"  ⚠️  Metadata mismatch en grupo:")
                print(f"    Key:  '{key}'")
                print(f"    {base_name}: {base_val}")
                print(f"    {fname}:    {current_val}")
                break  # Solo avisa una vez por key

    return consolidated