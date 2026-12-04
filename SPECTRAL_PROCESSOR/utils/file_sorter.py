import os
import re


def sort_filepaths(filepaths: list, reverse: bool = False) -> list:
    """
    Ordena una lista de rutas de archivo:
      1. Por número final del nombre base (ej: W_lamp_0, W_lamp_1, ...)
      2. Si no hay sufijo numérico, por fecha de creación (ctime)
    Invierte el orden si reverse=True.
    """
    def sort_key(fp):
        name = os.path.splitext(os.path.basename(fp))[0]
        match = re.search(r'(\d+)$', name)
        if match:
            return (0, int(match.group(1)))        # Prioridad 0: tiene número
        else:
            return (1, os.path.getctime(fp))       # Prioridad 1: fecha creación
        
    if reverse:
        print("\n  Invertiendo orden de archivos...")
    return sorted(filepaths, key=sort_key, reverse=reverse)
