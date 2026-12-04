import sys
import os

# Configuración de rutas para importar módulos locales sin importar el CWD
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils.file_classifier import classify_files
from utils.file_sorter import sort_filepaths
from parsers.spe_parser import SpeParser
from parsers.xlsx_parser import XLSXParser
from utils.plot import plot_spectra

# TODOS LOS PARSERS EN MAYÚSCULAS
PARSERS = {
    '.SPE': SpeParser(),
    '.XLSX': XLSXParser(),
}
PARSERS = {k.upper(): v for k, v in PARSERS.items()}

def process_directory(directory: str, rever: bool = False) -> dict:
    """
    Input:  path al directorio y boleano para invertir orden de archivos (opcional)
    Output: {
        '.SPE': {
            'W_lamp': SpectralData(wl, I, metadata),
            'D_lamp': SpectralData(wl, I, metadata),
        }
    }
    
    results['.SPE']['W_lamp'].wl          → np.array 2D
    results['.SPE']['W_lamp'].I           → np.array 2D
    results['.SPE']['W_lamp'].metadata    → dict
    results['.SPE']['W_lamp'].filenames   → list
    """
    # 1. Clasificar
    classified = classify_files(directory)

    

    # 2. Parsear
    data = {}

    for ext, groups in classified.items():
        ext = ext.upper()
        parser = PARSERS.get(ext)
        if parser is None:
            print(f"\n  No hay parser para '{ext}', saltando.")
            continue

        data[ext] = {}
        for group_name, filepaths in groups.items():
            sorted_paths = sort_filepaths(filepaths, reverse=rever)
            print(f"\n   {ext}/{group_name} ({len(filepaths)} archivos)")
            data[ext][group_name] = parser.parse_group(sorted_paths)
            for i in sorted_paths:
                print(f"    {os.path.basename(i)}")

    return data


if __name__ == "__main__":
    if len(sys.argv) > 1:
        directory = sys.argv[1]
    else:
        default_dir = os.path.join(ROOT_DIR, "dataFiles")
        directory = default_dir if os.path.exists(default_dir) else "."

    print(f"Directorio de procesamiento: {directory}")
    results = process_directory(directory)

    # Resumen
    print("\n" + "=" * 50)
    for ext, groups in results.items():
        plot_spectra(results[ext])
        for name, sd in groups.items():
            print(f"  {ext}/{name}: {sd}")
            print("=" * 50)
            print('='*25)
            print('Name:', name)
            print('='*25)
            meta = results[ext][name].metadata
            for key, value in meta.items():
                print(f"{key}: {value}")
    
        