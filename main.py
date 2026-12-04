"""
Punto de entrada principal para el procesamiento e indexación espectral.

Uso:
    python main.py [ruta_al_directorio] [opciones]

Ejemplos:
    python main.py dataFiles
    python main.py --data-dir "C:/Experimentos/Sesion_01" --no-plot
    python main.py "C:/Experimentos/Sesion_01" --reindex
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

# Asegurar importación de módulos internos
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSOR_DIR = os.path.join(ROOT_DIR, "SPECTRAL_PROCESSOR")

if PROCESSOR_DIR not in sys.path:
    sys.path.insert(0, PROCESSOR_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from spectral.catalog import SpectralCatalogIndexer
from spectral.query import SpectralQuery
from SPECTRAL_PROCESSOR.main import process_directory
from SPECTRAL_PROCESSOR.utils.plot import plot_spectra


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plataforma Espectroscópica Óptica v1: Ingesta canónica (Parquet/Zarr + DuckDB), "
            "procesamiento de grupos."
        )
    )
    parser.add_argument(
        "data_dir",
        nargs="?",
        default=None,
        help="Ruta al directorio de datos espectrales (.SPE, .XLSX, .XLS). Por defecto: dataFiles",
    )
    parser.add_argument(
        "-d",
        "--data-dir",
        dest="data_dir_flag",
        default=None,
        help="Ruta al directorio de datos a analizar (alternativa al argumento posicional).",
    )
    parser.add_argument(
        "-s",
        "--storage-dir",
        dest="storage_dir",
        default=".spectral_store",
        help="Directorio del almacén canónico Parquet/Zarr y catálogo DuckDB (default: .spectral_store).",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Forzar reindexación SHA-256 completa del directorio de datos en el catálogo DuckDB.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="No abrir ventanas emergentes de Matplotlib (modo headless / scripts).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_target = args.data_dir_flag or args.data_dir
    if raw_target:
        target_dir = os.path.expanduser(raw_target)
    else:
        target_dir = os.path.join(ROOT_DIR, "dataFiles")

    if not os.path.isdir(target_dir):
        print(f"Error: El directorio '{target_dir}' no existe.")
        sys.exit(1)

    resolved_target = str(Path(target_dir).resolve())
    print(f"Procesando directorio: {resolved_target}")

    indexer = SpectralCatalogIndexer(storage_dir=args.storage_dir)
    if not indexer.repository.list_all_metadata() or args.reindex:
        indexer.index_directory(resolved_target, force=args.reindex, recursive=True)
    elif not Path(indexer.catalog_path).is_file():
        indexer.rebuild_catalog()
    catalog = SpectralQuery(indexer).to_dataframe()
    total_groups = int(catalog["group_id"].nunique()) if not catalog.empty else 0
    instruments = (
        sorted(catalog["instrument_type"].dropna().astype(str).unique())
        if not catalog.empty
        else []
    )

    print("\n" + "=" * 50)
    print("CATÁLOGO CANÓNICO (DuckDB + Parquet/Zarr)")
    print("=" * 50)
    print(f"  Carpeta origen : {resolved_target}")
    print(f"  Almacén activo : {indexer.storage_dir}")
    print(f"  Total espectros: {len(catalog)} ({total_groups} grupos)")
    if instruments:
        print(f"  Instrumentos   : {', '.join(instruments)}")

    # Flujo clásico de resumen por consola y visualización opcional
    results = process_directory(resolved_target)

    print("\n" + "=" * 50)
    print("RESUMEN DE DATOS PROCESADOS")
    print("=" * 50)

    for ext, groups in results.items():
        if not args.no_plot:
            plot_spectra(groups)

        for name, sd in groups.items():
            print(f"\n[{ext}] Grupo: {name}")
            print(
                f"  Espectros/Dimensiones: {sd.I.shape if sd.I is not None else 'Vacío'}"
            )
            print(
                f"  Archivos asociados ({len(sd.filenames)}): {', '.join(sd.filenames)}"
            )
            print("  Metadatos destacados:")
            meta = sd.metadata
            for key in [
                "Source Format",
                "Frame Width",
                "Frame Height",
                "Number of Frames",
                "Central Wavelength [nm]",
                "Resolution [nm/pixel]",
            ]:
                if key in meta:
                    print(f"    - {key}: {meta[key]}")


if __name__ == "__main__":
    main()
