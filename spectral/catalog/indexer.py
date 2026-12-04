"""
Indexador incremental idempotente y constructor del catálogo derivado en DuckDB (`spectral/catalog/indexer.py`).

Cumple las reglas de seguridad de datos de `docs/architecture.md` y `docs/agents.md`:
1. La fuente de verdad son los ficheros Apache Parquet (`spectra_1d.parquet`, `axes.parquet`)
   y Zarr (`hypercubes.zarr`, `zarr_metadata.parquet`).
2. El catálogo DuckDB (`catalog.duckdb`) es un índice relacional derivado 100% reconstruible
   en cualquier momento mediante `rebuild_catalog()` escaneando el almacenamiento.
3. La ingesta desde directorios crudos verifica el hash SHA-256 (`checksum`) de cada fichero
   para evitar reprocesar archivos ya almacenados (a menos que `force=True`) y jamás modifica
   los archivos crudos originales.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from spectral.models.canonical_metadata import (
    compute_checksum,
    extract_replicate_suffix,
    extract_sample_base_name,
)
from spectral.parsers.spe_parser import CanonicalSpeParser
from spectral.parsers.xlsx_parser import CanonicalXLSXParser
from spectral.storage.axis_store import AXIS_PARQUET_SCHEMA
from spectral.storage.parquet_store import SPECTRA_1D_PARQUET_SCHEMA
from spectral.storage.repository import CanonicalSpectralRecord, SpectralStorageRepository
from spectral.storage.zarr_store import ZARR_METADATA_PARQUET_SCHEMA


def _ensure_empty_parquet_if_missing(parquet_path: Path, schema: pa.Schema) -> None:
    """
    Garantiza que exista un fichero Parquet válido con el esquema canónico aunque aún
    no se hayan insertado registros de esa modalidad (ej. solo 1D o solo 2D/3D).
    """
    if parquet_path.is_file():
        return
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    empty_arrays = [pa.array([], type=field.type) for field in schema]
    empty_table = pa.Table.from_arrays(empty_arrays, schema=schema)
    pq.write_table(empty_table, parquet_path, compression="snappy")


class SpectralCatalogIndexer:
    """
    Indexador incremental por SHA-256 y gestor del catálogo derivado en DuckDB.

    Coordina:
    - Ingesta idempotente de archivos ópticos (`.SPE`, `.XLSX`, `.XLS`) hacia `SpectralStorageRepository`.
    - Reconstrucción íntegra de `catalog.duckdb` desde `spectra_1d.parquet`, `zarr_metadata.parquet` y `axes.parquet`.
    - Creación de las vistas canónicas `v_spectra_catalog`, `axes` y `v_ml_conditions`.
    """

    def __init__(
        self,
        storage_dir: Union[str, Path],
        catalog_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.storage_dir = Path(storage_dir).resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.repository = SpectralStorageRepository(self.storage_dir)

        if catalog_path is None:
            self.catalog_path: Union[Path, str] = self.storage_dir / "catalog.duckdb"
        elif str(catalog_path) == ":memory:":
            self.catalog_path = ":memory:"
        else:
            self.catalog_path = Path(catalog_path).resolve()

        self._spe_parser = CanonicalSpeParser()
        self._xlsx_parser = CanonicalXLSXParser()

    @property
    def is_in_memory(self) -> bool:
        return str(self.catalog_path) == ":memory:"

    def get_existing_checksums(self) -> Set[str]:
        """
        Devuelve el conjunto de hashes SHA-256 (`checksum`) de archivos ya persistidos
        en la fuente de verdad Parquet/Zarr.
        """
        metas = self.repository.list_all_metadata()
        return {m.checksum for m in metas}

    def ensure_storage_parquet_files(self) -> Tuple[Path, Path, Path]:
        """
        Asegura que los tres ficheros Parquet fuente de verdad existan en `storage_dir`
        con sus esquemas canónicos exactos.
        """
        spectra_1d_path = self.repository.parquet_store.parquet_path
        zarr_meta_path = self.repository.zarr_store.meta_parquet_path
        axes_path = self.repository.axis_store.parquet_path

        _ensure_empty_parquet_if_missing(spectra_1d_path, SPECTRA_1D_PARQUET_SCHEMA)
        _ensure_empty_parquet_if_missing(zarr_meta_path, ZARR_METADATA_PARQUET_SCHEMA)
        _ensure_empty_parquet_if_missing(axes_path, AXIS_PARQUET_SCHEMA)

        return spectra_1d_path, zarr_meta_path, axes_path

    def rebuild_catalog(
        self,
        connection: Optional[duckdb.DuckDBPyConnection] = None,
    ) -> duckdb.DuckDBPyConnection:
        """
        Construye o reconstruye desde cero el catálogo DuckDB leyendo directamente
        los ficheros Parquet/Zarr fuente de verdad (`spectra_1d.parquet`, `zarr_metadata.parquet`, `axes.parquet`).

        Expone:
        - `axes`: tabla deduplicada de ejes espectrales calibrados (`axis_id`).
        - `v_spectra_catalog`: vista unificada 1D (Parquet) + 2D/3D (Zarr) con todos los campos
          de `CanonicalMetadata` y `OpticalParams`.
        - `v_ml_conditions`: vista/tabla precalculada de condiciones físicas numéricas y máscaras
          de presencia (`1.0` presente, `0.0` `None`) lista para `SpectralDataset` sin overhead de Pydantic.
        """
        spectra_1d_path, zarr_meta_path, axes_path = self.ensure_storage_parquet_files()

        own_conn = connection is None
        if own_conn:
            if not self.is_in_memory:
                cat_file = Path(self.catalog_path)
                cat_file.parent.mkdir(parents=True, exist_ok=True)
                conn = duckdb.connect(str(cat_file))
            else:
                conn = duckdb.connect(":memory:")
        else:
            conn = connection

        assert conn is not None

        try:
            # 1. Tabla de ejes deduplicados desde axes.parquet (parametrizado / ruta segura)
            s1d_posix = spectra_1d_path.resolve().as_posix().replace("'", "''")
            zarr_posix = zarr_meta_path.resolve().as_posix().replace("'", "''")
            axes_posix = axes_path.resolve().as_posix().replace("'", "''")

            conn.execute("DROP VIEW IF EXISTS v_ml_conditions;")
            conn.execute("DROP TABLE IF EXISTS ml_conditions;")
            conn.execute("DROP VIEW IF EXISTS v_spectra_catalog;")
            conn.execute("DROP TABLE IF EXISTS spectra_catalog;")
            conn.execute("DROP TABLE IF EXISTS axes;")

            conn.execute(
                f"""
                CREATE TABLE axes AS
                SELECT
                    axis_id,
                    axis_type,
                    axis_unit,
                    axis_points,
                    axis_min,
                    axis_max,
                    axis_resolution,
                    is_uniform,
                    values
                FROM read_parquet('{axes_posix}');
                """
            )

            # 2. Tabla materializada de catálogo unificado (sin vectores pesados de intensidades)
            conn.execute(
                f"""
                CREATE TABLE spectra_catalog AS
                WITH unified_raw AS (
                    SELECT
                        spectrum_id,
                        group_id,
                        sample_name,
                        replicate_index,
                        sample_type,
                        instrument_type,
                        integration_time_s,
                        accumulations,
                        grating_l_mm,
                        central_wavelength_nm,
                        analog_gain,
                        em_gain,
                        detector_temp_c,
                        slit_width_um,
                        laser_wavelength_nm,
                        background_correction,
                        detector_name,
                        axis_id,
                        axis_type,
                        axis_unit,
                        intensity_unit,
                        axis_min,
                        axis_max,
                        axis_points,
                        axis_resolution,
                        frame_width,
                        frame_height,
                        num_frames,
                        data_classification,
                        source_file,
                        acquisition_time_iso,
                        TRY_CAST(acquisition_time_iso AS TIMESTAMPTZ) AS acquisition_time,
                        checksum,
                        blank_ref,
                        schema_version,
                        parser_version,
                        intensity_dtype,
                        'parquet' AS storage_target,
                        CAST(NULL AS VARCHAR) AS zarr_subpath,
                        canonical_metadata_json
                    FROM read_parquet('{s1d_posix}')
                    UNION ALL
                    SELECT
                        spectrum_id,
                        group_id,
                        sample_name,
                        replicate_index,
                        sample_type,
                        instrument_type,
                        integration_time_s,
                        accumulations,
                        grating_l_mm,
                        central_wavelength_nm,
                        analog_gain,
                        em_gain,
                        detector_temp_c,
                        slit_width_um,
                        laser_wavelength_nm,
                        background_correction,
                        detector_name,
                        axis_id,
                        axis_type,
                        axis_unit,
                        intensity_unit,
                        axis_min,
                        axis_max,
                        axis_points,
                        axis_resolution,
                        frame_width,
                        frame_height,
                        num_frames,
                        data_classification,
                        source_file,
                        acquisition_time_iso,
                        TRY_CAST(acquisition_time_iso AS TIMESTAMPTZ) AS acquisition_time,
                        checksum,
                        blank_ref,
                        schema_version,
                        parser_version,
                        intensity_dtype,
                        'zarr' AS storage_target,
                        zarr_subpath,
                        canonical_metadata_json
                    FROM read_parquet('{zarr_posix}')
                )
                SELECT
                    u.*,
                    COALESCE(a.is_uniform, FALSE) AS axis_is_uniform
                FROM unified_raw u
                LEFT JOIN axes a ON u.axis_id = a.axis_id
                ORDER BY u.group_id ASC, u.replicate_index ASC, u.spectrum_id ASC;
                """
            )

            # 3. Vista pública canónica v_spectra_catalog
            conn.execute(
                """
                CREATE VIEW v_spectra_catalog AS
                SELECT * FROM spectra_catalog;
                """
            )

            # 4. Tabla y vista precalculada de condiciones numéricas para ML (v_ml_conditions)
            conn.execute(
                """
                CREATE TABLE ml_conditions AS
                SELECT
                    spectrum_id,
                    group_id,
                    sample_name,
                    replicate_index,
                    sample_type,
                    instrument_type,
                    storage_target,
                    axis_id,
                    axis_min,
                    axis_max,
                    axis_points,
                    frame_width,
                    frame_height,
                    num_frames,
                    CAST(integration_time_s AS DOUBLE) AS integration_time_s,
                    CASE WHEN integration_time_s IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_integration_time_s,
                    CAST(accumulations AS DOUBLE) AS accumulations,
                    CASE WHEN accumulations IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_accumulations,
                    CAST(grating_l_mm AS DOUBLE) AS grating_l_mm,
                    CASE WHEN grating_l_mm IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_grating_l_mm,
                    CAST(central_wavelength_nm AS DOUBLE) AS central_wavelength_nm,
                    CASE WHEN central_wavelength_nm IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_central_wavelength_nm,
                    CAST(em_gain AS DOUBLE) AS em_gain,
                    CASE WHEN em_gain IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_em_gain,
                    CAST(detector_temp_c AS DOUBLE) AS detector_temp_c,
                    CASE WHEN detector_temp_c IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_detector_temp_c,
                    CAST(slit_width_um AS DOUBLE) AS slit_width_um,
                    CASE WHEN slit_width_um IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_slit_width_um,
                    CAST(laser_wavelength_nm AS DOUBLE) AS laser_wavelength_nm,
                    CASE WHEN laser_wavelength_nm IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_laser_wavelength_nm,
                    TRY_CAST(analog_gain AS DOUBLE) AS analog_gain_numeric,
                    CASE WHEN TRY_CAST(analog_gain AS DOUBLE) IS NOT NULL THEN 1.0 ELSE 0.0 END AS mask_analog_gain
                FROM spectra_catalog
                ORDER BY group_id ASC, replicate_index ASC, spectrum_id ASC;
                """
            )

            conn.execute(
                """
                CREATE VIEW v_ml_conditions AS
                SELECT * FROM ml_conditions;
                """
            )

            if own_conn and not self.is_in_memory:
                conn.close()
            return conn
        except Exception:
            if own_conn and not self.is_in_memory:
                conn.close()
            raise

    def index_directory(
        self,
        input_dir: Union[str, Path],
        *,
        force: bool = False,
        recursive: bool = True,
    ) -> Dict[str, Any]:
        """
        Escanea `input_dir`, ingesta los archivos ópticos (`.SPE`, `.XLSX`, `.XLS`) en
        `SpectralStorageRepository` de forma idempotente verificando el SHA-256 (`checksum`),
        y actualiza/reconstruye el catálogo DuckDB.

        Parámetros:
            input_dir: Directorio de entrada con archivos crudos inmutables (ej. `dataFiles/`).
            force: Si es `True`, reprocesa incluso los archivos cuyo SHA-256 ya esté almacenado.
            recursive: Si es `True`, busca recursivamente en subdirectorios.

        Devuelve:
            Diccionario resumen con conteos de archivos procesados, omitidos por idempotencia,
            registros almacenados, total en el catálogo y lista de errores si algún fichero está corrupto.
        """
        src_dir = Path(input_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Directorio de entrada no encontrado: {src_dir}")

        pattern_iter = src_dir.rglob("*") if recursive else src_dir.glob("*")
        candidate_files = sorted(
            [
                p
                for p in pattern_iter
                if p.is_file()
                and p.suffix.upper() in (".SPE", ".XLSX", ".XLS")
                and not p.name.startswith("~$")
            ],
            key=lambda p: (p.parent.as_posix(), p.name.lower()),
        )

        # Detectar grupos multi-archivo .SPE que comparten nombre base en la misma carpeta
        spe_groups: Dict[Tuple[str, str], List[Path]] = defaultdict(list)
        for p in candidate_files:
            if p.suffix.upper() == ".SPE":
                base_name = extract_sample_base_name(p)
                spe_groups[(p.parent.as_posix(), base_name)].append(p)

        existing_checksums = self.get_existing_checksums()
        ingested_files: List[str] = []
        skipped_files: List[str] = []
        errors: List[Dict[str, str]] = []
        batch_records: List[CanonicalSpectralRecord] = []

        for file_path in candidate_files:
            try:
                file_checksum = compute_checksum(file_path)
                if not force and file_checksum in existing_checksums:
                    skipped_files.append(file_path.name)
                    continue

                ext = file_path.suffix.upper()
                if ext == ".SPE":
                    base_name = extract_sample_base_name(file_path)
                    group_files = spe_groups[(file_path.parent.as_posix(), base_name)]
                    is_multi_file = len(group_files) > 1
                    rep_idx = extract_replicate_suffix(file_path, default=0)
                    recs = self._spe_parser.parse_records(
                        file_path,
                        group_id=base_name,
                        replicate_index=rep_idx if is_multi_file else None,
                        data_classification="overlay" if is_multi_file else None,
                    )
                else:
                    recs = self._xlsx_parser.parse_records(file_path)

                batch_records.extend(recs)
                existing_checksums.add(file_checksum)
                ingested_files.append(file_path.name)
            except Exception as exc:
                errors.append({"file": file_path.name, "error": str(exc)})

        if batch_records:
            self.repository.store_records(batch_records)

        if not self.is_in_memory:
            self.rebuild_catalog()

        total_records = len(self.repository.list_all_metadata())
        return {
            "ingested_files": len(ingested_files),
            "skipped_files": len(skipped_files),
            "ingested_file_names": ingested_files,
            "skipped_file_names": skipped_files,
            "ingested_records": len(batch_records),
            "total_catalog_records": total_records,
            "errors": errors,
        }

    # Alias semántico para compatibilidad con distintos llamadores
    ingest_directory = index_directory
    scan_directory = index_directory
