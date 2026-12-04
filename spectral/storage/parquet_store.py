"""
Almacén en Apache Parquet para espectros 1D y series de réplicas (`spectral/storage/parquet_store.py`).

Cada fila en `spectra_1d.parquet` representa un único espectro (`spectrum_id` único) con sus
intensidades 1D, referencia al eje compartido (`axis_id`), columnas aplanadas para filtrado
columnar rápido en DuckDB y el JSON completo de `CanonicalMetadata` para reconstrucción exacta.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from spectral.models.canonical_metadata import CanonicalMetadata, OpticalParams

SPECTRA_1D_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("spectrum_id", pa.string(), nullable=False),
        pa.field("group_id", pa.string(), nullable=False),
        pa.field("sample_name", pa.string(), nullable=False),
        pa.field("replicate_index", pa.int64(), nullable=False),
        pa.field("sample_type", pa.string(), nullable=False),
        pa.field("instrument_type", pa.string(), nullable=False),
        # Parámetros físicos ópticos aplanados (nullable para campos ausentes)
        pa.field("integration_time_s", pa.float64(), nullable=True),
        pa.field("accumulations", pa.int64(), nullable=True),
        pa.field("grating_l_mm", pa.float64(), nullable=True),
        pa.field("central_wavelength_nm", pa.float64(), nullable=True),
        pa.field("analog_gain", pa.string(), nullable=True),
        pa.field("em_gain", pa.int64(), nullable=True),
        pa.field("detector_temp_c", pa.float64(), nullable=True),
        pa.field("slit_width_um", pa.float64(), nullable=True),
        pa.field("laser_wavelength_nm", pa.float64(), nullable=True),
        pa.field("background_correction", pa.bool_(), nullable=True),
        pa.field("detector_name", pa.string(), nullable=True),
        # Eje y dimensiones
        pa.field("axis_id", pa.string(), nullable=False),
        pa.field("axis_type", pa.string(), nullable=False),
        pa.field("axis_unit", pa.string(), nullable=False),
        pa.field("intensity_unit", pa.string(), nullable=False),
        pa.field("axis_min", pa.float64(), nullable=False),
        pa.field("axis_max", pa.float64(), nullable=False),
        pa.field("axis_points", pa.int64(), nullable=False),
        pa.field("axis_resolution", pa.float64(), nullable=True),
        pa.field("frame_width", pa.int64(), nullable=False),
        pa.field("frame_height", pa.int64(), nullable=False),
        pa.field("num_frames", pa.int64(), nullable=False),
        pa.field("data_classification", pa.string(), nullable=False),
        # Trazabilidad y reconstrucción canónica
        pa.field("source_file", pa.string(), nullable=False),
        pa.field("acquisition_time_iso", pa.string(), nullable=True),
        pa.field("checksum", pa.string(), nullable=False),
        pa.field("blank_ref", pa.string(), nullable=True),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("parser_version", pa.string(), nullable=False),
        pa.field("intensity_dtype", pa.string(), nullable=False),
        pa.field("instrument_params_json", pa.string(), nullable=False),
        pa.field("extra_json", pa.string(), nullable=False),
        pa.field("canonical_metadata_json", pa.string(), nullable=False),
        # Vector de intensidades 1D
        pa.field("intensities", pa.list_(pa.float64()), nullable=False),
    ]
)


@dataclass(frozen=True)
class StoredSpectrum1D:
    """Registro 1D reconstruido desde Parquet."""

    metadata: CanonicalMetadata
    intensities: np.ndarray


class ParquetSpectrumStore:
    """
    Escritor/lector idempotente en Apache Parquet (`spectra_1d.parquet`) para espectros 1D y réplicas.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if p.suffix.lower() == ".parquet":
            self.parquet_path = p
        else:
            self.parquet_path = p / "spectra_1d.parquet"
        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self._rows_by_id: Dict[str, Dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        self._rows_by_id.clear()
        if not self.parquet_path.is_file():
            return
        table = pq.read_table(self.parquet_path, memory_map=True)
        for row in table.to_pylist():
            sid = str(row["spectrum_id"])
            self._rows_by_id[sid] = row

    def _flush(self) -> None:
        ordered = [
            self._rows_by_id[k]
            for k in sorted(
                self._rows_by_id.keys(),
                key=lambda s: (
                    self._rows_by_id[s]["group_id"],
                    int(self._rows_by_id[s]["replicate_index"]),
                    s,
                ),
            )
        ]
        columns: Dict[str, List[Any]] = {field.name: [] for field in SPECTRA_1D_PARQUET_SCHEMA}
        for row in ordered:
            for col_name in columns:
                columns[col_name].append(row[col_name])

        arrays = [
            pa.array(columns[field.name], type=field.type)
            for field in SPECTRA_1D_PARQUET_SCHEMA
        ]
        table = pa.Table.from_arrays(arrays, schema=SPECTRA_1D_PARQUET_SCHEMA)
        pq.write_table(table, self.parquet_path, compression="snappy")

    @staticmethod
    def _build_row(metadata: CanonicalMetadata, intensities: np.ndarray) -> Dict[str, Any]:
        if metadata.frame_height > 1:
            raise ValueError(
                f"ParquetSpectrumStore solo admite espectros 1D (frame_height == 1); "
                f"recibido frame_height={metadata.frame_height} para {metadata.spectrum_id}."
            )
        arr = np.asarray(intensities)
        if arr.ndim != 1:
            raise ValueError(
                f"Las intensidades en ParquetSpectrumStore deben ser 1D, recibido shape={arr.shape}."
            )
        if arr.size != metadata.axis_points:
            raise ValueError(
                f"Longitud de intensidades ({arr.size}) no coincide con axis_points ({metadata.axis_points})."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("El vector de intensidades contiene valores no finitos (NaN o Inf).")

        params = metadata.instrument_params
        is_opt = isinstance(params, OpticalParams)

        return {
            "spectrum_id": metadata.spectrum_id,
            "group_id": metadata.group_id,
            "sample_name": metadata.sample_name,
            "replicate_index": int(metadata.replicate_index),
            "sample_type": metadata.sample_type,
            "instrument_type": metadata.instrument_type,
            "integration_time_s": params.integration_time_s if is_opt else None,
            "accumulations": params.accumulations if is_opt else None,
            "grating_l_mm": params.grating_l_mm if is_opt else None,
            "central_wavelength_nm": params.central_wavelength_nm if is_opt else None,
            "analog_gain": params.analog_gain if is_opt else None,
            "em_gain": params.em_gain if is_opt else None,
            "detector_temp_c": params.detector_temp_c if is_opt else None,
            "slit_width_um": params.slit_width_um if is_opt else None,
            "laser_wavelength_nm": params.laser_wavelength_nm if is_opt else None,
            "background_correction": params.background_correction if is_opt else None,
            "detector_name": params.detector_name if is_opt else None,
            "axis_id": metadata.axis_id,
            "axis_type": metadata.axis_type,
            "axis_unit": metadata.axis_unit,
            "intensity_unit": metadata.intensity_unit,
            "axis_min": float(metadata.axis_min),
            "axis_max": float(metadata.axis_max),
            "axis_points": int(metadata.axis_points),
            "axis_resolution": (
                float(metadata.axis_resolution) if metadata.axis_resolution is not None else None
            ),
            "frame_width": int(metadata.frame_width),
            "frame_height": int(metadata.frame_height),
            "num_frames": int(metadata.num_frames),
            "data_classification": metadata.data_classification,
            "source_file": metadata.source_file,
            "acquisition_time_iso": (
                metadata.acquisition_time.isoformat()
                if metadata.acquisition_time is not None
                else None
            ),
            "checksum": metadata.checksum,
            "blank_ref": metadata.blank_ref,
            "schema_version": metadata.schema_version,
            "parser_version": metadata.parser_version,
            "intensity_dtype": arr.dtype.str,
            "instrument_params_json": params.model_dump_json(),
            "extra_json": json.dumps(metadata.extra, ensure_ascii=False, sort_keys=True),
            "canonical_metadata_json": metadata.model_dump_json(),
            "intensities": arr.astype(np.float64).tolist(),
        }

    def upsert_spectrum(self, metadata: CanonicalMetadata, intensities: np.ndarray) -> str:
        """
        Inserta o actualiza de forma idempotente un espectro 1D por `spectrum_id`.
        """
        row = self._build_row(metadata, intensities)
        self._rows_by_id[metadata.spectrum_id] = row
        self._flush()
        return metadata.spectrum_id

    def upsert_many(
        self, items: Sequence[Tuple[CanonicalMetadata, np.ndarray]]
    ) -> List[str]:
        """
        Inserta o actualiza un lote de espectros 1D en una sola operación de escritura Parquet.
        """
        ids: List[str] = []
        for meta, inten in items:
            row = self._build_row(meta, inten)
            self._rows_by_id[meta.spectrum_id] = row
            ids.append(meta.spectrum_id)
        if items:
            self._flush()
        return ids

    @staticmethod
    def _row_to_stored(row: Dict[str, Any]) -> StoredSpectrum1D:
        meta = CanonicalMetadata.model_validate_json(row["canonical_metadata_json"])
        orig_dtype = np.dtype(row["intensity_dtype"])
        arr_f64 = np.asarray(row["intensities"], dtype=np.float64)
        if np.issubdtype(orig_dtype, np.integer):
            arr = np.rint(arr_f64).astype(orig_dtype)
        else:
            arr = arr_f64.astype(orig_dtype)
        return StoredSpectrum1D(metadata=meta, intensities=arr)

    def get_spectrum(self, spectrum_id: str) -> StoredSpectrum1D:
        """Recupera un espectro 1D exacto por `spectrum_id`."""
        norm_id = spectrum_id.strip().lower()
        if norm_id not in self._rows_by_id:
            self._load_existing()
        if norm_id not in self._rows_by_id:
            raise KeyError(f"spectrum_id no encontrado en ParquetSpectrumStore: {spectrum_id!r}")
        return self._row_to_stored(self._rows_by_id[norm_id])

    def get_group(self, group_id: str) -> List[StoredSpectrum1D]:
        """
        Recupera todos los espectros 1D pertenecientes a `group_id`, ordenados por `replicate_index`.
        """
        self._load_existing()
        matching = [
            row for row in self._rows_by_id.values() if row["group_id"] == group_id
        ]
        matching.sort(key=lambda r: (int(r["replicate_index"]), str(r["spectrum_id"])))
        return [self._row_to_stored(r) for r in matching]

    def has_spectrum(self, spectrum_id: str) -> bool:
        return spectrum_id.strip().lower() in self._rows_by_id

    def list_metadata(self) -> List[CanonicalMetadata]:
        """Devuelve la lista de todos los `CanonicalMetadata` almacenados en Parquet."""
        self._load_existing()
        out = [
            CanonicalMetadata.model_validate_json(r["canonical_metadata_json"])
            for r in self._rows_by_id.values()
        ]
        out.sort(key=lambda m: (m.group_id, m.replicate_index, m.spectrum_id))
        return out

    def count(self) -> int:
        return len(self._rows_by_id)
