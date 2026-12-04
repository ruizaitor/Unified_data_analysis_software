"""
Almacén en Zarr v3 para imágenes espectrales 2D e hipercubos 3D (`spectral/storage/zarr_store.py`).

Para cada registro con `frame_height > 1` (como `imagen_espectral_310.SPE`), crea un subgrupo
indexado por `spectrum_id` con:
- Tensor `intensities` chunked por frame `(1, frame_height, frame_width)` para lectura selectiva.
- Vector `wavelengths` 1D (`float64`).
- Metadatos `CanonicalMetadata` incrustados en `.attrs` y reflejados en `zarr_metadata.parquet`
  para indexación instantánea por el catálogo DuckDB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from spectral.models.canonical_metadata import CanonicalMetadata, OpticalParams

ZARR_METADATA_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("spectrum_id", pa.string(), nullable=False),
        pa.field("group_id", pa.string(), nullable=False),
        pa.field("sample_name", pa.string(), nullable=False),
        pa.field("replicate_index", pa.int64(), nullable=False),
        pa.field("sample_type", pa.string(), nullable=False),
        pa.field("instrument_type", pa.string(), nullable=False),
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
        pa.field("source_file", pa.string(), nullable=False),
        pa.field("acquisition_time_iso", pa.string(), nullable=True),
        pa.field("checksum", pa.string(), nullable=False),
        pa.field("blank_ref", pa.string(), nullable=True),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("parser_version", pa.string(), nullable=False),
        pa.field("intensity_dtype", pa.string(), nullable=False),
        pa.field("zarr_subpath", pa.string(), nullable=False),
        pa.field("canonical_metadata_json", pa.string(), nullable=False),
    ]
)


@dataclass(frozen=True)
class StoredHypercube:
    """Imagen espectral 2D o hipercubo 3D reconstruido desde Zarr."""

    metadata: CanonicalMetadata
    wavelengths: np.ndarray
    intensities: np.ndarray


def _write_zarr_array(
    group: Any,
    name: str,
    data: np.ndarray,
    chunks: Tuple[int, ...],
) -> None:
    """Escritura compatible con Zarr v3 (`create_array`) y Zarr v2 (`create_dataset`)."""
    arr = np.ascontiguousarray(data)
    if hasattr(group, "create_array"):
        z_arr = group.create_array(
            name,
            shape=arr.shape,
            dtype=arr.dtype,
            chunks=chunks,
            overwrite=True,
        )
        z_arr[...] = arr
    else:
        z_arr = group.create_dataset(
            name,
            shape=arr.shape,
            dtype=arr.dtype,
            chunks=chunks,
            overwrite=True,
        )
        z_arr[...] = arr


class ZarrHypercubeStore:
    """
    Escritor/lector idempotente en Zarr para imágenes espectrales 2D e hipercubos 3D.
    """

    def __init__(self, base_dir: Union[str, Path]) -> None:
        p = Path(base_dir)
        if p.suffix.lower() == ".zarr":
            self.zarr_path = p
            self.meta_parquet_path = p.parent / "zarr_metadata.parquet"
        else:
            self.zarr_path = p / "hypercubes.zarr"
            self.meta_parquet_path = p / "zarr_metadata.parquet"
        self.zarr_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta_rows: Dict[str, Dict[str, Any]] = {}
        self._load_existing_meta()

    def _load_existing_meta(self) -> None:
        self._meta_rows.clear()
        if not self.meta_parquet_path.is_file():
            return
        table = pq.read_table(self.meta_parquet_path, memory_map=True)
        for row in table.to_pylist():
            self._meta_rows[str(row["spectrum_id"])] = row

    def _flush_meta(self) -> None:
        ordered = [
            self._meta_rows[k]
            for k in sorted(
                self._meta_rows.keys(),
                key=lambda s: (
                    self._meta_rows[s]["group_id"],
                    int(self._meta_rows[s]["replicate_index"]),
                    s,
                ),
            )
        ]
        columns: Dict[str, List[Any]] = {field.name: [] for field in ZARR_METADATA_PARQUET_SCHEMA}
        for row in ordered:
            for col_name in columns:
                columns[col_name].append(row[col_name])

        arrays = [
            pa.array(columns[field.name], type=field.type)
            for field in ZARR_METADATA_PARQUET_SCHEMA
        ]
        table = pa.Table.from_arrays(arrays, schema=ZARR_METADATA_PARQUET_SCHEMA)
        pq.write_table(table, self.meta_parquet_path, compression="snappy")

    def upsert_cube(
        self,
        metadata: CanonicalMetadata,
        wavelengths: np.ndarray,
        intensities: np.ndarray,
    ) -> str:
        """
        Guarda o sobrescribe de forma idempotente una imagen espectral 2D o hipercubo 3D en Zarr
        con chunks por frame `(1, frame_height, frame_width)`.
        """
        wl_arr = np.asarray(wavelengths, dtype=np.float64)
        if wl_arr.ndim != 1 or wl_arr.size != metadata.frame_width:
            raise ValueError(
                f"Vector wavelengths shape={wl_arr.shape} incompatible con frame_width={metadata.frame_width}."
            )

        raw_I = np.asarray(intensities)
        orig_shape = list(raw_I.shape)
        if raw_I.ndim == 2:
            if raw_I.shape != (metadata.frame_height, metadata.frame_width):
                raise ValueError(
                    f"Imagen 2D shape={raw_I.shape} no coincide con "
                    f"(frame_height={metadata.frame_height}, frame_width={metadata.frame_width})."
                )
            cube_3d = raw_I[np.newaxis, :, :]
        elif raw_I.ndim == 3:
            if raw_I.shape != (metadata.num_frames, metadata.frame_height, metadata.frame_width):
                raise ValueError(
                    f"Hipercubo 3D shape={raw_I.shape} no coincide con "
                    f"({metadata.num_frames}, {metadata.frame_height}, {metadata.frame_width})."
                )
            cube_3d = raw_I
        else:
            raise ValueError(
                f"ZarrHypercubeStore requiere tensor 2D o 3D, recibido shape={raw_I.shape}."
            )

        root = zarr.open_group(str(self.zarr_path), mode="a")
        sub = root.create_group(metadata.spectrum_id, overwrite=True)

        chunks_3d = (1, int(metadata.frame_height), int(metadata.frame_width))
        _write_zarr_array(sub, "intensities", cube_3d, chunks=chunks_3d)
        _write_zarr_array(sub, "wavelengths", wl_arr, chunks=(int(metadata.frame_width),))

        meta_json = metadata.model_dump_json()
        sub.attrs["canonical_metadata"] = json.loads(meta_json)
        sub.attrs["canonical_metadata_json"] = meta_json
        sub.attrs["original_shape"] = orig_shape
        sub.attrs["original_dtype"] = raw_I.dtype.str

        params = metadata.instrument_params
        is_opt = isinstance(params, OpticalParams)
        self._meta_rows[metadata.spectrum_id] = {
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
            "intensity_dtype": raw_I.dtype.str,
            "zarr_subpath": metadata.spectrum_id,
            "canonical_metadata_json": meta_json,
        }
        self._flush_meta()
        return metadata.spectrum_id

    def get_cube(self, spectrum_id: str) -> StoredHypercube:
        """
        Lee de vuelta la imagen 2D o hipercubo 3D completo junto con `wavelengths` y `CanonicalMetadata`.
        """
        norm_id = spectrum_id.strip().lower()
        if not self.zarr_path.exists():
            raise KeyError(f"Zarr store no existe en {self.zarr_path}")

        root = zarr.open_group(str(self.zarr_path), mode="r")
        if norm_id not in root:
            raise KeyError(f"spectrum_id no encontrado en ZarrHypercubeStore: {spectrum_id!r}")

        sub = root[norm_id]
        meta_json = sub.attrs.get("canonical_metadata_json")
        if meta_json:
            meta = CanonicalMetadata.model_validate_json(meta_json)
        else:
            meta = CanonicalMetadata.model_validate(sub.attrs["canonical_metadata"])

        orig_shape = tuple(int(x) for x in sub.attrs["original_shape"])
        orig_dtype = np.dtype(sub.attrs["original_dtype"])

        wl = np.array(sub["wavelengths"][...], dtype=np.float64, copy=True)
        intensities = np.array(sub["intensities"][...], dtype=orig_dtype, copy=True).reshape(
            orig_shape
        )
        return StoredHypercube(metadata=meta, wavelengths=wl, intensities=intensities)

    def get_frame(self, spectrum_id: str, frame_index: int = 0) -> np.ndarray:
        """
        Lee un único frame `(frame_height, frame_width)` desde el chunk Zarr correspondiente
        sin cargar el hipercubo entero en memoria.
        """
        norm_id = spectrum_id.strip().lower()
        root = zarr.open_group(str(self.zarr_path), mode="r")
        if norm_id not in root:
            raise KeyError(f"spectrum_id no encontrado en ZarrHypercubeStore: {spectrum_id!r}")
        sub = root[norm_id]
        orig_dtype = np.dtype(sub.attrs["original_dtype"])
        return np.array(sub["intensities"][frame_index, :, :], dtype=orig_dtype, copy=True)

    def has_cube(self, spectrum_id: str) -> bool:
        norm_id = spectrum_id.strip().lower()
        if norm_id in self._meta_rows:
            return True
        self._load_existing_meta()
        return norm_id in self._meta_rows

    def list_metadata(self) -> List[CanonicalMetadata]:
        self._load_existing_meta()
        out = [
            CanonicalMetadata.model_validate_json(r["canonical_metadata_json"])
            for r in self._meta_rows.values()
        ]
        out.sort(key=lambda m: (m.group_id, m.replicate_index, m.spectrum_id))
        return out

    def count(self) -> int:
        return len(self._meta_rows)
