"""
Almacén deduplicado de ejes espectrales en Apache Parquet (`spectral/storage/axis_store.py`).

Garantiza que ningún eje espectral (`wl`) se sustituya jamás por una rejilla uniforme asumida
y evita duplicar el vector `wl` en miles de réplicas que comparten la misma calibración (`axis_id`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from spectral.models.canonical_metadata import (
    AxisType,
    AxisUnit,
    compute_axis_id,
)

AXIS_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("axis_id", pa.string(), nullable=False),
        pa.field("axis_type", pa.string(), nullable=False),
        pa.field("axis_unit", pa.string(), nullable=False),
        pa.field("axis_points", pa.int64(), nullable=False),
        pa.field("axis_min", pa.float64(), nullable=False),
        pa.field("axis_max", pa.float64(), nullable=False),
        pa.field("axis_resolution", pa.float64(), nullable=True),
        pa.field("is_uniform", pa.bool_(), nullable=False),
        pa.field("values", pa.list_(pa.float64()), nullable=False),
    ]
)


def _check_is_uniform(wl: np.ndarray, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    if wl.size <= 2:
        return True
    diffs = np.diff(wl)
    return bool(np.allclose(diffs, diffs[0], rtol=rtol, atol=atol))


class AxisStore:
    """
    Tabla deduplicada e idempotente de ejes espectrales persistida en `axes.parquet`.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if p.suffix.lower() == ".parquet":
            self.parquet_path = p
        else:
            self.parquet_path = p / "axes.parquet"
        self.parquet_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        self._cache.clear()
        if not self.parquet_path.is_file():
            return
        table = pq.read_table(self.parquet_path, memory_map=True)
        rows = table.to_pylist()
        for row in rows:
            aid = str(row["axis_id"])
            vals = np.array(row["values"], dtype=np.float64, copy=True)
            vals[vals == 0.0] = 0.0
            self._cache[aid] = {
                "axis_id": aid,
                "axis_type": str(row["axis_type"]),
                "axis_unit": str(row["axis_unit"]),
                "axis_points": int(row["axis_points"]),
                "axis_min": float(row["axis_min"]),
                "axis_max": float(row["axis_max"]),
                "axis_resolution": (
                    float(row["axis_resolution"])
                    if row["axis_resolution"] is not None
                    else None
                ),
                "is_uniform": bool(row["is_uniform"]),
                "values": vals,
            }

    def _flush(self) -> None:
        ordered_records = [self._cache[k] for k in sorted(self._cache.keys())]
        arrays = [
            pa.array([r["axis_id"] for r in ordered_records], type=pa.string()),
            pa.array([r["axis_type"] for r in ordered_records], type=pa.string()),
            pa.array([r["axis_unit"] for r in ordered_records], type=pa.string()),
            pa.array([r["axis_points"] for r in ordered_records], type=pa.int64()),
            pa.array([r["axis_min"] for r in ordered_records], type=pa.float64()),
            pa.array([r["axis_max"] for r in ordered_records], type=pa.float64()),
            pa.array([r["axis_resolution"] for r in ordered_records], type=pa.float64()),
            pa.array([r["is_uniform"] for r in ordered_records], type=pa.bool_()),
            pa.array([r["values"].tolist() for r in ordered_records], type=pa.list_(pa.float64())),
        ]
        table = pa.Table.from_arrays(arrays, schema=AXIS_PARQUET_SCHEMA)
        pq.write_table(table, self.parquet_path, compression="snappy")

    def upsert_axis(
        self,
        wl: Union[np.ndarray, Sequence[float]],
        *,
        axis_type: AxisType = "wavelength",
        axis_unit: AxisUnit = "nm",
        axis_resolution: Optional[float] = None,
    ) -> str:
        """
        Registra de forma idempotente un vector de eje `wl` en `axes.parquet`.
        Si el `axis_id` ya existe, no duplica la fila y devuelve el `axis_id` existente.
        """
        axis_id = compute_axis_id(wl)
        if axis_id in self._cache:
            return axis_id

        arr = np.array(wl, dtype=np.float64, copy=True, order="C")
        arr[arr == 0.0] = 0.0
        axis_min = float(np.min(arr))
        axis_max = float(np.max(arr))
        axis_points = int(arr.size)
        if axis_resolution is None and axis_points > 1 and axis_max > axis_min:
            axis_resolution = float((axis_max - axis_min) / axis_points)

        self._cache[axis_id] = {
            "axis_id": axis_id,
            "axis_type": axis_type,
            "axis_unit": axis_unit,
            "axis_points": axis_points,
            "axis_min": axis_min,
            "axis_max": axis_max,
            "axis_resolution": axis_resolution,
            "is_uniform": _check_is_uniform(arr),
            "values": arr,
        }
        self._flush()
        return axis_id

    def has_axis(self, axis_id: str) -> bool:
        """Comprueba si un `axis_id` está registrado en la tabla de ejes."""
        return axis_id.strip().lower() in self._cache

    def get_axis(self, axis_id: str) -> np.ndarray:
        """
        Devuelve una copia segura 1D `float64` del vector de eje exacto para `axis_id`.
        """
        norm_id = axis_id.strip().lower()
        if norm_id not in self._cache:
            self._load_existing()
        if norm_id not in self._cache:
            raise KeyError(f"axis_id no encontrado en AxisStore: {axis_id!r}")
        return self._cache[norm_id]["values"].copy()

    def get_axis_record(self, axis_id: str) -> Dict[str, Any]:
        """Devuelve el diccionario completo del registro de eje."""
        norm_id = axis_id.strip().lower()
        if norm_id not in self._cache:
            self._load_existing()
        if norm_id not in self._cache:
            raise KeyError(f"axis_id no encontrado en AxisStore: {axis_id!r}")
        rec = dict(self._cache[norm_id])
        rec["values"] = rec["values"].copy()
        return rec

    def list_axes(self) -> List[Dict[str, Any]]:
        """Lista todos los ejes registrados ordenados por `axis_id`."""
        self._load_existing()
        out: List[Dict[str, Any]] = []
        for aid in sorted(self._cache.keys()):
            rec = dict(self._cache[aid])
            rec["values"] = rec["values"].copy()
            out.append(rec)
        return out

    def count(self) -> int:
        """Número total de ejes únicos almacenados."""
        return len(self._cache)
