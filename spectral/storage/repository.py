"""
Fachada unificada de persistencia espectroscópica (`spectral/storage/repository.py`).

Enruta automáticamente cada espectro o imagen espectral según `metadata.storage_target`:
- `"parquet"` (`frame_height == 1`) -> `ParquetSpectrumStore` + `AxisStore`
- `"zarr"` (`frame_height > 1`) -> `ZarrHypercubeStore` + `AxisStore`

Permite reconstruir cualquier espectro o grupo de réplicas con fidelidad numérica bit a bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np

from spectral.models.canonical_metadata import CanonicalMetadata, compute_axis_id
from spectral.storage.axis_store import AxisStore
from spectral.storage.parquet_store import ParquetSpectrumStore
from spectral.storage.zarr_store import ZarrHypercubeStore


@dataclass(frozen=True)
class CanonicalSpectralRecord:
    """
    Unidad atómica de transferencia entre parsers canónicos, capa de almacenamiento y consultas.
    Contiene `CanonicalMetadata` congelado junto con los arrays numéricos exactos `wl` e `I`.
    """

    metadata: CanonicalMetadata
    wl: np.ndarray
    I: np.ndarray


class SpectralStorageRepository:
    """
    Repositorio unificado que coordina `AxisStore` (`axes.parquet`),
    `ParquetSpectrumStore` (`spectra_1d.parquet`) y `ZarrHypercubeStore` (`hypercubes.zarr`).
    """

    def __init__(self, base_dir: Union[str, Path]) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.axis_store = AxisStore(self.base_dir / "axes.parquet")
        self.parquet_store = ParquetSpectrumStore(self.base_dir / "spectra_1d.parquet")
        self.zarr_store = ZarrHypercubeStore(self.base_dir)

    def store_record(self, record: CanonicalSpectralRecord) -> str:
        """
        Persiste de forma idempotente un `CanonicalSpectralRecord` en Parquet o Zarr
        y registra su eje espectral en `AxisStore`.
        """
        return self.store_records([record])[0]

    def store_records(self, records: Sequence[CanonicalSpectralRecord]) -> List[str]:
        """
        Persiste un lote de `CanonicalSpectralRecord` de manera atómica e idempotente.
        """
        stored_ids: List[str] = []
        parquet_batch: List[Tuple[CanonicalMetadata, np.ndarray]] = []

        for rec in records:
            meta = rec.metadata
            computed_aid = compute_axis_id(rec.wl)
            if computed_aid != meta.axis_id:
                raise ValueError(
                    f"El hash del vector wl ({computed_aid}) no coincide con metadata.axis_id ({meta.axis_id})."
                )
            self.axis_store.upsert_axis(
                rec.wl,
                axis_type=meta.axis_type,
                axis_unit=meta.axis_unit,
                axis_resolution=meta.axis_resolution,
            )

            if meta.storage_target == "parquet":
                parquet_batch.append((meta, rec.I))
            else:
                self.zarr_store.upsert_cube(meta, rec.wl, rec.I)
            stored_ids.append(meta.spectrum_id)

        if parquet_batch:
            self.parquet_store.upsert_many(parquet_batch)

        return stored_ids

    def get_record(self, spectrum_id: str) -> CanonicalSpectralRecord:
        """
        Reconstruye un `CanonicalSpectralRecord` completo (`metadata`, `wl`, `I`) a partir de `spectrum_id`.
        """
        norm_id = spectrum_id.strip().lower()
        if self.parquet_store.has_spectrum(norm_id):
            stored_1d = self.parquet_store.get_spectrum(norm_id)
            wl = self.axis_store.get_axis(stored_1d.metadata.axis_id)
            return CanonicalSpectralRecord(
                metadata=stored_1d.metadata,
                wl=wl,
                I=stored_1d.intensities,
            )
        if self.zarr_store.has_cube(norm_id):
            cube = self.zarr_store.get_cube(norm_id)
            return CanonicalSpectralRecord(
                metadata=cube.metadata,
                wl=cube.wavelengths,
                I=cube.intensities,
            )
        raise KeyError(
            f"spectrum_id no encontrado en SpectralStorageRepository: {spectrum_id!r}"
        )

    def get_group_records(self, group_id: str) -> List[CanonicalSpectralRecord]:
        """
        Recupera todos los `CanonicalSpectralRecord` pertenecientes a un `group_id`,
        ordenados por `replicate_index`.
        """
        records: List[CanonicalSpectralRecord] = []
        for s1d in self.parquet_store.get_group(group_id):
            wl = self.axis_store.get_axis(s1d.metadata.axis_id)
            records.append(
                CanonicalSpectralRecord(
                    metadata=s1d.metadata,
                    wl=wl,
                    I=s1d.intensities,
                )
            )
        for z_meta in self.zarr_store.list_metadata():
            if z_meta.group_id == group_id:
                cube = self.zarr_store.get_cube(z_meta.spectrum_id)
                records.append(
                    CanonicalSpectralRecord(
                        metadata=cube.metadata,
                        wl=cube.wavelengths,
                        I=cube.intensities,
                    )
                )
        records.sort(key=lambda r: (r.metadata.replicate_index, r.metadata.spectrum_id))
        return records

    def list_all_metadata(self) -> List[CanonicalMetadata]:
        """
        Lista todos los `CanonicalMetadata` almacenados (tanto 1D en Parquet como 2D/3D en Zarr).
        """
        combined = self.parquet_store.list_metadata() + self.zarr_store.list_metadata()
        combined.sort(key=lambda m: (m.group_id, m.replicate_index, m.spectrum_id))
        return combined
