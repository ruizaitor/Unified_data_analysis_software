"""
Capa de persistencia inmutable para tensores y metadatos (`spectral.storage`):
- Apache Parquet para espectros 1D y series de réplicas (`frame_height == 1`).
- Zarr para imágenes espectrales 2D e hipercubos 3D (`frame_height > 1`).
- Tabla deduplicada de ejes espectrales indexada por `axis_id`.
"""

from spectral.storage.axis_store import AXIS_PARQUET_SCHEMA, AxisStore
from spectral.storage.parquet_store import (
    SPECTRA_1D_PARQUET_SCHEMA,
    ParquetSpectrumStore,
    StoredSpectrum1D,
)
from spectral.storage.repository import (
    CanonicalSpectralRecord,
    SpectralStorageRepository,
)
from spectral.storage.zarr_store import (
    ZARR_METADATA_PARQUET_SCHEMA,
    StoredHypercube,
    ZarrHypercubeStore,
)

__all__ = [
    "AXIS_PARQUET_SCHEMA",
    "AxisStore",
    "CanonicalSpectralRecord",
    "ParquetSpectrumStore",
    "SPECTRA_1D_PARQUET_SCHEMA",
    "SpectralStorageRepository",
    "StoredHypercube",
    "StoredSpectrum1D",
    "ZARR_METADATA_PARQUET_SCHEMA",
    "ZarrHypercubeStore",
]
