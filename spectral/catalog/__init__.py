"""
Catálogo relacional derivado e indexador incremental idempotente en DuckDB (`spectral.catalog`).
Reconstruible al 100% escaneando los ficheros Parquet y Zarr fuente de verdad.
"""

from spectral.catalog.indexer import SpectralCatalogIndexer

__all__ = ["SpectralCatalogIndexer"]
