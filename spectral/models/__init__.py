"""
Modelos y contratos de datos canónicos (`spectral.models`).
"""

from spectral.models.canonical_metadata import (
    AxisType,
    AxisUnit,
    CanonicalMetadata,
    DataClassification,
    InstrumentParamsUnion,
    InstrumentTypeV1,
    IntensityUnit,
    OpticalParams,
    PARSER_VERSION,
    SCHEMA_VERSION,
    SampleType,
    StorageTarget,
    build_canonical_from_spe,
    build_canonical_list_from_xlsx,
    compute_axis_id,
    compute_checksum,
    compute_spectrum_id,
    extract_replicate_suffix,
    extract_sample_base_name,
    infer_sample_type,
)

__all__ = [
    "AxisType",
    "AxisUnit",
    "CanonicalMetadata",
    "DataClassification",
    "InstrumentParamsUnion",
    "InstrumentTypeV1",
    "IntensityUnit",
    "OpticalParams",
    "PARSER_VERSION",
    "SCHEMA_VERSION",
    "SampleType",
    "StorageTarget",
    "build_canonical_from_spe",
    "build_canonical_list_from_xlsx",
    "compute_axis_id",
    "compute_checksum",
    "compute_spectrum_id",
    "extract_replicate_suffix",
    "extract_sample_base_name",
    "infer_sample_type",
]

