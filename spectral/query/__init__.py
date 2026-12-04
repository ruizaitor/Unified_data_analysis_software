"""
Motor de consulta unificado y seguro con SQL parametrizado (`spectral.query`).
Única puerta de entrada a los datos para cálculos, UI y conectores de Machine Learning.
"""

from spectral.query.query_engine import (
    ALLOWED_OPERATORS,
    ALLOWED_QUERY_COLUMNS,
    AUDITED_PHYSICAL_FIELDS,
    FilterCondition,
    SpectralQuery,
)

__all__ = [
    "ALLOWED_OPERATORS",
    "ALLOWED_QUERY_COLUMNS",
    "AUDITED_PHYSICAL_FIELDS",
    "FilterCondition",
    "SpectralQuery",
]
