"""
Parsers espectroscópicos desacoplados (`spectral.parsers`).
"""

from SPECTRAL_PROCESSOR.parsers.base import BaseSpectrumParser, SourceType
from spectral.parsers.spe_parser import CanonicalSpeParser
from spectral.parsers.xlsx_parser import CanonicalXLSXParser

__all__ = [
    "BaseSpectrumParser",
    "CanonicalSpeParser",
    "CanonicalXLSXParser",
    "SourceType",
]
