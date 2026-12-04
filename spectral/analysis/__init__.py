"""
Funciones analíticas ópticas puras (`spectral.analysis`):
sustracción de blanco/dark, corrección de línea base, SNR, RSD (std/mean) y eficiencia de red.
"""

from spectral.analysis.optical import (
    BaselineCorrectionResult,
    BaselineMethod,
    BlankSubtractionResult,
    GratingCorrectionResult,
    GratingEfficiencyCurve,
    OpticalSNRResult,
    ReplicateRSDResult,
    SNRConvention,
    apply_grating_efficiency_correction,
    compute_optical_snr,
    compute_replicate_rsd,
    correct_baseline,
    load_grating_efficiency,
    subtract_blank,
)

__all__ = [
    "BaselineCorrectionResult",
    "BaselineMethod",
    "BlankSubtractionResult",
    "GratingCorrectionResult",
    "GratingEfficiencyCurve",
    "OpticalSNRResult",
    "ReplicateRSDResult",
    "SNRConvention",
    "apply_grating_efficiency_correction",
    "compute_optical_snr",
    "compute_replicate_rsd",
    "correct_baseline",
    "load_grating_efficiency",
    "subtract_blank",
]
