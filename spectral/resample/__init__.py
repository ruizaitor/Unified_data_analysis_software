"""
Remuestreador de rejilla espectral (`spectral.resample`):
interpolación continua óptica (lineal, spline cúbico, PCHIP) sin extrapolación silenciosa.
"""

from spectral.resample.resampler import (
    OPTICAL_CONTINUOUS_AXIS_TYPES,
    ContinuousMethod,
    CubicSplineStrategy,
    LinearInterpolateStrategy,
    MassBinningStrategy,
    OutOfBoundsPolicy,
    PchipStrategy,
    ResampledSpectrum,
    ResampleStrategy,
    SpectralGridResampler,
    get_resample_strategy,
    resample_spectrum,
)

__all__ = [
    "OPTICAL_CONTINUOUS_AXIS_TYPES",
    "ContinuousMethod",
    "CubicSplineStrategy",
    "LinearInterpolateStrategy",
    "MassBinningStrategy",
    "OutOfBoundsPolicy",
    "PchipStrategy",
    "ResampledSpectrum",
    "ResampleStrategy",
    "SpectralGridResampler",
    "get_resample_strategy",
    "resample_spectrum",
]
