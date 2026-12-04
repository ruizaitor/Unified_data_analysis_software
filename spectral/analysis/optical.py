"""
Cálculos analíticos ópticos puros y figuras de mérito (`spectral.analysis.optical`).

Cumple estrictamente las reglas de seguridad de `docs/operations.md` y `docs/agents.md`:
1. Funciones puras e inmutabilidad: ninguna operación modifica los arrays de entrada (`wl`, `I`,
   `sample_I`, `blank_I`). Todas trabajan sobre copias nuevas en `float64`.
2. Cero acoplamiento transversal: prohibido importar `matplotlib`, `streamlit` o abrir flujos
   interactivos.
3. Implementa las 5 operaciones ópticas nucleares de la Fase 3 (v1):
   - `subtract_blank`: sustracción de blanco / corriente de oscuridad (*dark*) en 1D/2D/3D,
     promediando automáticamente el blanco cuando contiene múltiples réplicas.
   - `correct_baseline`: corrección de línea de base polinómica (`method="polynomial"`) o ajustada
     sobre ventanas espectrales libres de picos (`method="window"`).
   - `compute_optical_snr`: relación Señal/Ruido óptica documentando las convenciones
     $\\text{SNR}_{\\text{mean}} = \\overline{I}_{\\text{neto}} / \\sigma_{\\text{bkg}}$ y
     $\\text{SNR}_{\\text{peak}} = I_{\\text{neto, max}} / \\sigma_{\\text{bkg}}$, junto con media
     de fondo $\\overline{\\text{bkg}}$, desviación estándar $\\sigma_{\\text{bkg}}$ y shot noise
     $\\sqrt{\\sigma_{\\text{bkg}}}$.
   - `compute_replicate_rsd`: estabilidad entre réplicas ($\\text{RSD} = \\text{std}/\\text{mean}$)
     punto a punto y estadísticos globales (mediana y media), reemplazando divisiones por cero
     con `np.nan`.
   - `load_grating_efficiency` y `apply_grating_efficiency_correction`: lectura de las curvas reales
     `2400l_mm.txt` y `3600l_mm.txt` de `PRINCETON/` e interpolación segura sin extrapolación
     silenciosa para corregir la respuesta espectral de la red de difracción.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.polynomial import Polynomial

from spectral.resample.resampler import (
    ContinuousMethod,
    OutOfBoundsPolicy,
    ResampleStrategy,
    SpectralGridResampler,
    _infer_spectral_axis,
    _prepare_1d_axis,
)

BaselineMethod = Literal["polynomial", "window"]
SNRConvention = Literal["mean", "peak"]

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# ──────────────────────────────────────────────────────────────────────────────
# Contenedores Inmutables Trazables de Resultados Analíticos
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BlankSubtractionResult:
    """
    Contenedor inmutable para el resultado detallado de `subtract_blank(..., return_details=True)`.

    Atributos:
        net_intensities: Array `float64` de intensidades netas ($I_{\\text{neto}} = I_{\\text{sample}} - \\alpha \\cdot \\overline{I}_{\\text{blank}}$).
        blank_profile: Perfil medio del blanco sustraído.
        config: Diccionario serializable con parámetros de trazabilidad (`scale_factor`, `clip_negative`, etc.).
    """

    net_intensities: np.ndarray
    blank_profile: np.ndarray
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def intensities(self) -> np.ndarray:
        return self.net_intensities

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.net_intensities, dtype=dtype)

    def __iter__(self) -> Iterator[Any]:
        yield self.net_intensities
        yield self.blank_profile


@dataclass(frozen=True)
class BaselineCorrectionResult:
    """
    Contenedor inmutable para el resultado detallado de `correct_baseline(..., return_baseline=True)`.

    Atributos:
        corrected_intensities: Intensidades con la línea de base sustraída ($I_{\\text{corr}} = I - B(\\lambda)$).
        baseline: Línea de base estimada $B(\\lambda)$ con la misma forma que `corrected_intensities`.
        config: Diccionario serializable con el método, grado polinómico y ventanas empleadas.
    """

    corrected_intensities: np.ndarray
    baseline: np.ndarray
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def intensities(self) -> np.ndarray:
        return self.corrected_intensities

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.corrected_intensities, dtype=dtype)

    def __iter__(self) -> Iterator[Any]:
        yield self.corrected_intensities
        yield self.baseline


@dataclass(frozen=True)
class OpticalSNRResult:
    """
    Resultado inmutable y trazable del cálculo de Relación Señal/Ruido (SNR) óptica (`docs/operations.md` §2.1–2.2).

    Soporta acceso por atributos (`.snr`, `.background_mean` / `.bkg_mean`, `.background_std` / `.sigma_bkg`,
    `.shot_noise`), acceso tipo diccionario (`res["snr"]`, `res["sigma_bkg"]`) y desempaquetado en
    4-tupla: `snr, bkg_mean, sigma_bkg, shot_noise = compute_optical_snr(...)`.

    Formulación matemática (`docs/operations.md`):
    - Media de fondo:
      $$\\overline{\\text{bkg}} = \\frac{1}{N_{\\text{bkg}}} \\sum_{j \\in \\text{bkg}} I(\\lambda_j)$$
    - Ruido instrumental (desviación estándar muestral del fondo):
      $$\\sigma_{\\text{bkg}} = \\sqrt{\\frac{1}{N_{\\text{bkg}} - 1} \\sum_{j \\in \\text{bkg}} \\left(I(\\lambda_j) - \\overline{\\text{bkg}}\\right)^2}$$
    - Ruido cuadrático (Shot Noise):
      $$\\text{shot\\_noise} = \\sqrt{\\sigma_{\\text{bkg}}}$$
    - Señal neta en la ventana analítica:
      $$I_{\\text{neto}}(\\lambda) = I(\\lambda) - \\overline{\\text{bkg}}$$
    - Convención `"mean"` (por defecto en `docs/operations.md` §2.2):
      $$\\text{SNR}_{\\text{mean}} = \\frac{\\overline{I}_{\\text{neto}}}{\\sigma_{\\text{bkg}}}$$
    - Convención `"peak"` (altura máxima de pico neto sobre ruido de fondo):
      $$\\text{SNR}_{\\text{peak}} = \\frac{\\max_{\\lambda \\in \\text{sig}} I_{\\text{neto}}(\\lambda)}{\\sigma_{\\text{bkg}}}$$
    """

    snr: Union[float, np.ndarray]
    background_mean: Union[float, np.ndarray]
    background_std: Union[float, np.ndarray]
    shot_noise: Union[float, np.ndarray]
    snr_mean: Union[float, np.ndarray]
    snr_peak: Union[float, np.ndarray]
    net_signal_mean: Union[float, np.ndarray]
    net_signal_peak: Union[float, np.ndarray]
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def bkg_mean(self) -> Union[float, np.ndarray]:
        """Alias de `background_mean` ($\\overline{\\text{bkg}}$)."""
        return self.background_mean

    @property
    def sigma_bkg(self) -> Union[float, np.ndarray]:
        """Alias de `background_std` ($\\sigma_{\\text{bkg}}$)."""
        return self.background_std

    @property
    def noise_std(self) -> Union[float, np.ndarray]:
        """Alias de `background_std` ($\\sigma_{\\text{bkg}}$)."""
        return self.background_std

    def to_dict(self) -> Dict[str, Any]:
        """Representación en diccionario con todos los campos y alias habituales."""
        return {
            "snr": self.snr,
            "background_mean": self.background_mean,
            "bkg_mean": self.background_mean,
            "background_std": self.background_std,
            "sigma_bkg": self.background_std,
            "noise_std": self.background_std,
            "shot_noise": self.shot_noise,
            "snr_mean": self.snr_mean,
            "snr_peak": self.snr_peak,
            "net_signal_mean": self.net_signal_mean,
            "net_signal_peak": self.net_signal_peak,
            "config": dict(self.config),
        }

    def keys(self) -> Sequence[str]:
        return tuple(self.to_dict().keys())

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def __getitem__(self, key: Union[str, int]) -> Any:
        if isinstance(key, int):
            tuple_view = (self.snr, self.background_mean, self.background_std, self.shot_noise)
            return tuple_view[key]
        mapping = self.to_dict()
        if key in mapping:
            return mapping[key]
        raise KeyError(f"Campo {key!r} no encontrado en OpticalSNRResult.")

    def __iter__(self) -> Iterator[Any]:
        yield self.snr
        yield self.background_mean
        yield self.background_std
        yield self.shot_noise


@dataclass(frozen=True)
class ReplicateRSDResult:
    """
    Resultado inmutable y trazable de la estabilidad entre réplicas (`compute_replicate_rsd`).

    Formulación matemática (`docs/operations.md` §2.4):
    $$\\text{RSD}(\\lambda) = \\frac{\\sigma(\\lambda)}{\\mu(\\lambda)} = \\frac{\\text{std}(I(\\lambda))}{\\text{mean}(I(\\lambda))}$$
    Si $\\mu(\\lambda) = 0$ (o $|\\mu(\\lambda)| \\le \\text{zero\\_tol}$), se asigna `np.nan` para
    evitar divisiones por cero o distorsión de los estadísticos globales.

    Soporta acceso por atributos (`.pointwise_rsd` / `.rsd`, `.median_rsd`, `.mean_rsd`,
    `.mean_intensity`, `.std_intensity`, `.config`), acceso por clave (`res["rsd"]`,
    `res["median_rsd"]`, `res["mean_rsd"]`) y desempaquetado en 3-tupla:
    `pointwise_rsd, median_rsd, mean_rsd = compute_replicate_rsd(I, axis=...)`.
    """

    pointwise_rsd: np.ndarray
    median_rsd: float
    mean_rsd: float
    mean_intensity: np.ndarray
    std_intensity: np.ndarray
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def rsd(self) -> np.ndarray:
        """Alias directo del vector/tensor `pointwise_rsd`."""
        return self.pointwise_rsd

    @property
    def mean(self) -> np.ndarray:
        """Alias de `mean_intensity`."""
        return self.mean_intensity

    @property
    def std(self) -> np.ndarray:
        """Alias de `std_intensity`."""
        return self.std_intensity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pointwise_rsd": self.pointwise_rsd,
            "rsd": self.pointwise_rsd,
            "median_rsd": self.median_rsd,
            "mean_rsd": self.mean_rsd,
            "mean_intensity": self.mean_intensity,
            "mean": self.mean_intensity,
            "std_intensity": self.std_intensity,
            "std": self.std_intensity,
            "config": dict(self.config),
        }

    def keys(self) -> Sequence[str]:
        return tuple(self.to_dict().keys())

    def __contains__(self, item: str) -> bool:
        return item in self.to_dict()

    def __getitem__(self, key: Union[str, int]) -> Any:
        if isinstance(key, int):
            tuple_view = (self.pointwise_rsd, self.median_rsd, self.mean_rsd)
            return tuple_view[key]
        mapping = self.to_dict()
        if key in mapping:
            return mapping[key]
        raise KeyError(f"Campo {key!r} no encontrado en ReplicateRSDResult.")

    def __iter__(self) -> Iterator[Any]:
        yield self.pointwise_rsd
        yield self.median_rsd
        yield self.mean_rsd

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.pointwise_rsd, dtype=dtype)


@dataclass(frozen=True)
class GratingEfficiencyCurve:
    """
    Contenedor inmutable para una curva de eficiencia espectral de red de difracción (`PRINCETON/`).

    Soporta tanto acceso por atributos (`.wl`, `.efficiency`, `.grating_l_mm`, `.source_path`)
    como desempaquetado en 2-tupla: `wl_eff, eff = load_grating_efficiency(2400)`.
    """

    grating_l_mm: int
    wl: np.ndarray
    efficiency: np.ndarray
    source_path: Path

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self.wl
        yield self.efficiency

    def __getitem__(self, key: Union[int, str]) -> Any:
        if key == 0 or key == "wl" or key == "wavelength":
            return self.wl
        if key == 1 or key == "efficiency":
            return self.efficiency
        if key == "grating_l_mm":
            return self.grating_l_mm
        if key == "source_path":
            return self.source_path
        raise KeyError(f"Clave {key!r} no válida en GratingEfficiencyCurve.")


@dataclass(frozen=True)
class GratingCorrectionResult:
    """
    Contenedor inmutable para el resultado detallado de
    `apply_grating_efficiency_correction(..., return_details=True)`.
    """

    corrected_intensities: np.ndarray
    interpolated_efficiency: np.ndarray
    valid_mask: np.ndarray
    target_wl: np.ndarray
    config: Dict[str, Any] = field(default_factory=dict)

    @property
    def intensities(self) -> np.ndarray:
        return self.corrected_intensities

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.corrected_intensities, dtype=dtype)

    def __iter__(self) -> Iterator[Any]:
        yield self.corrected_intensities
        yield self.interpolated_efficiency


# ──────────────────────────────────────────────────────────────────────────────
# 1. Sustracción de Blanco / Corriente de Oscuridad (Dark Subtraction)
# ──────────────────────────────────────────────────────────────────────────────


def subtract_blank(
    sample_I: Union[np.ndarray, Sequence[float]],
    blank_I: Union[np.ndarray, Sequence[float]],
    *,
    scale_factor: float = 1.0,
    sample_exposure_s: Optional[float] = None,
    blank_exposure_s: Optional[float] = None,
    clip_negative: bool = False,
    blank_axis: Optional[int] = None,
    return_details: bool = False,
) -> Union[np.ndarray, BlankSubtractionResult]:
    """
    Calcula la intensidad neta sustrayendo el blanco o corriente de oscuridad (*dark*):

    $$I_{\\text{neto}}(\\lambda) = I_{\\text{sample}}(\\lambda) - \\alpha \\cdot \\overline{I}_{\\text{blank}}(\\lambda)$$

    donde $\\alpha = \\text{scale\\_factor} \\times (t_{\\text{sample}} / t_{\\text{blank}})$ si se especifican
    ambos tiempos de exposición, o $\\alpha = \\text{scale\\_factor}$ en caso contrario.

    Soporta entradas 1D, 2D y 3D sin mutar jamás `sample_I` ni `blank_I`. Si `blank_I` contiene
    múltiples réplicas (2D/3D), se promedia automáticamente a lo largo del eje de réplicas antes
    de sustraerlo de `sample_I`.

    Parámetros:
        sample_I: Intensidades de la muestra [counts o cps] (1D, 2D o 3D).
        blank_I: Intensidades del blanco o fondo oscuro [counts o cps] (1D, 2D o 3D).
        scale_factor: Factor multiplicativo escalar aplicado al blanco (por defecto `1.0`).
        sample_exposure_s: Tiempo de integración de la muestra en segundos [s] (opcional).
        blank_exposure_s: Tiempo de integración del blanco en segundos [s] (opcional).
        clip_negative: Si es `True`, recorta a `0.0` los valores netos negativos.
        blank_axis: Eje explícito a lo largo del cual promediar las réplicas de `blank_I` (opcional).
        return_details: Si es `True`, devuelve `BlankSubtractionResult`; si es `False` (por defecto),
            devuelve directamente el nuevo `np.ndarray` de intensidades netas.

    Devuelve:
        `np.ndarray` (`float64`) con la misma forma que `sample_I`, o `BlankSubtractionResult`.
    """
    s_arr = np.array(sample_I, dtype=np.float64, copy=True)
    b_arr = np.array(blank_I, dtype=np.float64, copy=True)

    if s_arr.ndim == 0 or s_arr.size == 0:
        raise ValueError("sample_I no puede ser escalar ni vacío.")
    if b_arr.ndim == 0 or b_arr.size == 0:
        raise ValueError("blank_I no puede ser escalar ni vacío.")
    if not np.isfinite(scale_factor):
        raise ValueError(f"scale_factor debe ser un número finito, recibido: {scale_factor!r}.")

    alpha = float(scale_factor)
    if sample_exposure_s is not None or blank_exposure_s is not None:
        if sample_exposure_s is None or blank_exposure_s is None:
            raise ValueError(
                "Debe proporcionar tanto 'sample_exposure_s' como 'blank_exposure_s' para escalar por exposición."
            )
        if float(sample_exposure_s) <= 0.0 or float(blank_exposure_s) <= 0.0:
            raise ValueError("Los tiempos de exposición deben ser estrictamente positivos (> 0 s).")
        alpha *= float(sample_exposure_s) / float(blank_exposure_s)

    # Reducción del blanco si tiene múltiples réplicas y alineación con sample_I
    if b_arr.ndim == 1:
        blank_profile = b_arr
        n_wl = blank_profile.size
        if s_arr.ndim == 1:
            if s_arr.shape[0] != n_wl:
                raise ValueError(
                    f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
                )
            net_I = s_arr - alpha * blank_profile
        elif s_arr.ndim == 2:
            if s_arr.shape[1] == n_wl and s_arr.shape[0] != n_wl:
                net_I = s_arr - alpha * blank_profile[np.newaxis, :]
            elif s_arr.shape[0] == n_wl and s_arr.shape[1] != n_wl:
                net_I = s_arr - alpha * blank_profile[:, np.newaxis]
            elif s_arr.shape[1] == n_wl:
                net_I = s_arr - alpha * blank_profile[np.newaxis, :]
            else:
                raise ValueError(
                    f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
                )
        elif s_arr.ndim == 3:
            if s_arr.shape[-1] == n_wl:
                net_I = s_arr - alpha * blank_profile[np.newaxis, np.newaxis, :]
            else:
                raise ValueError(
                    f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
                )
        else:
            raise ValueError(f"ndim={s_arr.ndim} no soportado en subtract_blank.")

    elif b_arr.ndim == 2:
        if blank_axis is not None:
            blank_profile = np.nanmean(b_arr, axis=blank_axis)
            return subtract_blank(
                s_arr,
                blank_profile,
                scale_factor=alpha,
                clip_negative=clip_negative,
                return_details=return_details,
            )

        if s_arr.ndim == 1:
            n_wl = s_arr.shape[0]
            if b_arr.shape[1] == n_wl and b_arr.shape[0] != n_wl:
                blank_profile = np.nanmean(b_arr, axis=0)
            elif b_arr.shape[0] == n_wl and b_arr.shape[1] != n_wl:
                blank_profile = np.nanmean(b_arr, axis=1)
            elif b_arr.shape[0] == n_wl and b_arr.shape[1] == n_wl:
                blank_profile = np.nanmean(b_arr, axis=0)
            else:
                raise ValueError(
                    f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
                )
            net_I = s_arr - alpha * blank_profile

        elif s_arr.ndim == 2:
            # Caso (N_rep_sample, N_wl) con (N_rep_blank, N_wl)
            if s_arr.shape[1] == b_arr.shape[1] and s_arr.shape[0] != b_arr.shape[0]:
                blank_profile = np.nanmean(b_arr, axis=0)
                net_I = s_arr - alpha * blank_profile[np.newaxis, :]
            # Caso (N_wl, N_rep_sample) con (N_wl, N_rep_blank) (convención SpectralData)
            elif s_arr.shape[0] == b_arr.shape[0] and s_arr.shape[1] != b_arr.shape[1]:
                blank_profile = np.nanmean(b_arr, axis=1)
                net_I = s_arr - alpha * blank_profile[:, np.newaxis]
            # Caso (N_rep, N_wl) o (N_wl, N_rep) donde ambos tienen exactamente la misma forma 2D
            elif s_arr.shape == b_arr.shape:
                # El eje de réplicas es la dimensión menor (ej. 5 réplicas x 1024 longitudes de onda)
                if b_arr.shape[0] <= b_arr.shape[1]:
                    blank_profile = np.nanmean(b_arr, axis=0)
                    net_I = s_arr - alpha * blank_profile[np.newaxis, :]
                else:
                    blank_profile = np.nanmean(b_arr, axis=1)
                    net_I = s_arr - alpha * blank_profile[:, np.newaxis]
            else:
                raise ValueError(
                    f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
                )
        elif s_arr.ndim == 3:
            if s_arr.shape[1:] == b_arr.shape:
                blank_profile = b_arr
                net_I = s_arr - alpha * blank_profile[np.newaxis, :, :]
            else:
                raise ValueError(
                    f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
                )
        else:
            raise ValueError(f"ndim={s_arr.ndim} no soportado en subtract_blank.")

    elif b_arr.ndim == 3:
        ax = 0 if blank_axis is None else blank_axis
        blank_profile = np.nanmean(b_arr, axis=ax)
        if s_arr.ndim == 3 and s_arr.shape[1:] == blank_profile.shape:
            net_I = s_arr - alpha * blank_profile[np.newaxis, :, :]
        elif s_arr.ndim == 2 and s_arr.shape == blank_profile.shape:
            net_I = s_arr - alpha * blank_profile
        else:
            raise ValueError(
                f"Dimensiones incompatibles en subtract_blank: sample_I {s_arr.shape} vs blank_I {b_arr.shape}."
            )
    else:
        raise ValueError(f"blank_I con ndim={b_arr.ndim} no soportado.")

    if clip_negative:
        net_I = np.maximum(net_I, 0.0)

    net_I = np.asarray(net_I, dtype=np.float64)

    if return_details:
        return BlankSubtractionResult(
            net_intensities=net_I,
            blank_profile=np.asarray(blank_profile, dtype=np.float64).copy(),
            config={
                "scale_factor": float(scale_factor),
                "effective_alpha": alpha,
                "sample_exposure_s": sample_exposure_s,
                "blank_exposure_s": blank_exposure_s,
                "clip_negative": bool(clip_negative),
                "sample_shape": s_arr.shape,
                "blank_shape": b_arr.shape,
            },
        )
    return net_I


# ──────────────────────────────────────────────────────────────────────────────
# 2. Corrección de Línea de Base (Polinómica o por Ventanas Libres de Picos)
# ──────────────────────────────────────────────────────────────────────────────


def _build_window_mask(
    wl_1d: np.ndarray,
    windows: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Construye una máscara booleana 1D de los puntos de `wl_1d` incluidos en `windows`."""
    if not windows:
        raise ValueError("La lista de ventanas 'windows' no puede estar vacía.")

    # Soportar una única tupla (wl_min, wl_max) pasada como (300.0, 350.0)
    if (
        len(windows) == 2
        and isinstance(windows[0], (int, float, np.number))
        and isinstance(windows[1], (int, float, np.number))
    ):
        windows_list: Sequence[Tuple[float, float]] = [(float(windows[0]), float(windows[1]))]
    else:
        windows_list = windows  # type: ignore[assignment]

    mask = np.zeros(wl_1d.size, dtype=bool)
    for win in windows_list:
        if not isinstance(win, (tuple, list)) or len(win) != 2:
            raise ValueError(
                f"Cada ventana debe ser una tupla (wl_min, wl_max), recibido: {win!r}."
            )
        w0, w1 = float(win[0]), float(win[1])
        low, high = min(w0, w1), max(w0, w1)
        mask |= (wl_1d >= low) & (wl_1d <= high)
    return mask


def correct_baseline(
    wl: Union[np.ndarray, Sequence[float]],
    I: Union[np.ndarray, Sequence[float]],
    method: BaselineMethod = "polynomial",
    degree: int = 1,
    windows: Optional[Sequence[Tuple[float, float]]] = None,
    *,
    spectral_axis: Optional[int] = None,
    return_baseline: bool = False,
) -> Union[np.ndarray, BaselineCorrectionResult]:
    """
    Estima y sustrae la línea de base continua $B(\\lambda)$ de un espectro o conjunto de réplicas:

    $$I_{\\text{corr}}(\\lambda) = I(\\lambda) - B(\\lambda), \\qquad B(\\lambda) = \\sum_{k=0}^{d} c_k \\lambda^k$$

    Modos soportados (`method`):
    - `"polynomial"`: ajusta un polinomio de grado `degree` sobre todo el eje $\\lambda$ (o restringido
      a `windows` si se proporciona).
    - `"window"`: ajusta la línea de base exclusivamente sobre los puntos pertenecientes a las
      ventanas libres de picos `windows = [(wl_min_1, wl_max_1), ...]`, interpolando/evaluando el
      continuo bajo los picos de emisión o absorción.

    Parámetros:
        wl: Vector 1D de longitudes de onda [nm]. No se modifica.
        I: Array 1D o 2D de intensidades [counts, cps, absorbance]. No se modifica.
        method: `"polynomial"` o `"window"`.
        degree: Grado del polinomio de línea de base ($d \\ge 0$, por defecto `1`).
        windows: Secuencia de intervalos `(wl_ini, wl_end)` [nm] libres de líneas espectrales.
            Obligatorio cuando `method="window"`.
        spectral_axis: Eje de `I` correspondiente a `wl` (autodetectado si es `None`).
        return_baseline: Si es `True`, devuelve `BaselineCorrectionResult(corrected_intensities, baseline, config)`.

    Devuelve:
        Nuevo `np.ndarray` (`float64`) con la misma forma que `I`, o `BaselineCorrectionResult`.
    """
    if method not in ("polynomial", "window"):
        raise ValueError(f"Método de línea de base desconocido: {method!r}. Use 'polynomial' o 'window'.")
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError(f"El grado polinómico 'degree' debe ser un entero >= 0, recibido: {degree!r}.")

    wl_1d = _prepare_1d_axis(wl, name="wl")
    I_copy = np.array(I, dtype=np.float64, copy=True)
    spec_ax = _infer_spectral_axis(I_copy, wl_1d.size, explicit_axis=spectral_axis)

    if method == "window" and windows is None:
        raise ValueError(
            "El método 'window' requiere especificar al menos una ventana libre de picos en 'windows'."
        )

    if windows is not None:
        fit_mask = _build_window_mask(wl_1d, windows)
    else:
        fit_mask = np.ones(wl_1d.size, dtype=bool)

    n_fit = int(np.count_nonzero(fit_mask))
    if n_fit < degree + 1:
        raise ValueError(
            f"Puntos de ajuste insuficientes ({n_fit}) para ajustar un polinomio de grado {degree} "
            f"(se requieren al menos {degree + 1} puntos)."
        )

    wl_fit = wl_1d[fit_mask]

    I_moved = np.moveaxis(I_copy, spec_ax, -1)
    leading_shape = I_moved.shape[:-1]
    flat_2d = I_moved.reshape(-1, wl_1d.size)

    baseline_flat = np.empty_like(flat_2d, dtype=np.float64)
    corrected_flat = np.empty_like(flat_2d, dtype=np.float64)

    for row_idx in range(flat_2d.shape[0]):
        y_row = flat_2d[row_idx]
        y_fit = y_row[fit_mask]
        finite_mask = np.isfinite(y_fit)
        if np.count_nonzero(finite_mask) < degree + 1:
            raise ValueError(
                f"Puntos finitos insuficientes en la fila {row_idx} para ajustar línea de base de grado {degree}."
            )
        poly = Polynomial.fit(wl_fit[finite_mask], y_fit[finite_mask], deg=degree)
        base_row = np.asarray(poly(wl_1d), dtype=np.float64)
        baseline_flat[row_idx, :] = base_row
        corrected_flat[row_idx, :] = y_row - base_row

    baseline_out = np.moveaxis(baseline_flat.reshape(*leading_shape, wl_1d.size), -1, spec_ax).copy()
    corrected_out = np.moveaxis(corrected_flat.reshape(*leading_shape, wl_1d.size), -1, spec_ax).copy()

    if return_baseline:
        return BaselineCorrectionResult(
            corrected_intensities=corrected_out,
            baseline=baseline_out,
            config={
                "method": method,
                "degree": degree,
                "windows": list(windows) if windows is not None else None,
                "fit_points": n_fit,
                "total_points": int(wl_1d.size),
                "spectral_axis": spec_ax,
            },
        )
    return corrected_out


# ──────────────────────────────────────────────────────────────────────────────
# 3. Relación Señal/Ruido Óptica (SNR) y Estadísticos de Fondo
# ──────────────────────────────────────────────────────────────────────────────


def compute_optical_snr(
    wl: Union[np.ndarray, Sequence[float]],
    I: Union[np.ndarray, Sequence[float]],
    signal_window: Tuple[float, float],
    background_window: Tuple[float, float],
    *,
    convention: SNRConvention = "mean",
    ddof: int = 1,
    spectral_axis: Optional[int] = None,
) -> OpticalSNRResult:
    """
    Calcula la Relación Señal/Ruido (SNR) óptica, la media de fondo $\\overline{\\text{bkg}}$,
    la desviación estándar del fondo $\\sigma_{\\text{bkg}}$ y el ruido cuadrático (*shot noise*)
    $\\sqrt{\\sigma_{\\text{bkg}}}$ conforme a `docs/operations.md` (§2.1 y §2.2).

    Formulación matemática:
    1. En la ventana de fondo `background_window` $= [\\lambda_{\\text{ini, bkg}}, \\lambda_{\\text{end, bkg}}]$:
       $$\\overline{\\text{bkg}} = \\frac{1}{N_{\\text{bkg}}} \\sum_{j \\in \\text{bkg}} I(\\lambda_j)$$
       $$\\sigma_{\\text{bkg}} = \\sqrt{\\frac{1}{N_{\\text{bkg}} - \\text{ddof}} \\sum_{j \\in \\text{bkg}} \\left(I(\\lambda_j) - \\overline{\\text{bkg}}\\right)^2}$$
       $$\\text{shot\\_noise} = \\sqrt{\\sigma_{\\text{bkg}}}$$
    2. En la ventana de señal `signal_window` $= [\\lambda_{\\text{ini, sig}}, \\lambda_{\\text{end, sig}}]$:
       $$I_{\\text{neto}}(\\lambda) = I(\\lambda) - \\overline{\\text{bkg}}$$
       - Si `convention="mean"` (definición por defecto de `docs/operations.md` §2.2):
         $$\\text{SNR} = \\frac{\\overline{I}_{\\text{neto}}}{\\sigma_{\\text{bkg}}}$$
       - Si `convention="peak"` (altura neta de pico sobre desviación típica del fondo):
         $$\\text{SNR} = \\frac{\\max_{\\lambda \\in \\text{sig}} I_{\\text{neto}}(\\lambda)}{\\sigma_{\\text{bkg}}}$$

    Parámetros:
        wl: Vector 1D de longitudes de onda [nm]. No se modifica.
        I: Array 1D o 2D de intensidades [counts, cps]. No se modifica.
        signal_window: Tupla `(wl_min, wl_max)` [nm] que delimita la región analítica de la línea/señal.
        background_window: Tupla `(wl_min, wl_max)` [nm] que delimita una región limpia de fondo.
        convention: `"mean"` ($\\overline{I}_{\\text{neto}} / \\sigma_{\\text{bkg}}$) o `"peak"`
            ($I_{\\text{neto, max}} / \\sigma_{\\text{bkg}}$). Ambas quedan registradas en el resultado
            (`.snr_mean` y `.snr_peak`).
        ddof: Grados de libertad delta para $\\sigma_{\\text{bkg}}$ (por defecto `1`, desviación muestral).
        spectral_axis: Eje de `I` correspondiente a `wl` (autodetectado si es `None`).

    Devuelve:
        Instancia inmutable `OpticalSNRResult` (accesible por atributos, diccionario o 4-tupla).
    """
    if convention not in ("mean", "peak"):
        raise ValueError(f"Convención de SNR inválida: {convention!r}. Use 'mean' o 'peak'.")

    wl_1d = _prepare_1d_axis(wl, name="wl")
    I_copy = np.array(I, dtype=np.float64, copy=True)
    spec_ax = _infer_spectral_axis(I_copy, wl_1d.size, explicit_axis=spectral_axis)

    sig_mask = _build_window_mask(wl_1d, [signal_window])
    bkg_mask = _build_window_mask(wl_1d, [background_window])

    n_sig = int(np.count_nonzero(sig_mask))
    n_bkg = int(np.count_nonzero(bkg_mask))
    if n_sig < 1:
        raise ValueError(
            f"La ventana de señal {signal_window} no contiene ningún punto del eje espectral "
            f"[{float(wl_1d.min()):.6g}, {float(wl_1d.max()):.6g}]."
        )
    if n_bkg <= ddof:
        raise ValueError(
            f"La ventana de fondo {background_window} contiene {n_bkg} puntos; "
            f"se requieren al menos {ddof + 1} puntos para calcular sigma_bkg con ddof={ddof}."
        )

    I_moved = np.moveaxis(I_copy, spec_ax, -1)
    sig_slice = I_moved[..., sig_mask]
    bkg_slice = I_moved[..., bkg_mask]

    bkg_mean_arr = np.nanmean(bkg_slice, axis=-1)
    bkg_std_arr = np.nanstd(bkg_slice, axis=-1, ddof=ddof)
    shot_noise_arr = np.sqrt(np.maximum(bkg_std_arr, 0.0))

    net_sig = sig_slice - np.expand_dims(bkg_mean_arr, axis=-1)
    net_mean_arr = np.nanmean(net_sig, axis=-1)
    net_peak_arr = np.nanmax(net_sig, axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        snr_mean_arr = np.where(bkg_std_arr > 0.0, net_mean_arr / bkg_std_arr, np.nan)
        snr_peak_arr = np.where(bkg_std_arr > 0.0, net_peak_arr / bkg_std_arr, np.nan)

    selected_snr_arr = snr_mean_arr if convention == "mean" else snr_peak_arr

    is_1d = I_copy.ndim == 1
    def _unwrap(arr: np.ndarray) -> Union[float, np.ndarray]:
        return float(arr.item()) if is_1d else np.asarray(arr, dtype=np.float64).copy()

    return OpticalSNRResult(
        snr=_unwrap(selected_snr_arr),
        background_mean=_unwrap(bkg_mean_arr),
        background_std=_unwrap(bkg_std_arr),
        shot_noise=_unwrap(shot_noise_arr),
        snr_mean=_unwrap(snr_mean_arr),
        snr_peak=_unwrap(snr_peak_arr),
        net_signal_mean=_unwrap(net_mean_arr),
        net_signal_peak=_unwrap(net_peak_arr),
        config={
            "signal_window": (float(min(signal_window)), float(max(signal_window))),
            "background_window": (float(min(background_window)), float(max(background_window))),
            "convention": convention,
            "ddof": ddof,
            "n_signal_points": n_sig,
            "n_background_points": n_bkg,
            "spectral_axis": spec_ax,
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# 4. Estabilidad entre Réplicas: RSD = std / mean
# ──────────────────────────────────────────────────────────────────────────────


def compute_replicate_rsd(
    I: Union[np.ndarray, Sequence[float]],
    axis: int = -1,
    *,
    ddof: int = 1,
    zero_tol: float = 1e-15,
) -> ReplicateRSDResult:
    """
    Evalúa la estabilidad instrumental entre réplicas calculando la Desviación Estándar Relativa
    ($\\text{RSD} = \\text{std} / \\text{mean}$) punto a punto y sus estadísticos globales (mediana y media):

    $$\\text{RSD}(\\lambda_k) = \\begin{cases} \\dfrac{\\sigma_I(\\lambda_k)}{\\mu_I(\\lambda_k)} & \\text{si } |\\mu_I(\\lambda_k)| > \\text{zero\\_tol} \\\\ \\text{NaN} & \\text{en caso contrario} \\end{cases}$$

    Parámetros:
        I: Matriz o tensor de intensidades con múltiples réplicas (ej. `(N_wl, N_replicas)` con
            `axis=-1` o `(N_replicas, N_wl)` con `axis=0`). No se modifica.
        axis: Eje que indexa las réplicas (por defecto `-1`).
        ddof: Grados de libertad delta para `np.nanstd` (por defecto `1`, desviación estándar muestral).
        zero_tol: Umbral absoluto bajo el cual la media se considera nula y produce `np.nan`.

    Devuelve:
        Instancia inmutable `ReplicateRSDResult` con `pointwise_rsd`, `median_rsd`, `mean_rsd`,
        `mean_intensity`, `std_intensity` y `config`.
    """
    I_copy = np.array(I, dtype=np.float64, copy=True)
    if I_copy.ndim < 1:
        raise ValueError("El array 'I' para compute_replicate_rsd debe tener al menos 1 dimensión.")

    norm_axis = axis if axis >= 0 else I_copy.ndim + axis
    if norm_axis < 0 or norm_axis >= I_copy.ndim:
        raise ValueError(f"axis={axis} fuera de rango para array con ndim={I_copy.ndim}.")

    n_replicates = I_copy.shape[norm_axis]
    if n_replicates <= ddof:
        raise ValueError(
            f"Se requieren al menos {ddof + 1} réplicas a lo largo de axis={axis} "
            f"(recibido shape={I_copy.shape}, n_replicates={n_replicates})."
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_I = np.asarray(np.nanmean(I_copy, axis=norm_axis), dtype=np.float64)
        std_I = np.asarray(np.nanstd(I_copy, axis=norm_axis, ddof=ddof), dtype=np.float64)
        valid_denom = np.isfinite(mean_I) & (np.abs(mean_I) > zero_tol)
        pointwise_rsd = np.where(valid_denom, std_I / mean_I, np.nan)

    pointwise_rsd = np.asarray(pointwise_rsd, dtype=np.float64)
    finite_rsd = pointwise_rsd[np.isfinite(pointwise_rsd)]

    if finite_rsd.size > 0:
        median_rsd = float(np.median(finite_rsd))
        mean_rsd = float(np.mean(finite_rsd))
    else:
        median_rsd = float("nan")
        mean_rsd = float("nan")

    return ReplicateRSDResult(
        pointwise_rsd=pointwise_rsd,
        median_rsd=median_rsd,
        mean_rsd=mean_rsd,
        mean_intensity=mean_I,
        std_intensity=std_I,
        config={
            "axis": axis,
            "normalized_axis": norm_axis,
            "ddof": ddof,
            "zero_tol": zero_tol,
            "num_replicates": int(n_replicates),
            "valid_points": int(finite_rsd.size),
            "total_points": int(pointwise_rsd.size),
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# 5. Eficiencia de Red de Difracción (Curvas Reales PRINCETON/ 2400 y 3600 l/mm)
# ──────────────────────────────────────────────────────────────────────────────


def _normalize_grating_l_mm(grating_l_mm: Union[int, float, str]) -> int:
    """Extrae el valor entero en líneas/mm (ej. 2400 o 3600) a partir de int, float o string."""
    if isinstance(grating_l_mm, bool):
        raise ValueError("grating_l_mm no acepta valores booleanos.")
    if isinstance(grating_l_mm, (int, float, np.number)):
        val = int(round(float(grating_l_mm)))
        if val <= 0:
            raise ValueError(f"grating_l_mm debe ser positivo, recibido: {grating_l_mm!r}.")
        return val
    if isinstance(grating_l_mm, str):
        match = re.search(r"(\d+)", grating_l_mm.strip())
        if match:
            return int(match.group(1))
    raise ValueError(f"Formato de grating_l_mm inválido: {grating_l_mm!r}.")


def _resolve_princeton_dir(princeton_dir: Union[str, Path]) -> Path:
    """Resuelve el directorio `PRINCETON/` de forma segura tanto desde CWD como desde la raíz del repo."""
    candidate = Path(princeton_dir)
    if candidate.is_dir():
        return candidate.resolve()
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.is_dir():
        return repo_candidate.resolve()
    raise FileNotFoundError(
        f"Directorio de curvas de eficiencia no encontrado: {princeton_dir!r} "
        f"(buscado en {candidate} y {repo_candidate})."
    )


def load_grating_efficiency(
    grating_l_mm: Union[int, float, str],
    princeton_dir: Union[str, Path] = "PRINCETON",
) -> GratingEfficiencyCurve:
    """
    Lee de forma inmutable la curva real de eficiencia espectral de red de difracción desde
    `PRINCETON/{grating_l_mm}l_mm.txt` (redes de `2400` y `3600` l/mm).

    No modifica jamás los archivos en `PRINCETON/`.

    Parámetros:
        grating_l_mm: Densidad de líneas por milímetro (`2400`, `3600`, `"2400l_mm"`, etc.).
        princeton_dir: Ruta al directorio `PRINCETON/`.

    Devuelve:
        `GratingEfficiencyCurve(grating_l_mm, wl, efficiency, source_path)`, que también puede
        desempaquetarse directamente como `wl_eff, eff = load_grating_efficiency(2400)`.
    """
    grating_int = _normalize_grating_l_mm(grating_l_mm)
    base_dir = _resolve_princeton_dir(princeton_dir)
    curve_file = base_dir / f"{grating_int}l_mm.txt"

    if not curve_file.is_file():
        available = sorted(p.name for p in base_dir.glob("*l_mm.txt"))
        raise ValueError(
            f"No existe curva de eficiencia para la red de {grating_int} l/mm en {base_dir}. "
            f"Archivos disponibles: {available}."
        )

    raw_data = np.loadtxt(curve_file, delimiter=",", skiprows=1, dtype=np.float64)
    if raw_data.ndim != 2 or raw_data.shape[1] < 2:
        raise ValueError(f"Formato inválido en curva de eficiencia {curve_file}.")

    wl_curve = np.array(raw_data[:, 0], dtype=np.float64, copy=True)
    eff_curve = np.array(raw_data[:, 1], dtype=np.float64, copy=True)

    # Ordenar si fuese necesario garantizando monotonía estricta
    if np.any(np.diff(wl_curve) <= 0.0):
        order = np.argsort(wl_curve)
        wl_curve = wl_curve[order]
        eff_curve = eff_curve[order]
        _, unique_idx = np.unique(wl_curve, return_index=True)
        wl_curve = wl_curve[unique_idx]
        eff_curve = eff_curve[unique_idx]

    return GratingEfficiencyCurve(
        grating_l_mm=grating_int,
        wl=wl_curve,
        efficiency=eff_curve,
        source_path=curve_file,
    )


def apply_grating_efficiency_correction(
    wl: Union[np.ndarray, Sequence[float]],
    I: Union[np.ndarray, Sequence[float]],
    grating_l_mm: Union[int, float, str],
    *,
    princeton_dir: Union[str, Path] = "PRINCETON",
    method: Union[ContinuousMethod, ResampleStrategy] = "pchip",
    out_of_bounds_policy: OutOfBoundsPolicy = "nan_mask",
    min_efficiency: float = 1e-6,
    spectral_axis: Optional[int] = None,
    return_details: bool = False,
) -> Union[np.ndarray, GratingCorrectionResult]:
    """
    Corrige la respuesta espectral de un espectro o conjunto de espectros dividiendo por la
    eficiencia interpolada $\\eta(\\lambda)$ de la red de difracción (`2400` o `3600` l/mm):

    $$I_{\\text{corr}}(\\lambda) = \\frac{I(\\lambda)}{\\eta(\\lambda)}$$

    Utiliza internamente `SpectralGridResampler` para interpolar $\\eta(\\lambda)$ sobre el eje
    medido `wl`, respetando la prohibición de extrapolación silenciosa fuera del rango calibrado
    de la red (`200–700 nm` para 2400 l/mm; `200–500 nm` para 3600 l/mm).

    Parámetros:
        wl: Vector 1D de longitudes de onda medidas [nm]. No se modifica.
        I: Array 1D, 2D o 3D de intensidades medidas [counts, cps]. No se modifica.
        grating_l_mm: Densidad de la red de difracción (`2400` o `3600` l/mm).
        princeton_dir: Directorio donde residen `2400l_mm.txt` y `3600l_mm.txt`.
        method: Estrategia de interpolación continua (`"pchip"`, `"cubic_spline"`, `"linear"`).
        out_of_bounds_policy: Política fuera del rango calibrado de la curva de eficiencia
            (`"nan_mask"`, `"clip_overlap"` o `"raise"`).
        min_efficiency: Umbral mínimo de eficiencia para evitar amplificación divergente por cero.
        spectral_axis: Eje de `I` correspondiente a `wl` (autodetectado si es `None`).
        return_details: Si es `True`, devuelve `GratingCorrectionResult`; si es `False`, devuelve
            directamente el `np.ndarray` de intensidades corregidas.

    Devuelve:
        `np.ndarray` (`float64`) de intensidades corregidas, o `GratingCorrectionResult`.
    """
    wl_1d = _prepare_1d_axis(wl, name="wl")
    I_copy = np.array(I, dtype=np.float64, copy=True)
    spec_ax = _infer_spectral_axis(I_copy, wl_1d.size, explicit_axis=spectral_axis)

    curve = load_grating_efficiency(grating_l_mm, princeton_dir=princeton_dir)

    # Soportar wl_1d decreciente al consultar el interpolador
    is_decreasing = bool(np.all(np.diff(wl_1d) < 0.0))
    wl_query = wl_1d[::-1].copy() if is_decreasing else wl_1d.copy()

    resampler = SpectralGridResampler(
        target_wl=wl_query,
        method=method,
        axis_type="wavelength",
        out_of_bounds_policy=out_of_bounds_policy,
        enable_cache=False,
    )
    resampled_eff = resampler.resample(curve.wl, curve.efficiency)

    eff_interp = resampled_eff.intensities
    valid_mask = resampled_eff.valid_mask
    target_wl_out = resampled_eff.target_wl

    if is_decreasing:
        eff_interp = eff_interp[::-1].copy()
        valid_mask = valid_mask[::-1].copy()
        target_wl_out = target_wl_out[::-1].copy()

    I_moved = np.moveaxis(I_copy, spec_ax, -1)
    if out_of_bounds_policy == "clip_overlap":
        in_bounds_orig = (wl_1d >= float(curve.wl[0])) & (wl_1d <= float(curve.wl[-1]))
        I_moved = I_moved[..., in_bounds_orig]

    with np.errstate(divide="ignore", invalid="ignore"):
        safe_eff = np.where(
            np.isfinite(eff_interp) & (eff_interp >= min_efficiency),
            eff_interp,
            np.nan,
        )
        corrected_moved = I_moved / safe_eff

    corrected_out = np.moveaxis(corrected_moved, -1, spec_ax).copy()

    if return_details:
        return GratingCorrectionResult(
            corrected_intensities=corrected_out,
            interpolated_efficiency=eff_interp,
            valid_mask=valid_mask,
            target_wl=target_wl_out,
            config={
                "grating_l_mm": curve.grating_l_mm,
                "source_file": str(curve.source_path.name),
                "method": resampler.method,
                "out_of_bounds_policy": out_of_bounds_policy,
                "min_efficiency": min_efficiency,
                "curve_wl_min": float(curve.wl[0]),
                "curve_wl_max": float(curve.wl[-1]),
                "valid_points": int(np.count_nonzero(valid_mask)),
            },
        )
    return corrected_out
