"""
Motor de remuestreo seguro en rejilla espectral (`SpectralGridResampler`) mediante patrón Strategy.

Cumple las reglas de seguridad de `docs/operations.md` y `docs/agents.md`:
1. Inmutabilidad funcional: ningún método modifica los arrays de entrada (`wl`, `I`, `target_wl`).
2. Cero acoplamiento con UI o visualización (prohibido importar `matplotlib` o `streamlit`).
3. Prohibición de extrapolación silenciosa fuera de `[wl.min(), wl.max()]` mediante política explícita
   (`out_of_bounds_policy`: `"nan_mask"`, `"clip_overlap"`, `"raise"`).
4. Bloqueo de seguridad: prohibido aplicar interpolación continua sobre `axis_type == "mass_charge"`
   (reservado para `MassBinningStrategy` en la v2 de Espectrometría de Masas).
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from spectral.models.canonical_metadata import AxisType, compute_axis_id

ContinuousMethod = Literal["linear", "cubic_spline", "pchip"]
OutOfBoundsPolicy = Literal["nan_mask", "clip_overlap", "raise"]

OPTICAL_CONTINUOUS_AXIS_TYPES: Tuple[str, ...] = ("wavelength", "wavenumber", "energy")


# ──────────────────────────────────────────────────────────────────────────────
# Contenedor Inmutable de Resultado de Remuestreo
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ResampledSpectrum:
    """
    Contenedor inmutable con el resultado trazable de remuestrear un espectro o lote de espectros.

    Atributos:
        target_wl: Vector 1D de longitudes de onda (o eje espectral) de la rejilla destino [nm, cm-1, eV].
        intensities: Tensor de intensidades remuestreadas alineadas con `target_wl`.
        valid_mask: Máscara booleana 1D (`shape == target_wl.shape`) que indica qué puntos de
            `target_wl` caen dentro del soporte espectral medido originalmente `[wl.min(), wl.max()]`.
        config: Diccionario serializable con la configuración completa y trazabilidad del remuestreo.
    """

    target_wl: np.ndarray
    intensities: np.ndarray
    valid_mask: np.ndarray
    config: Dict[str, Any] = field(default_factory=dict)

    def copy(self) -> ResampledSpectrum:
        """Devuelve una copia profunda defensiva del contenedor y sus arrays."""
        return ResampledSpectrum(
            target_wl=np.array(self.target_wl, dtype=np.float64, copy=True),
            intensities=np.array(self.intensities, dtype=np.float64, copy=True),
            valid_mask=np.array(self.valid_mask, dtype=bool, copy=True),
            config=dict(self.config),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Patrón Strategy para Remuestreo Espectral (`ResampleStrategy`)
# ──────────────────────────────────────────────────────────────────────────────


class ResampleStrategy(ABC):
    """
    Interfaz abstracta (Patrón Strategy) para algoritmos de remuestreo espectral.

    En v1 (Espectroscopía Óptica) se implementan estrategias continuas sobre ejes
    ópticos (`wavelength`, `wavenumber`, `energy`).
    En v2 (Espectrometría de Masas) se extenderá con `MassBinningStrategy` para `mass_charge`.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Identificador canónico de la estrategia de remuestreo."""

    @property
    def supported_axis_types(self) -> Tuple[str, ...]:
        """Tipos de eje físico admitidos por esta estrategia."""
        return OPTICAL_CONTINUOUS_AXIS_TYPES

    def validate_axis_type(self, axis_type: str) -> None:
        """
        Verifica que el tipo de eje sea compatible con la estrategia.
        Bloquea explícitamente `mass_charge` en estrategias de interpolación continua.
        """
        if axis_type == "mass_charge":
            raise ValueError(
                f"Operación prohibida: la estrategia de interpolación continua '{self.name}' "
                "no puede aplicarse sobre axis_type='mass_charge'. Los espectros de masas "
                "requieren integración por bines (reservado para MassBinningStrategy en v2)."
            )
        if axis_type not in self.supported_axis_types:
            raise ValueError(
                f"axis_type={axis_type!r} no soportado por la estrategia '{self.name}'. "
                f"Ejes admitidos: {self.supported_axis_types}."
            )

    @abstractmethod
    def interpolate_1d(
        self,
        wl_sorted: np.ndarray,
        intensities_sorted: np.ndarray,
        target_wl_valid: np.ndarray,
    ) -> np.ndarray:
        """
        Evalúa la interpolación 1D sobre puntos `target_wl_valid` garantizados dentro de
        `[wl_sorted[0], wl_sorted[-1]]`.

        Parámetros:
            wl_sorted: Vector 1D `float64` estrictamente creciente con las coordenadas origen.
            intensities_sorted: Vector 1D `float64` con las intensidades correspondientes a `wl_sorted`.
            target_wl_valid: Vector 1D `float64` de puntos destino dentro del soporte medido.

        Devuelve:
            Nuevo vector 1D `float64` con las intensidades interpoladas en `target_wl_valid`.
        """


class LinearInterpolateStrategy(ResampleStrategy):
    """
    Interpolación lineal continua por tramos:
    $$I(\\lambda) = I_k + \\frac{I_{k+1} - I_k}{\\lambda_{k+1} - \\lambda_k} (\\lambda - \\lambda_k)$$
    para $\\lambda \\in [\\lambda_k, \\lambda_{k+1}]$.
    """

    @property
    def name(self) -> str:
        return "linear"

    def interpolate_1d(
        self,
        wl_sorted: np.ndarray,
        intensities_sorted: np.ndarray,
        target_wl_valid: np.ndarray,
    ) -> np.ndarray:
        if target_wl_valid.size == 0:
            return np.empty(0, dtype=np.float64)
        return np.asarray(
            np.interp(target_wl_valid, wl_sorted, intensities_sorted),
            dtype=np.float64,
        )


class CubicSplineStrategy(ResampleStrategy):
    """
    Interpolación mediante spline cúbico natural/not-a-knot ($C^2$ continuo) sin extrapolación.
    Adecuada para espectros continuos suaves (fluorescencia molecular, lámparas halógenas).
    """

    @property
    def name(self) -> str:
        return "cubic_spline"

    def interpolate_1d(
        self,
        wl_sorted: np.ndarray,
        intensities_sorted: np.ndarray,
        target_wl_valid: np.ndarray,
    ) -> np.ndarray:
        if target_wl_valid.size == 0:
            return np.empty(0, dtype=np.float64)
        spline = CubicSpline(wl_sorted, intensities_sorted, bc_type="not-a-knot", extrapolate=False)
        return np.asarray(spline(target_wl_valid), dtype=np.float64)


class PchipStrategy(ResampleStrategy):
    """
    Interpolación Cúbica Hermítica Monótona por Tramos (PCHIP - Piecewise Cubic Hermite
    Interpolating Polynomial) vía `scipy.interpolate.PchipInterpolator`.

    Preserva la monotonía local y evita sobreimpulsos artificiales (oscilaciones de Runge)
    en líneas de emisión atómica estrechas o lámparas de calibración (Hg-Ar, Ne).
    """

    @property
    def name(self) -> str:
        return "pchip"

    def interpolate_1d(
        self,
        wl_sorted: np.ndarray,
        intensities_sorted: np.ndarray,
        target_wl_valid: np.ndarray,
    ) -> np.ndarray:
        if target_wl_valid.size == 0:
            return np.empty(0, dtype=np.float64)
        interpolator = PchipInterpolator(wl_sorted, intensities_sorted, extrapolate=False)
        return np.asarray(interpolator(target_wl_valid), dtype=np.float64)


class MassBinningStrategy(ResampleStrategy):
    """
    Punto de extensión reservado para la v2 (Espectrometría de Masas: cuadrupolo y ToF),
    donde las intensidades en ejes discretos `mass_charge` ($m/z$) se integran conservativamente
    por bines en lugar de interpolarse de forma continua.
    """

    @property
    def name(self) -> str:
        return "mass_binning"

    @property
    def supported_axis_types(self) -> Tuple[str, ...]:
        return ("mass_charge",)

    def validate_axis_type(self, axis_type: str) -> None:
        if axis_type != "mass_charge":
            raise ValueError(
                f"MassBinningStrategy está reservada exclusivamente para axis_type='mass_charge', "
                f"recibido: {axis_type!r}."
            )

    def interpolate_1d(
        self,
        wl_sorted: np.ndarray,
        intensities_sorted: np.ndarray,
        target_wl_valid: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError(
            "MassBinningStrategy está reservada para la v2 (Espectrometría de Masas)."
        )


_STRATEGY_REGISTRY: Dict[str, ResampleStrategy] = {
    "linear": LinearInterpolateStrategy(),
    "cubic_spline": CubicSplineStrategy(),
    "pchip": PchipStrategy(),
}


def get_resample_strategy(method: Union[str, ResampleStrategy]) -> ResampleStrategy:
    """
    Resuelve y devuelve una instancia de `ResampleStrategy` a partir de su nombre o instancia.
    """
    if isinstance(method, ResampleStrategy):
        return method
    if not isinstance(method, str):
        raise TypeError(f"El método de remuestreo debe ser str o ResampleStrategy, recibido: {type(method)!r}")
    key = method.strip().lower()
    if key not in _STRATEGY_REGISTRY:
        raise ValueError(
            f"Método de remuestreo desconocido: {method!r}. "
            f"Opciones válidas en v1: {tuple(_STRATEGY_REGISTRY.keys())}."
        )
    return _STRATEGY_REGISTRY[key]


# ──────────────────────────────────────────────────────────────────────────────
# Validación y Preparación Inmutable de Ejes e Intensidades
# ──────────────────────────────────────────────────────────────────────────────


def _prepare_1d_axis(wl: Union[np.ndarray, Sequence[float]], name: str = "wl") -> np.ndarray:
    """
    Valida y devuelve una copia 1D `float64` del eje espectral sin mutar la entrada.
    Si recibe una matriz 2D `(N, 1)` o `(N, M)` con columnas idénticas, extrae la primera columna.
    """
    arr = np.array(wl, dtype=np.float64, copy=True)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            arr = arr[:, 0].copy()
        elif arr.shape[0] == 1:
            arr = arr[0, :].copy()
        elif np.allclose(arr, arr[:, :1], equal_nan=True):
            arr = arr[:, 0].copy()
        else:
            raise ValueError(
                f"El eje '{name}' es 2D con columnas distintas (shape={arr.shape}); "
                "proporcione un vector 1D para el eje espectral."
            )
    elif arr.ndim != 1:
        raise ValueError(f"El eje '{name}' debe ser 1D, recibido shape={arr.shape}.")

    if arr.size < 2:
        raise ValueError(f"El eje '{name}' debe contener al menos 2 puntos, recibido size={arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"El eje '{name}' contiene valores no finitos (NaN o Inf).")
    return arr


def _sort_and_validate_strictly_monotonic(
    wl_1d: np.ndarray,
    intensities: np.ndarray,
    spectral_axis: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Garantiza que `wl_1d` sea estrictamente creciente, ordenando copias de `wl_1d` e `intensities`
    si el eje original era estrictamente decreciente. Lanza `ValueError` si existen valores duplicados
    o desordenados no monótonos.
    """
    diffs = np.diff(wl_1d)
    if np.all(diffs > 0.0):
        return wl_1d, intensities
    if np.all(diffs < 0.0):
        wl_rev = wl_1d[::-1].copy()
        intensities_rev = np.flip(intensities, axis=spectral_axis).copy()
        return wl_rev, intensities_rev

    # Verificar si hay duplicados exactos o no monotonía
    order = np.argsort(wl_1d)
    wl_sorted = wl_1d[order]
    if np.any(np.diff(wl_sorted) <= 0.0):
        raise ValueError(
            "El eje espectral 'wl' contiene longitudes de onda duplicadas; "
            "la interpolación requiere coordenadas estrictamente únicas."
        )
    intensities_sorted = np.take(intensities, order, axis=spectral_axis)
    return wl_sorted, intensities_sorted


def _infer_spectral_axis(intensities: np.ndarray, n_wl: int, explicit_axis: Optional[int] = None) -> int:
    """
    Determina qué eje de `intensities` corresponde al eje espectral de longitud `n_wl`.
    """
    ndim = intensities.ndim
    if ndim == 0:
        raise ValueError("El array de intensidades 'I' no puede ser escalar (0D).")

    if explicit_axis is not None:
        norm_axis = explicit_axis if explicit_axis >= 0 else ndim + explicit_axis
        if norm_axis < 0 or norm_axis >= ndim:
            raise ValueError(f"spectral_axis={explicit_axis} fuera de rango para ndim={ndim}.")
        if intensities.shape[norm_axis] != n_wl:
            raise ValueError(
                f"Dimensión en spectral_axis={explicit_axis} ({intensities.shape[norm_axis]}) "
                f"no coincide con len(wl) ({n_wl})."
            )
        return norm_axis

    if ndim == 1:
        if intensities.shape[0] != n_wl:
            raise ValueError(
                f"Longitud de 'I' ({intensities.shape[0]}) no coincide con len(wl) ({n_wl})."
            )
        return 0

    # Para arrays 2D/3D: priorizar el último eje si coincide con n_wl, o el eje 0 (convención SpectralData 2D)
    if intensities.shape[-1] == n_wl and intensities.shape[0] != n_wl:
        return ndim - 1
    if intensities.shape[0] == n_wl and intensities.shape[-1] != n_wl:
        return 0
    if intensities.shape[-1] == n_wl:
        return ndim - 1

    for ax, dim in enumerate(intensities.shape):
        if dim == n_wl:
            return ax

    raise ValueError(
        f"Ninguna dimensión de 'I' (shape={intensities.shape}) coincide con len(wl) ({n_wl})."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Clase Principal: SpectralGridResampler
# ──────────────────────────────────────────────────────────────────────────────


class SpectralGridResampler:
    """
    Remuestreador seguro de rejilla espectral para espectros ópticos continuos (v1).

    Soporta:
    - Estrategias continuas: `"linear"`, `"cubic_spline"`, `"pchip"` (o instancias de `ResampleStrategy`).
    - Políticas explícitas fuera de soporte (`out_of_bounds_policy`):
      * `"nan_mask"`: conserva todo `target_wl`, asignando `np.nan` fuera de `[wl.min(), wl.max()]`
        y registrando `valid_mask` booleana.
      * `"clip_overlap"`: recorta `target_wl` e `intensities` exclusivamente a los puntos dentro
        de `[wl.min(), wl.max()]`.
      * `"raise"`: lanza `ValueError` si algún punto de `target_wl` cae fuera de `[wl.min(), wl.max()]`.
    - Caché en memoria opcional indexada por hash SHA-256 de las entradas para acelerar épocas de ML.
    """

    def __init__(
        self,
        target_wl: Optional[Union[np.ndarray, Sequence[float]]] = None,
        *,
        wl_min: Optional[float] = None,
        wl_max: Optional[float] = None,
        num_points: Optional[int] = None,
        method: Union[ContinuousMethod, ResampleStrategy] = "pchip",
        axis_type: AxisType = "wavelength",
        out_of_bounds_policy: OutOfBoundsPolicy = "nan_mask",
        enable_cache: bool = True,
    ) -> None:
        self._strategy: ResampleStrategy = get_resample_strategy(method)
        self._strategy.validate_axis_type(axis_type)

        if out_of_bounds_policy not in ("nan_mask", "clip_overlap", "raise"):
            raise ValueError(
                f"out_of_bounds_policy inválida: {out_of_bounds_policy!r}. "
                "Use 'nan_mask', 'clip_overlap' o 'raise'."
            )

        self._axis_type: AxisType = axis_type
        self._out_of_bounds_policy: OutOfBoundsPolicy = out_of_bounds_policy
        self._enable_cache: bool = bool(enable_cache)
        self._cache: Dict[str, ResampledSpectrum] = {}
        self._cache_hits: int = 0
        self._cache_misses: int = 0

        if target_wl is not None:
            grid = _prepare_1d_axis(target_wl, name="target_wl")
            if np.any(np.diff(grid) <= 0.0):
                raise ValueError("El grid destino 'target_wl' debe ser estrictamente creciente.")
            self._target_wl: Optional[np.ndarray] = grid
        elif wl_min is not None or wl_max is not None or num_points is not None:
            if wl_min is None or wl_max is None or num_points is None:
                raise ValueError(
                    "Para construir la rejilla uniforme debe especificar 'wl_min', 'wl_max' y 'num_points'."
                )
            if not (np.isfinite(wl_min) and np.isfinite(wl_max)) or float(wl_max) <= float(wl_min):
                raise ValueError(
                    f"Rango de rejilla inválido: wl_min={wl_min}, wl_max={wl_max}. Se requiere wl_max > wl_min."
                )
            if int(num_points) < 2:
                raise ValueError(f"num_points debe ser >= 2, recibido: {num_points}.")
            self._target_wl = np.linspace(float(wl_min), float(wl_max), int(num_points), dtype=np.float64)
        else:
            self._target_wl = None

    @property
    def strategy(self) -> ResampleStrategy:
        """Estrategia activa de remuestreo (`ResampleStrategy`)."""
        return self._strategy

    @property
    def method(self) -> str:
        """Nombre del método de interpolación activo."""
        return self._strategy.name

    @property
    def axis_type(self) -> AxisType:
        """Tipo de eje físico configurado."""
        return self._axis_type

    @property
    def out_of_bounds_policy(self) -> OutOfBoundsPolicy:
        """Política configurada para puntos fuera del rango medido."""
        return self._out_of_bounds_policy

    @property
    def target_wl(self) -> Optional[np.ndarray]:
        """Devuelve una copia del vector `target_wl` configurado, o `None` si es dinámico por llamada."""
        return self._target_wl.copy() if self._target_wl is not None else None

    @property
    def cache_hits(self) -> int:
        """Número de aciertos en la caché de tensores remuestreados."""
        return self._cache_hits

    @property
    def cache_misses(self) -> int:
        """Número de fallos en la caché de tensores remuestreados."""
        return self._cache_misses

    def clear_cache(self) -> None:
        """Vacía la caché en memoria de espectros remuestreados."""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def _resolve_target_wl(
        self,
        override_target_wl: Optional[Union[np.ndarray, Sequence[float]]],
    ) -> np.ndarray:
        if override_target_wl is not None:
            grid = _prepare_1d_axis(override_target_wl, name="target_wl")
            if np.any(np.diff(grid) <= 0.0):
                raise ValueError("El grid destino 'target_wl' debe ser estrictamente creciente.")
            return grid
        if self._target_wl is not None:
            return self._target_wl.copy()
        raise ValueError(
            "Debe proporcionar 'target_wl' al inicializar SpectralGridResampler o al llamar a resample()."
        )

    def resample(
        self,
        wl: Union[np.ndarray, Sequence[float]],
        I: Union[np.ndarray, Sequence[float]],
        target_wl: Optional[Union[np.ndarray, Sequence[float]]] = None,
        *,
        method: Optional[Union[ContinuousMethod, ResampleStrategy]] = None,
        axis_type: Optional[AxisType] = None,
        out_of_bounds_policy: Optional[OutOfBoundsPolicy] = None,
        spectral_axis: Optional[int] = None,
    ) -> ResampledSpectrum:
        """
        Remuestrea de forma pura e inmutable el espectro `(wl, I)` hacia la rejilla `target_wl`.

        Parámetros:
            wl: Vector 1D de longitudes de onda medidas [nm] (o número de onda [cm-1] / energía [eV]).
            I: Array 1D, 2D o 3D de intensidades medidas [counts, cps, absorbance].
            target_wl: Vector 1D opcional de longitudes de onda destino (si no se fijó en `__init__`).
            method: Sobrescribe opcionalmente la estrategia (`"linear"`, `"cubic_spline"`, `"pchip"`).
            axis_type: Sobrescribe opcionalmente el tipo de eje (`"wavelength"`, `"wavenumber"`, `"energy"`).
            out_of_bounds_policy: Sobrescribe opcionalmente la política de bordes
                (`"nan_mask"`, `"clip_overlap"`, `"raise"`).
            spectral_axis: Eje de `I` que corresponde a `wl` (autodetectado si es `None`).

        Devuelve:
            Instancia inmutable `ResampledSpectrum(target_wl, intensities, valid_mask, config)`.
        """
        active_strategy = get_resample_strategy(method) if method is not None else self._strategy
        active_axis_type = axis_type if axis_type is not None else self._axis_type
        active_strategy.validate_axis_type(active_axis_type)

        active_policy = (
            out_of_bounds_policy if out_of_bounds_policy is not None else self._out_of_bounds_policy
        )
        if active_policy not in ("nan_mask", "clip_overlap", "raise"):
            raise ValueError(
                f"out_of_bounds_policy inválida: {active_policy!r}. "
                "Use 'nan_mask', 'clip_overlap' o 'raise'."
            )

        wl_copy = _prepare_1d_axis(wl, name="wl")
        I_copy = np.array(I, dtype=np.float64, copy=True)
        grid_target = self._resolve_target_wl(target_wl)

        spec_ax = _infer_spectral_axis(I_copy, wl_copy.size, explicit_axis=spectral_axis)
        wl_sorted, I_sorted = _sort_and_validate_strictly_monotonic(wl_copy, I_copy, spec_ax)

        # Consulta de caché si está habilitada
        cache_key: Optional[str] = None
        if self._enable_cache:
            hasher = hashlib.sha256()
            hasher.update(wl_sorted.tobytes())
            hasher.update(I_sorted.tobytes())
            hasher.update(grid_target.tobytes())
            hasher.update(
                f"|{active_strategy.name}|{active_axis_type}|{active_policy}|{spec_ax}|{I_copy.shape}".encode(
                    "ascii"
                )
            )
            cache_key = hasher.hexdigest()
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache_hits += 1
                return cached.copy()
            self._cache_misses += 1

        src_min = float(wl_sorted[0])
        src_max = float(wl_sorted[-1])

        in_bounds_mask = (grid_target >= src_min) & (grid_target <= src_max)

        if active_policy == "raise" and not np.all(in_bounds_mask):
            out_vals = grid_target[~in_bounds_mask]
            raise ValueError(
                f"Extrapolación prohibida (out_of_bounds_policy='raise'): "
                f"{out_vals.size} puntos de target_wl [{ float(out_vals.min()):.6g}, {float(out_vals.max()):.6g}] "
                f"caen fuera del soporte medido [{src_min:.6g}, {src_max:.6g}]."
            )

        if active_policy == "clip_overlap":
            if not np.any(in_bounds_mask):
                raise ValueError(
                    f"Sin solapamiento espectral entre el soporte medido [{src_min:.6g}, {src_max:.6g}] "
                    f"y el grid destino [{float(grid_target[0]):.6g}, {float(grid_target[-1]):.6g}]."
                )
            final_target_wl = grid_target[in_bounds_mask].copy()
            final_valid_mask = np.ones(final_target_wl.size, dtype=bool)
            valid_target_points = final_target_wl
        else:
            final_target_wl = grid_target.copy()
            final_valid_mask = in_bounds_mask.copy()
            valid_target_points = final_target_wl[final_valid_mask]

        # Mover el eje espectral a la última posición para evaluar limpiamente en 1D/2D/3D
        I_moved = np.moveaxis(I_sorted, spec_ax, -1)
        leading_shape = I_moved.shape[:-1]
        flat_2d = I_moved.reshape(-1, wl_sorted.size)

        n_target = final_target_wl.size
        out_flat = np.full((flat_2d.shape[0], n_target), np.nan, dtype=np.float64)

        if valid_target_points.size > 0:
            for row_idx in range(flat_2d.shape[0]):
                y_row = flat_2d[row_idx]
                interp_vals = active_strategy.interpolate_1d(wl_sorted, y_row, valid_target_points)
                if active_policy == "clip_overlap":
                    out_flat[row_idx, :] = interp_vals
                else:
                    out_flat[row_idx, final_valid_mask] = interp_vals

        out_moved = out_flat.reshape(*leading_shape, n_target)
        final_intensities = np.moveaxis(out_moved, -1, spec_ax).copy()

        config: Dict[str, Any] = {
            "method": active_strategy.name,
            "axis_type": active_axis_type,
            "out_of_bounds_policy": active_policy,
            "spectral_axis": spec_ax,
            "source_min": src_min,
            "source_max": src_max,
            "source_points": int(wl_sorted.size),
            "source_axis_id": compute_axis_id(wl_sorted),
            "target_min": float(final_target_wl[0]),
            "target_max": float(final_target_wl[-1]),
            "target_points": int(final_target_wl.size),
            "target_axis_id": compute_axis_id(final_target_wl),
            "valid_points": int(np.count_nonzero(final_valid_mask)),
            "valid_fraction": float(np.mean(final_valid_mask)),
        }

        result = ResampledSpectrum(
            target_wl=final_target_wl,
            intensities=final_intensities,
            valid_mask=final_valid_mask,
            config=config,
        )

        if self._enable_cache and cache_key is not None:
            self._cache[cache_key] = result.copy()

        return result


def resample_spectrum(
    wl: Union[np.ndarray, Sequence[float]],
    I: Union[np.ndarray, Sequence[float]],
    target_wl: Union[np.ndarray, Sequence[float]],
    *,
    method: Union[ContinuousMethod, ResampleStrategy] = "pchip",
    axis_type: AxisType = "wavelength",
    out_of_bounds_policy: OutOfBoundsPolicy = "nan_mask",
    spectral_axis: Optional[int] = None,
) -> ResampledSpectrum:
    """
    Función pura de conveniencia para remuestrear un espectro `(wl, I)` sobre `target_wl`
    sin necesidad de instanciar manualmente `SpectralGridResampler`.
    """
    resampler = SpectralGridResampler(
        target_wl=target_wl,
        method=method,
        axis_type=axis_type,
        out_of_bounds_policy=out_of_bounds_policy,
        enable_cache=False,
    )
    return resampler.resample(wl, I, spectral_axis=spectral_axis)
