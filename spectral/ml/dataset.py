"""
Conector `SpectralDataset` para entrenamiento de redes neuronales sin fuga de datos (`spectral/ml/dataset.py`).

Cumple las reglas de seguridad de `docs/architecture.md` y `docs/agents.md`:
1. Compatible con `torch.utils.data.Dataset` (funciona tanto con PyTorch instalado devolviendo
   `torch.Tensor` como en entornos solo NumPy).
2. Bucle caliente (`__getitem__`) libre de Pydantic: el vector numérico `C` (`float32`) con
   condiciones físicas normalizadas y máscara de presencia para `None` se precalcula en una
   matriz contigua `float32`, y las estadísticas `mean`/`std` se ajustan exclusivamente en `train`.
3. Seguridad multiproceso (`num_workers > 0`): cero conexiones DuckDB abiertas en el objeto
   serializable; el lector de almacenamiento (`SpectralStorageRepository`) se abre de forma
   perezosa (*lazy*) por PID de proceso worker.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from spectral.ml.splits import group_train_val_test_split
from spectral.query.query_engine import SpectralQuery
from spectral.storage.repository import CanonicalSpectralRecord, SpectralStorageRepository

try:
    import torch
    from torch.utils.data import Dataset as _TorchDatasetBase

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

    class _TorchDatasetBase:  # type: ignore[no-redef]
        """Clase base fallback cuando PyTorch no está instalado."""

        pass

    HAS_TORCH = False

CONDITION_FEATURES: Tuple[str, ...] = (
    "integration_time_s",
    "accumulations",
    "grating_l_mm",
    "central_wavelength_nm",
    "em_gain",
)


@dataclass(frozen=True)
class ConditionNormalizationStats:
    """
    Estadísticas de normalización (`mean`, `std`) para las condiciones físicas `C`,
    ajustadas exclusivamente sobre la partición de entrenamiento (`train`).
    """

    feature_names: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConditionNormalizationStats:
        return cls(
            feature_names=tuple(str(x) for x in data["feature_names"]),
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
        )


def _extract_raw_conditions_and_masks(
    df: pd.DataFrame,
    feature_names: Sequence[str] = CONDITION_FEATURES,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extrae la matriz de valores crudos `(N, F)` y su máscara de presencia `(N, F)`
    (`1.0` cuando el dato físico está presente y finito, `0.0` cuando es `None`/`NaN`).
    """
    n_rows = len(df)
    n_feats = len(feature_names)
    raw_vals = np.zeros((n_rows, n_feats), dtype=np.float32)
    masks = np.zeros((n_rows, n_feats), dtype=np.float32)

    if n_rows == 0:
        return raw_vals, masks

    for j, col in enumerate(feature_names):
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(series)
        masks[valid, j] = 1.0
        raw_vals[valid, j] = series[valid].astype(np.float32)

    return raw_vals, masks


def compute_condition_stats(
    df: pd.DataFrame,
    feature_names: Sequence[str] = CONDITION_FEATURES,
) -> ConditionNormalizationStats:
    """
    Calcula la media y desviación estándar por condición física ignorando valores `None` (`mask == 0`).
    Si una característica tiene desviación estándar nula o carece de valores válidos, usa `std = 1.0`
    para evitar divisiones por cero.
    """
    raw_vals, masks = _extract_raw_conditions_and_masks(df, feature_names)
    n_feats = len(feature_names)
    means = np.zeros(n_feats, dtype=np.float32)
    stds = np.ones(n_feats, dtype=np.float32)

    for j in range(n_feats):
        valid_mask = masks[:, j] > 0.5
        if np.any(valid_mask):
            valid_vals = raw_vals[valid_mask, j].astype(np.float64)
            m = float(np.mean(valid_vals))
            s = float(np.std(valid_vals))
            means[j] = np.float32(m)
            stds[j] = np.float32(s if s > 1e-8 else 1.0)

    return ConditionNormalizationStats(
        feature_names=tuple(feature_names),
        mean=means,
        std=stds,
    )


def _resample_spectrum_1d(
    wl: np.ndarray,
    intensities: np.ndarray,
    target_wl: np.ndarray,
    method: Literal["linear", "pchip"] = "linear",
) -> np.ndarray:
    """
    Interpola de forma pura (sin mutar `wl` ni `intensities`) un espectro hacia `target_wl`.
    Si `intensities` es 2D o 3D (imagen espectral Zarr), promedia las dimensiones espaciales/temporales
    para obtener un perfil espectral 1D sobre `wl`.
    No extrapola fuera del dominio `[wl_min, wl_max]` (rellena con `0.0`).
    """
    wl_arr = np.asarray(wl, dtype=np.float64)
    inten_arr = np.asarray(intensities, dtype=np.float64)

    if inten_arr.ndim > 1:
        reduce_axes = tuple(range(inten_arr.ndim - 1))
        inten_1d = np.mean(inten_arr, axis=reduce_axes)
    else:
        inten_1d = inten_arr

    # Garantizar orden estrictamente creciente en wl para interpoladores
    if wl_arr.size > 1 and np.any(np.diff(wl_arr) <= 0):
        order = np.argsort(wl_arr)
        wl_sorted = wl_arr[order]
        inten_sorted = inten_1d[order]
        unique_wl, unique_idx = np.unique(wl_sorted, return_index=True)
        wl_sorted = unique_wl
        inten_sorted = inten_sorted[unique_idx]
    else:
        wl_sorted = wl_arr
        inten_sorted = inten_1d

    if wl_sorted.size == 0:
        return np.zeros(target_wl.shape, dtype=np.float32)
    if wl_sorted.size == 1:
        out = np.zeros(target_wl.shape, dtype=np.float32)
        close_mask = np.isclose(target_wl, wl_sorted[0])
        out[close_mask] = np.float32(inten_sorted[0])
        return out

    if method == "pchip":
        interpolator = PchipInterpolator(wl_sorted, inten_sorted, extrapolate=False)
        resampled = interpolator(target_wl)
        resampled = np.nan_to_num(resampled, nan=0.0, posinf=0.0, neginf=0.0)
        return resampled.astype(np.float32)

    # Interpolación lineal rápida sin extrapolación
    resampled_lin = np.interp(
        target_wl,
        wl_sorted,
        inten_sorted,
        left=0.0,
        right=0.0,
    )
    return resampled_lin.astype(np.float32)


def _records_to_catalog_df(records: Sequence[CanonicalSpectralRecord]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for rec in records:
        m = rec.metadata
        p = m.instrument_params
        rows.append(
            {
                "spectrum_id": m.spectrum_id,
                "group_id": m.group_id,
                "sample_name": m.sample_name,
                "replicate_index": m.replicate_index,
                "sample_type": m.sample_type,
                "instrument_type": m.instrument_type,
                "integration_time_s": p.integration_time_s,
                "accumulations": p.accumulations,
                "grating_l_mm": p.grating_l_mm,
                "central_wavelength_nm": p.central_wavelength_nm,
                "em_gain": p.em_gain,
                "axis_min": m.axis_min,
                "axis_max": m.axis_max,
                "axis_points": m.axis_points,
                "storage_target": m.storage_target,
            }
        )
    return pd.DataFrame(rows)


class SpectralDataset(_TorchDatasetBase):
    """
    Dataset para redes neuronales que emite tuplas `(X, C, Y)`:
    - `X`: vector `float32` de intensidades remuestreado al grid común `target_wl`.
    - `C`: vector `float32` de condiciones físicas normalizadas + máscara de presencia `(2 * F,)`.
    - `Y`: etiqueta entera (`int64`) o continua (`float32`).

    Seguro en multiproceso (`DataLoader(num_workers > 0)`): no almacena conexiones DuckDB
    abiertas y abre el repositorio Parquet/Zarr de forma perezosa (*lazy*) por PID de worker.
    """

    def __init__(
        self,
        data_source: Union[SpectralQuery, pd.DataFrame, Sequence[CanonicalSpectralRecord]],
        storage_dir: Optional[Union[str, Path]] = None,
        *,
        target_wl: Optional[Union[np.ndarray, Sequence[float]]] = None,
        grid_points: int = 512,
        interpolation: Literal["linear", "pchip"] = "linear",
        condition_stats: Optional[ConditionNormalizationStats] = None,
        target_col: str = "sample_type",
        label_mapping: Optional[Dict[str, int]] = None,
        normalize_intensity: bool = False,
        return_tensors: Optional[bool] = None,
        seed: int = 42,
    ) -> None:
        if interpolation not in ("linear", "pchip"):
            raise ValueError(
                f"interpolation debe ser 'linear' o 'pchip', recibido: {interpolation!r}"
            )

        self.interpolation: Literal["linear", "pchip"] = interpolation
        self.target_col = target_col
        self.normalize_intensity = bool(normalize_intensity)
        self.seed = int(seed)
        self.return_tensors = HAS_TORCH if return_tensors is None else (bool(return_tensors) and HAS_TORCH)

        self._in_memory_records: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None

        if isinstance(data_source, SpectralQuery):
            self.storage_dir: Optional[Path] = data_source.storage_dir.resolve()
            df = data_source.to_dataframe()
        elif isinstance(data_source, pd.DataFrame):
            self.storage_dir = Path(storage_dir).resolve() if storage_dir is not None else None
            if self.storage_dir is None:
                raise ValueError(
                    "Cuando data_source es un DataFrame, debe proporcionar 'storage_dir'."
                )
            df = data_source.copy().reset_index(drop=True)
        else:
            records_seq = list(data_source)
            self.storage_dir = Path(storage_dir).resolve() if storage_dir is not None else None
            df = _records_to_catalog_df(records_seq)
            if self.storage_dir is None:
                self._in_memory_records = {
                    r.metadata.spectrum_id: (
                        np.array(r.wl, dtype=np.float64, copy=True),
                        np.array(r.I, copy=True),
                    )
                    for r in records_seq
                }

        self._metadata_df = df
        self.spectrum_ids: List[str] = (
            [str(s) for s in df["spectrum_id"].tolist()] if not df.empty else []
        )
        self.group_ids: List[str] = (
            [str(g) for g in df["group_id"].tolist()] if not df.empty else []
        )
        self.sample_names: List[str] = (
            [str(s) for s in df["sample_name"].tolist()] if not df.empty else []
        )

        # Grid común target_wl
        if target_wl is not None:
            wl_grid = np.asarray(target_wl, dtype=np.float64)
            if wl_grid.ndim != 1 or wl_grid.size < 2:
                raise ValueError("target_wl debe ser un vector 1D con al menos 2 puntos.")
            self.target_wl = wl_grid.copy()
        else:
            if not df.empty and "axis_min" in df.columns and "axis_max" in df.columns:
                w_min = float(df["axis_min"].min())
                w_max = float(df["axis_max"].max())
                if w_max <= w_min:
                    w_max = w_min + 100.0
            else:
                w_min, w_max = 400.0, 800.0
            self.target_wl = np.linspace(w_min, w_max, int(grid_points), dtype=np.float64)

        # Precalcular matriz numérica C (valores normalizados + máscaras de presencia) sin Pydantic
        if condition_stats is None:
            self.condition_stats = compute_condition_stats(df, CONDITION_FEATURES)
        else:
            self.condition_stats = condition_stats

        raw_vals, masks = _extract_raw_conditions_and_masks(
            df, self.condition_stats.feature_names
        )
        norm_vals = np.where(
            masks > 0.5,
            (raw_vals - self.condition_stats.mean[np.newaxis, :])
            / self.condition_stats.std[np.newaxis, :],
            0.0,
        ).astype(np.float32)
        self._conditions_matrix: np.ndarray = np.concatenate(
            [norm_vals, masks.astype(np.float32)], axis=1
        )

        # Precalcular etiquetas Y
        self.label_mapping: Dict[str, int] = {}
        self._is_continuous_target = False
        if df.empty or target_col not in df.columns:
            self._targets_array = np.zeros(len(df), dtype=np.int64)
        else:
            col_series = df[target_col]
            if pd.api.types.is_float_dtype(col_series):
                self._is_continuous_target = True
                self._targets_array = (
                    pd.to_numeric(col_series, errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=np.float32)
                )
            else:
                str_labels = [str(v) for v in col_series.tolist()]
                if label_mapping is not None:
                    self.label_mapping = dict(label_mapping)
                else:
                    unique_sorted = sorted(set(str_labels))
                    self.label_mapping = {lbl: idx for idx, lbl in enumerate(unique_sorted)}
                self._targets_array = np.array(
                    [self.label_mapping.get(lbl, -1) for lbl in str_labels],
                    dtype=np.int64,
                )

        # Estado perezoso por worker (no serializado en pickle)
        self._worker_pid: Optional[int] = None
        self._worker_repo: Optional[SpectralStorageRepository] = None

    def _get_worker_repository(self) -> SpectralStorageRepository:
        """
        Obtiene o inicializa perezosamente la instancia de `SpectralStorageRepository`
        exclusiva del proceso worker actual (`os.getpid()`).
        """
        if self.storage_dir is None:
            raise RuntimeError("storage_dir no configurado en SpectralDataset.")
        current_pid = os.getpid()
        if self._worker_repo is None or self._worker_pid != current_pid:
            self._worker_repo = SpectralStorageRepository(self.storage_dir)
            self._worker_pid = current_pid
        return self._worker_repo

    def __getstate__(self) -> Dict[str, Any]:
        """Asegura que al hacer fork/spawn en DataLoader no se serialicen manejadores abiertos."""
        state = dict(self.__dict__)
        state["_worker_pid"] = None
        state["_worker_repo"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._worker_pid = None
        self._worker_repo = None

    def __len__(self) -> int:
        return len(self.spectrum_ids)

    def __getitem__(self, index: int) -> Tuple[Any, Any, Any]:
        if index < 0:
            index += len(self.spectrum_ids)
        if index < 0 or index >= len(self.spectrum_ids):
            raise IndexError(f"Índice {index} fuera de rango para SpectralDataset (len={len(self)}).")

        sid = self.spectrum_ids[index]
        if self._in_memory_records is not None and sid in self._in_memory_records:
            wl, inten = self._in_memory_records[sid]
        else:
            repo = self._get_worker_repository()
            rec = repo.get_record(sid)
            wl, inten = rec.wl, rec.I

        x_vec = _resample_spectrum_1d(
            wl,
            inten,
            self.target_wl,
            method=self.interpolation,
        )

        if self.normalize_intensity:
            max_abs = float(np.max(np.abs(x_vec)))
            if max_abs > 1e-12:
                x_vec = (x_vec / max_abs).astype(np.float32)

        c_vec = self._conditions_matrix[index].copy()
        y_val = self._targets_array[index]

        if self.return_tensors and HAS_TORCH:
            x_tensor = torch.from_numpy(x_vec)
            c_tensor = torch.from_numpy(c_vec)
            if self._is_continuous_target:
                y_tensor = torch.tensor(float(y_val), dtype=torch.float32)
            else:
                y_tensor = torch.tensor(int(y_val), dtype=torch.long)
            return x_tensor, c_tensor, y_tensor

        return x_vec, c_vec, y_val

    def deterministic_indices(self, seed: Optional[int] = None) -> List[int]:
        """
        Devuelve una permutación determinista de índices controlada por `seed`
        para muestreo reproducible entre ejecuciones.
        """
        effective_seed = self.seed if seed is None else int(seed)
        rng = np.random.default_rng(effective_seed)
        return [int(i) for i in rng.permutation(len(self))]

    @classmethod
    def create_grouped_splits(
        cls,
        query_or_df: Union[SpectralQuery, pd.DataFrame],
        storage_dir: Optional[Union[str, Path]] = None,
        *,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        group_col: str = "group_id",
        seed: int = 42,
        target_wl: Optional[Union[np.ndarray, Sequence[float]]] = None,
        grid_points: int = 512,
        interpolation: Literal["linear", "pchip"] = "linear",
        target_col: str = "sample_type",
        normalize_intensity: bool = False,
        return_tensors: Optional[bool] = None,
    ) -> Tuple[SpectralDataset, SpectralDataset, SpectralDataset]:
        """
        Construye `(train_dataset, val_dataset, test_dataset)` garantizando:
        1. Cero fuga de datos entre particiones (`group_train_val_test_split` por `group_id` y `sample_name`).
        2. Estadísticas de normalización `condition_stats` (`mean`, `std`) calculadas
           exclusivamente sobre `train` y reutilizadas en `val` y `test`.
        3. Grid común `target_wl` y codificación de etiquetas `label_mapping` compartidos.
        """
        if isinstance(query_or_df, SpectralQuery):
            resolved_storage = query_or_df.storage_dir
            full_df = query_or_df.to_dataframe()
        else:
            if storage_dir is None:
                raise ValueError(
                    "Se requiere 'storage_dir' cuando query_or_df es un DataFrame."
                )
            resolved_storage = Path(storage_dir).resolve()
            full_df = query_or_df

        train_df, val_df, test_df = group_train_val_test_split(
            full_df,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            group_col=group_col,
            seed=seed,
        )

        # Grid común derivado sin fuga (o el proporcionado explícitamente)
        if target_wl is not None:
            shared_wl = np.asarray(target_wl, dtype=np.float64)
        elif not train_df.empty and "axis_min" in train_df.columns and "axis_max" in train_df.columns:
            w_min = float(train_df["axis_min"].min())
            w_max = float(train_df["axis_max"].max())
            if w_max <= w_min:
                w_max = w_min + 100.0
            shared_wl = np.linspace(w_min, w_max, int(grid_points), dtype=np.float64)
        else:
            shared_wl = np.linspace(400.0, 800.0, int(grid_points), dtype=np.float64)

        # Mapa de etiquetas global determinista para categorías
        shared_label_map: Optional[Dict[str, int]] = None
        if not full_df.empty and target_col in full_df.columns:
            if not pd.api.types.is_float_dtype(full_df[target_col]):
                all_cats = sorted({str(v) for v in full_df[target_col].tolist()})
                shared_label_map = {cat: idx for idx, cat in enumerate(all_cats)}

        # 1. Crear train_ds (ajusta condition_stats exclusivamente sobre train_df)
        train_ds = cls(
            train_df,
            storage_dir=resolved_storage,
            target_wl=shared_wl,
            grid_points=grid_points,
            interpolation=interpolation,
            condition_stats=None,
            target_col=target_col,
            label_mapping=shared_label_map,
            normalize_intensity=normalize_intensity,
            return_tensors=return_tensors,
            seed=seed,
        )

        # 2. Crear val_ds y test_ds inyectando train_ds.condition_stats
        val_ds = cls(
            val_df,
            storage_dir=resolved_storage,
            target_wl=shared_wl,
            grid_points=grid_points,
            interpolation=interpolation,
            condition_stats=train_ds.condition_stats,
            target_col=target_col,
            label_mapping=train_ds.label_mapping,
            normalize_intensity=normalize_intensity,
            return_tensors=return_tensors,
            seed=seed,
        )

        test_ds = cls(
            test_df,
            storage_dir=resolved_storage,
            target_wl=shared_wl,
            grid_points=grid_points,
            interpolation=interpolation,
            condition_stats=train_ds.condition_stats,
            target_col=target_col,
            label_mapping=train_ds.label_mapping,
            normalize_intensity=normalize_intensity,
            return_tensors=return_tensors,
            seed=seed,
        )

        return train_ds, val_ds, test_ds
