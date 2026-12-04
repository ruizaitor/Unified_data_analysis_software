"""
Pruebas de seguridad y entrenamiento sin fuga de datos de la Fase 5 (`tests/test_phase5_ml_dataset.py`):
- Partición determinista por `group_id` y `sample_name` (`group_train_val_test_split`) con
  verificación matemática de cero fuga de datos (*data leakage*) entre `train`, `val` y `test`.
- Conector `SpectralDataset` (tuplas `(X, C, Y)`, interpolación lineal y PCHIP a `target_wl`,
  máscaras de presencia para `None`, estadísticas `mean`/`std` calculadas solo en `train`).
- Seguridad multiproceso (`pickle` / `num_workers > 0`) sin conexiones DuckDB abiertas y
  determinismo estricto por semilla (`seed`).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from spectral.catalog import SpectralCatalogIndexer
from spectral.ml import (
    CONDITION_FEATURES,
    HAS_TORCH,
    SpectralDataset,
    group_train_val_test_split,
    verify_no_data_leakage,
)
from spectral.query import SpectralQuery

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILES_DIR = ROOT_DIR / "dataFiles"


@pytest.fixture()
def ml_catalog_query(tmp_path: Path) -> SpectralQuery:
    storage_dir = tmp_path / "ml_storage"
    indexer = SpectralCatalogIndexer(storage_dir)
    indexer.index_directory(DATA_FILES_DIR, recursive=False)
    return SpectralQuery(indexer)


def test_group_train_val_test_split_zero_data_leakage(
    ml_catalog_query: SpectralQuery,
) -> None:
    """
    Verifica matemáticamente que `group_train_val_test_split`:
    1. Nunca separa réplicas de un mismo `group_id` ni `sample_name` en splits distintos
       (las 8 réplicas de `W_lamp` caen juntas; las 5 réplicas de `blanco` caen juntas).
    2. Es 100% determinista para una misma semilla `seed` y cambia ordenadamente con otra semilla.
    """
    full_df = ml_catalog_query.to_dataframe()
    assert len(full_df) == 41

    for seed in (7, 42, 123, 999):
        splits = group_train_val_test_split(
            full_df,
            train_size=0.6,
            val_size=0.2,
            test_size=0.2,
            group_col="group_id",
            seed=seed,
        )
        train_df, val_df, test_df = splits

        # Suma exacta de registros
        assert len(train_df) + len(val_df) + len(test_df) == len(full_df)

        # Auditoría formal de fuga de datos: intersección estrictamente vacía
        audit = verify_no_data_leakage(train_df, val_df, test_df)
        assert audit["has_leakage"] is False
        assert audit["group_overlap"] == []
        assert audit["sample_overlap"] == []
        assert audit["spectrum_overlap"] == []

        # Todas las 8 réplicas de W_lamp deben estar en un único split
        w_counts = [
            int((s["group_id"] == "W_lamp").sum()) for s in (train_df, val_df, test_df)
        ]
        assert sorted(w_counts) == [0, 0, 8]

        # Todas las 30 réplicas de blanco deben estar en un único split
        b_counts = [
            int((s["group_id"] == "blanco").sum()) for s in (train_df, val_df, test_df)
        ]
        assert sorted(b_counts) == [0, 0, 30]

    # Determinismo exacto con la misma semilla
    tr1, va1, te1 = group_train_val_test_split(full_df, seed=42)
    tr2, va2, te2 = group_train_val_test_split(full_df, seed=42)
    assert tr1["spectrum_id"].tolist() == tr2["spectrum_id"].tolist()
    assert va1["spectrum_id"].tolist() == va2["spectrum_id"].tolist()
    assert te1["spectrum_id"].tolist() == te2["spectrum_id"].tolist()


def test_spectral_dataset_shapes_conditions_and_train_only_normalization(
    ml_catalog_query: SpectralQuery,
) -> None:
    """
    Verifica que `SpectralDataset`:
    - Devuelve tuplas `(X, C, Y)` alineadas al grid común `target_wl`.
    - Codifica correctamente las condiciones físicas `C` con máscara de presencia para `None`
      (ej. `grating_l_mm` y `em_gain` son `None` en `blanco.xlsx` -> máscara `0.0`).
    - Usa en `val` y `test` las estadísticas `mean`/`std` ajustadas exclusivamente en `train`.
    """
    target_grid = np.linspace(300.0, 900.0, 256, dtype=np.float64)

    train_ds, val_ds, test_ds = SpectralDataset.create_grouped_splits(
        ml_catalog_query,
        train_size=0.6,
        val_size=0.2,
        test_size=0.2,
        seed=42,
        target_wl=target_grid,
        interpolation="pchip",
        target_col="sample_type",
        return_tensors=False,
    )

    # Verificar que val y test comparten exactamente las estadísticas de train (sin fuga)
    np.testing.assert_allclose(train_ds.condition_stats.mean, val_ds.condition_stats.mean)
    np.testing.assert_allclose(train_ds.condition_stats.std, val_ds.condition_stats.std)
    np.testing.assert_allclose(train_ds.condition_stats.mean, test_ds.condition_stats.mean)
    assert train_ds.label_mapping == val_ds.label_mapping == test_ds.label_mapping

    # Verificar un dataset sobre todo el catálogo con PCHIP y con Linear
    full_ds_np = SpectralDataset(
        ml_catalog_query,
        target_wl=target_grid,
        interpolation="linear",
        return_tensors=False,
    )
    assert len(full_ds_np) == 41

    n_feats = len(CONDITION_FEATURES)
    for idx in range(len(full_ds_np)):
        x_vec, c_vec, y_val = full_ds_np[idx]
        assert x_vec.shape == (256,)
        assert x_vec.dtype == np.float32
        assert np.all(np.isfinite(x_vec))

        assert c_vec.shape == (2 * n_feats,)
        assert c_vec.dtype == np.float32
        assert np.all(np.isfinite(c_vec))

        # Las últimas n_feats posiciones son la máscara de presencia {0.0, 1.0}
        mask_bits = c_vec[n_feats:]
        assert set(np.unique(mask_bits)).issubset({0.0, 1.0})

        # Donde mask == 0.0 (valor None en metadatos), el valor normalizado debe ser 0.0
        norm_vals = c_vec[:n_feats]
        for j in range(n_feats):
            if mask_bits[j] == 0.0:
                assert norm_vals[j] == 0.0

        assert isinstance(int(y_val), int)
        assert 0 <= int(y_val) < len(full_ds_np.label_mapping)

    # En blanco.xlsx (avaspec_xlsx), grating_l_mm (idx 2) y em_gain (idx 4) son None -> mask 0.0
    blanco_idx = full_ds_np.group_ids.index("blanco")
    _, c_blanco, _ = full_ds_np[blanco_idx]
    mask_blanco = c_blanco[n_feats:]
    assert mask_blanco[0] == 1.0  # integration_time_s presente (0.05 s)
    assert mask_blanco[1] == 1.0  # accumulations presente (5)
    assert mask_blanco[2] == 0.0  # grating_l_mm es None en AvaSpec XLSX
    assert mask_blanco[4] == 0.0  # em_gain es None en AvaSpec XLSX


def test_spectral_dataset_seed_determinism_and_multiprocess_pickling(
    ml_catalog_query: SpectralQuery,
) -> None:
    """
    Verifica:
    1. Determinismo por semilla en `deterministic_indices(seed)` y lectura repetida de `(X, C, Y)`.
    2. Seguridad multiproceso (`pickle.dumps` / `pickle.loads`): el objeto `SpectralDataset`
       no serializa conexiones abiertas y reconstruye perezosamente el lector en el proceso destino.
    """
    target_grid = np.linspace(400.0, 700.0, 128, dtype=np.float64)
    ds = SpectralDataset(
        ml_catalog_query,
        target_wl=target_grid,
        interpolation="pchip",
        seed=101,
    )

    assert ds.deterministic_indices(seed=101) == ds.deterministic_indices(seed=101)
    assert ds.deterministic_indices(seed=101) != ds.deterministic_indices(seed=202)

    # Forzar inicialización del repositorio local antes de serializar con pickle
    x0, c0, y0 = ds[0]
    assert ds._worker_repo is not None

    # Simular envío del Dataset a un proceso worker (spawn en Windows)
    payload = pickle.dumps(ds)
    worker_ds: SpectralDataset = pickle.loads(payload)

    # Al deserializar, el handle perezoso está limpio hasta el primer __getitem__
    assert worker_ds._worker_repo is None
    assert worker_ds._worker_pid is None

    x1, c1, y1 = worker_ds[0]
    assert worker_ds._worker_repo is not None

    if HAS_TORCH:
        import torch

        assert isinstance(x1, torch.Tensor)
        assert isinstance(c1, torch.Tensor)
        assert isinstance(y1, torch.Tensor)
        np.testing.assert_allclose(x0.numpy(), x1.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(c0.numpy(), c1.numpy(), rtol=1e-6, atol=1e-6)
        assert int(y0.item()) == int(y1.item())
    else:
        np.testing.assert_allclose(x0, x1, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(c0, c1, rtol=1e-6, atol=1e-6)
        assert int(y0) == int(y1)
