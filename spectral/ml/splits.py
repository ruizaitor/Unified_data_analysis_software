"""
Particionado determinista agrupado sin fuga de datos (`spectral/ml/splits.py`).

Garantiza matemáticamente que ninguna muestra (`sample_name`) ni grupo de réplicas (`group_id`)
aparezca simultáneamente en dos particiones distintas (`train`, `val`, `test`).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Generic, Iterator, List, Sequence, Set, Tuple, TypeVar, Union

import numpy as np
import pandas as pd

from spectral.models.canonical_metadata import CanonicalMetadata
from spectral.storage.repository import CanonicalSpectralRecord

T = TypeVar("T")


class GroupSplitResult(Generic[T]):
    """
    Contenedor híbrido para el resultado de `group_train_val_test_split`.
    Soporta tanto desempaquetado de tupla (`train, val, test = group_train_val_test_split(...)`)
    como acceso por clave (`splits["train"]`) y por atributo (`splits.train`).
    """

    def __init__(self, train: T, val: T, test: T) -> None:
        self.train = train
        self.val = val
        self.test = test

    def __iter__(self) -> Iterator[T]:
        yield self.train
        yield self.val
        yield self.test

    def __len__(self) -> int:
        return 3

    def __getitem__(self, key: Union[int, str]) -> T:
        if isinstance(key, int):
            return (self.train, self.val, self.test)[key]
        if key == "train":
            return self.train
        if key == "val":
            return self.val
        if key == "test":
            return self.test
        raise KeyError(f"Clave de partición desconocida: {key!r}. Use 'train', 'val' o 'test'.")

    def to_dict(self) -> Dict[str, T]:
        return {"train": self.train, "val": self.val, "test": self.test}


def _extract_group_and_sample(item: Any, group_col: str) -> Tuple[str, str]:
    if isinstance(item, CanonicalSpectralRecord):
        meta = item.metadata
        g_val = str(getattr(meta, group_col, meta.group_id))
        s_val = str(meta.sample_name)
        return g_val, s_val
    if isinstance(item, CanonicalMetadata):
        g_val = str(getattr(item, group_col, item.group_id))
        s_val = str(item.sample_name)
        return g_val, s_val
    if isinstance(item, dict):
        g_val = str(item.get(group_col, item.get("group_id", "")))
        s_val = str(item.get("sample_name", g_val))
        return g_val, s_val
    raise TypeError(f"Elemento no soportado para particionado por grupo: {type(item)!r}")


def _build_atomic_clusters(
    pairs: Sequence[Tuple[str, str]],
) -> Tuple[List[str], Dict[str, List[int]]]:
    """
    Construye clases de equivalencia disjuntas sobre `(group_id, sample_name)` usando
    Union-Find para garantizar que dos registros que compartan `group_id` O `sample_name`
    queden ligados de forma indivisible en el mismo cluster.
    """
    n = len(pairs)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_group: Dict[str, int] = {}
    seen_sample: Dict[str, int] = {}

    for idx, (gid, sname) in enumerate(pairs):
        if gid in seen_group:
            union(idx, seen_group[gid])
        else:
            seen_group[gid] = idx

        if sname in seen_sample:
            union(idx, seen_sample[sname])
        else:
            seen_sample[sname] = idx

    clusters_by_root: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        clusters_by_root[find(idx)].append(idx)

    # Clave canónica determinista por cluster
    keyed_clusters: List[Tuple[str, List[int]]] = []
    for indices in clusters_by_root.values():
        min_gid = min(pairs[i][0] for i in indices)
        min_sname = min(pairs[i][1] for i in indices)
        cluster_key = f"{min_gid}::{min_sname}"
        keyed_clusters.append((cluster_key, sorted(indices)))

    keyed_clusters.sort(key=lambda item: item[0])
    ordered_keys = [k for k, _ in keyed_clusters]
    cluster_map = {k: idxs for k, idxs in keyed_clusters}
    return ordered_keys, cluster_map


def _compute_cluster_counts(
    n_clusters: int,
    train_size: float,
    val_size: float,
    test_size: float,
) -> Tuple[int, int, int]:
    if n_clusters == 0:
        return 0, 0, 0

    active_splits = sum(1 for s in (train_size, val_size, test_size) if s > 0.0)
    if n_clusters >= active_splits:
        n_val = max(1, int(round(n_clusters * val_size))) if val_size > 0.0 else 0
        n_test = max(1, int(round(n_clusters * test_size))) if test_size > 0.0 else 0
        n_train = n_clusters - n_val - n_test
        if train_size > 0.0 and n_train < 1:
            if n_val > 1:
                n_val -= 1
                n_train += 1
            elif n_test > 1:
                n_test -= 1
                n_train += 1
        return n_train, n_val, n_test

    # Si hay menos grupos que splits activos, priorizar train -> val -> test sin romper grupos
    n_train = 1 if train_size > 0.0 and n_clusters >= 1 else 0
    rem = n_clusters - n_train
    n_val = 1 if val_size > 0.0 and rem >= 1 else 0
    rem -= n_val
    n_test = rem if test_size > 0.0 else 0
    if n_test == 0 and rem > 0:
        n_train += rem
    return n_train, n_val, n_test


def group_train_val_test_split(
    df_or_records: Union[pd.DataFrame, Sequence[Any]],
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    group_col: str = "group_id",
    seed: int = 42,
) -> GroupSplitResult[Any]:
    """
    Particiona de forma determinista un `pd.DataFrame` o secuencia de registros en
    `train`, `val` y `test` agrupando estrictamente por `group_id` y `sample_name`.

    Garantiza matemáticamente CERO fuga de datos (*data leakage*):
    - Ningún `group_id` aparece en más de un split.
    - Ningún `sample_name` aparece en más de un split.
    - Ningún `spectrum_id` aparece en más de un split.
    """
    for name, val in (("train_size", train_size), ("val_size", val_size), ("test_size", test_size)):
        if isinstance(val, bool) or not np.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} debe ser un float >= 0.0, recibido: {val!r}")

    total_ratio = float(train_size) + float(val_size) + float(test_size)
    if not np.isclose(total_ratio, 1.0, atol=1e-5):
        raise ValueError(
            f"train_size + val_size + test_size debe sumar 1.0, recibido: {total_ratio:.6f}"
        )

    is_dataframe = isinstance(df_or_records, pd.DataFrame)

    if is_dataframe:
        df = df_or_records
        if df.empty:
            empty = df.copy()
            return GroupSplitResult(empty.copy(), empty.copy(), empty.copy())
        if group_col not in df.columns:
            raise ValueError(f"La columna de agrupación {group_col!r} no existe en el DataFrame.")
        g_series = df[group_col].astype(str).tolist()
        s_series = (
            df["sample_name"].astype(str).tolist()
            if "sample_name" in df.columns
            else g_series
        )
        pairs = list(zip(g_series, s_series))
    else:
        records_list = list(df_or_records)
        if not records_list:
            return GroupSplitResult([], [], [])
        pairs = [_extract_group_and_sample(item, group_col) for item in records_list]

    ordered_keys, cluster_map = _build_atomic_clusters(pairs)
    rng = np.random.default_rng(int(seed))
    perm_indices = rng.permutation(len(ordered_keys))
    shuffled_keys = [ordered_keys[int(i)] for i in perm_indices]

    n_train, n_val, _ = _compute_cluster_counts(
        len(shuffled_keys),
        float(train_size),
        float(val_size),
        float(test_size),
    )

    train_keys = shuffled_keys[:n_train]
    val_keys = shuffled_keys[n_train : n_train + n_val]
    test_keys = shuffled_keys[n_train + n_val :]

    train_idx = sorted(idx for k in train_keys for idx in cluster_map[k])
    val_idx = sorted(idx for k in val_keys for idx in cluster_map[k])
    test_idx = sorted(idx for k in test_keys for idx in cluster_map[k])

    if is_dataframe:
        df = df_or_records
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
        return GroupSplitResult(train_df, val_df, test_df)

    records_list = list(df_or_records)
    train_recs = [records_list[i] for i in train_idx]
    val_recs = [records_list[i] for i in val_idx]
    test_recs = [records_list[i] for i in test_idx]
    return GroupSplitResult(train_recs, val_recs, test_recs)


def _extract_id_sets(
    split_data: Union[pd.DataFrame, Sequence[Any]],
    group_col: str = "group_id",
) -> Tuple[Set[str], Set[str], Set[str]]:
    if isinstance(split_data, pd.DataFrame):
        if split_data.empty:
            return set(), set(), set()
        g_set = set(split_data[group_col].astype(str).tolist()) if group_col in split_data.columns else set()
        s_set = (
            set(split_data["sample_name"].astype(str).tolist())
            if "sample_name" in split_data.columns
            else set()
        )
        id_set = (
            set(split_data["spectrum_id"].astype(str).tolist())
            if "spectrum_id" in split_data.columns
            else set()
        )
        return g_set, s_set, id_set

    g_set, s_set, id_set = set(), set(), set()
    for item in split_data:
        gid, sname = _extract_group_and_sample(item, group_col)
        g_set.add(gid)
        s_set.add(sname)
        if isinstance(item, CanonicalSpectralRecord):
            id_set.add(item.metadata.spectrum_id)
        elif isinstance(item, CanonicalMetadata):
            id_set.add(item.spectrum_id)
        elif isinstance(item, dict) and "spectrum_id" in item:
            id_set.add(str(item["spectrum_id"]))
    return g_set, s_set, id_set


def verify_no_data_leakage(
    train_split: Union[pd.DataFrame, Sequence[Any]],
    val_split: Union[pd.DataFrame, Sequence[Any]],
    test_split: Union[pd.DataFrame, Sequence[Any]],
    group_col: str = "group_id",
) -> Dict[str, Any]:
    """
    Audita matemáticamente que la intersección de `group_id`, `sample_name` y `spectrum_id`
    entre `(train, val)`, `(train, test)` y `(val, test)` sea estrictamente vacía.
    """
    tr_g, tr_s, tr_id = _extract_id_sets(train_split, group_col)
    va_g, va_s, va_id = _extract_id_sets(val_split, group_col)
    te_g, te_s, te_id = _extract_id_sets(test_split, group_col)

    group_overlap = (tr_g & va_g) | (tr_g & te_g) | (va_g & te_g)
    sample_overlap = (tr_s & va_s) | (tr_s & te_s) | (va_s & te_s)
    spectrum_overlap = (tr_id & va_id) | (tr_id & te_id) | (va_id & te_id)

    has_leakage = bool(group_overlap or sample_overlap or spectrum_overlap)
    return {
        "has_leakage": has_leakage,
        "group_overlap": sorted(group_overlap),
        "sample_overlap": sorted(sample_overlap),
        "spectrum_overlap": sorted(spectrum_overlap),
        "train_groups": sorted(tr_g),
        "val_groups": sorted(va_g),
        "test_groups": sorted(te_g),
    }
