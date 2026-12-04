"""
Motor de consulta seguro y fluido sobre el catálogo DuckDB (`spectral/query/query_engine.py`).

Cumple las reglas inquebrantables de seguridad de `docs/architecture.md` y `docs/agents.md`:
1. Genera exclusivamente consultas SQL parametrizadas (`?` con lista de parámetros vinculados).
   Prohibida cualquier interpolación o concatenación de valores de usuario en SQL.
2. Inmutabilidad fluida: cada llamada a `.filter(...)`, `.filter_wavelength_approx(...)`,
   `.order_by(...)` o `.limit(...)` devuelve una nueva instancia de `SpectralQuery`.
3. Auditoría de consistencia física entre réplicas (`audit_group_consistency`) y resolución
   automática o explícita de blancos/darks (`find_matching_blanks`).
4. Recetas JSON reproducibles (`to_recipe_dict` / `from_recipe_dict`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import duckdb
import numpy as np
import pandas as pd

from spectral.catalog.indexer import SpectralCatalogIndexer
from spectral.models.canonical_metadata import CanonicalMetadata, SCHEMA_VERSION
from spectral.storage.repository import CanonicalSpectralRecord, SpectralStorageRepository

# Lista blanca estricta de columnas consultables en v_spectra_catalog
ALLOWED_QUERY_COLUMNS: frozenset[str] = frozenset(
    {
        "spectrum_id",
        "group_id",
        "sample_name",
        "replicate_index",
        "sample_type",
        "instrument_type",
        "integration_time_s",
        "accumulations",
        "grating_l_mm",
        "central_wavelength_nm",
        "analog_gain",
        "em_gain",
        "detector_temp_c",
        "slit_width_um",
        "laser_wavelength_nm",
        "background_correction",
        "detector_name",
        "axis_id",
        "axis_type",
        "axis_unit",
        "intensity_unit",
        "axis_min",
        "axis_max",
        "axis_points",
        "axis_resolution",
        "frame_width",
        "frame_height",
        "num_frames",
        "data_classification",
        "source_file",
        "acquisition_time_iso",
        "acquisition_time",
        "checksum",
        "blank_ref",
        "schema_version",
        "parser_version",
        "intensity_dtype",
        "storage_target",
        "zarr_subpath",
        "axis_is_uniform",
    }
)

ALLOWED_OPERATORS: frozenset[str] = frozenset(
    {
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "in",
        "contains",
        "between",
    }
)

AUDITED_PHYSICAL_FIELDS: Tuple[str, ...] = (
    "instrument_type",
    "sample_type",
    "integration_time_s",
    "accumulations",
    "grating_l_mm",
    "central_wavelength_nm",
    "analog_gain",
    "em_gain",
    "detector_temp_c",
    "slit_width_um",
    "laser_wavelength_nm",
    "background_correction",
    "detector_name",
    "axis_id",
    "axis_min",
    "axis_max",
    "axis_points",
    "frame_width",
    "frame_height",
)


@dataclass(frozen=True)
class FilterCondition:
    """Condición atómica validada y serializable para generación de SQL parametrizado."""

    column: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        if self.column not in ALLOWED_QUERY_COLUMNS:
            raise ValueError(
                f"Columna no permitida en SpectralQuery: {self.column!r}. "
                f"Columnas válidas: {sorted(ALLOWED_QUERY_COLUMNS)}"
            )
        if self.operator not in ALLOWED_OPERATORS:
            raise ValueError(
                f"Operador no soportado en SpectralQuery: {self.operator!r}. "
                f"Operadores válidos: {sorted(ALLOWED_OPERATORS)}"
            )

    def to_sql_and_params(self, table_alias: str = "") -> Tuple[str, List[Any]]:
        prefix = f"{table_alias}." if table_alias else ""
        col_ident = f"{prefix}{self.column}"
        op = self.operator
        val = self.value

        if isinstance(val, datetime):
            val = val.isoformat()

        if op == "eq":
            if val is None:
                return f"{col_ident} IS NULL", []
            return f"{col_ident} = ?", [val]

        if op == "ne":
            if val is None:
                return f"{col_ident} IS NOT NULL", []
            return f"({col_ident} != ? OR {col_ident} IS NULL)", [val]

        if op == "gt":
            if val is None:
                raise ValueError(f"El operador '__gt' en '{self.column}' no admite None.")
            return f"{col_ident} > ?", [val]

        if op == "gte":
            if val is None:
                raise ValueError(f"El operador '__gte' en '{self.column}' no admite None.")
            return f"{col_ident} >= ?", [val]

        if op == "lt":
            if val is None:
                raise ValueError(f"El operador '__lt' en '{self.column}' no admite None.")
            return f"{col_ident} < ?", [val]

        if op == "lte":
            if val is None:
                raise ValueError(f"El operador '__lte' en '{self.column}' no admite None.")
            return f"{col_ident} <= ?", [val]

        if op == "in":
            if isinstance(val, (str, bytes)) or not isinstance(val, Iterable):
                raise ValueError(
                    f"El operador '__in' en '{self.column}' requiere una secuencia o iterable (no string)."
                )
            items = [v.isoformat() if isinstance(v, datetime) else v for v in val]
            if not items:
                return "1 = 0", []
            placeholders = ", ".join("?" for _ in items)
            return f"{col_ident} IN ({placeholders})", items

        if op == "contains":
            if not isinstance(val, str):
                raise ValueError(
                    f"El operador '__contains' en '{self.column}' requiere un string, recibido: {type(val)!r}"
                )
            return f"LOWER(CAST({col_ident} AS VARCHAR)) LIKE ('%' || LOWER(?) || '%')", [val]

        if op == "between":
            if not isinstance(val, (tuple, list)) or len(val) != 2:
                raise ValueError(
                    f"El operador 'between' en '{self.column}' requiere una tupla/lista de 2 elementos."
                )
            low = val[0].isoformat() if isinstance(val[0], datetime) else val[0]
            high = val[1].isoformat() if isinstance(val[1], datetime) else val[1]
            return f"{col_ident} BETWEEN ? AND ?", [low, high]

        raise ValueError(f"Operador no manejado: {op!r}")

    def to_dict(self) -> Dict[str, Any]:
        serialized_val = self.value
        if isinstance(serialized_val, datetime):
            serialized_val = serialized_val.isoformat()
        elif isinstance(serialized_val, tuple):
            serialized_val = list(serialized_val)
        return {
            "column": self.column,
            "operator": self.operator,
            "value": serialized_val,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FilterCondition:
        return cls(
            column=str(data["column"]),
            operator=str(data["operator"]),
            value=data["value"],
        )


def _normalize_scalar(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    if isinstance(v, np.generic):
        return v.item()
    return v


def _values_equal(a: Any, b: Any, rtol: float = 1e-7, atol: float = 1e-9) -> bool:
    na = _normalize_scalar(a)
    nb = _normalize_scalar(b)
    if na is None and nb is None:
        return True
    if na is None or nb is None:
        return False
    if isinstance(na, bool) or isinstance(nb, bool):
        return bool(na) is bool(nb)
    if isinstance(na, (int, float)) and isinstance(nb, (int, float)):
        return bool(np.isclose(float(na), float(nb), rtol=rtol, atol=atol))
    return na == nb


class SpectralQuery:
    """
    Motor de consultas fluido, inmutable y 100% parametrizado sobre `v_spectra_catalog`.

    No mantiene conexiones DuckDB abiertas en estado serializable, permitiendo su paso
    seguro a procesos workers o serialización a recetas JSON.
    """

    def __init__(
        self,
        catalog_or_storage: Union[
            str, Path, SpectralCatalogIndexer, SpectralStorageRepository
        ],
        *,
        storage_dir: Optional[Union[str, Path]] = None,
        _conditions: Optional[Tuple[FilterCondition, ...]] = None,
        _order_by: Optional[Tuple[Tuple[str, str], ...]] = None,
        _limit: Optional[int] = None,
    ) -> None:
        if isinstance(catalog_or_storage, SpectralCatalogIndexer):
            self.storage_dir = catalog_or_storage.storage_dir
            self.catalog_path = catalog_or_storage.catalog_path
        elif isinstance(catalog_or_storage, SpectralStorageRepository):
            self.storage_dir = catalog_or_storage.base_dir.resolve()
            self.catalog_path = self.storage_dir / "catalog.duckdb"
        else:
            p = Path(catalog_or_storage).resolve()
            if p.suffix.lower() == ".duckdb":
                self.catalog_path = p
                self.storage_dir = (
                    Path(storage_dir).resolve() if storage_dir is not None else p.parent
                )
            else:
                self.storage_dir = p
                self.catalog_path = p / "catalog.duckdb"

        self._conditions: Tuple[FilterCondition, ...] = _conditions or ()
        self._order_by: Tuple[Tuple[str, str], ...] = _order_by or (
            ("group_id", "ASC"),
            ("replicate_index", "ASC"),
            ("spectrum_id", "ASC"),
        )
        self._limit: Optional[int] = _limit

    def _clone(
        self,
        *,
        conditions: Optional[Tuple[FilterCondition, ...]] = None,
        order_by: Optional[Tuple[Tuple[str, str], ...]] = None,
        limit: Optional[int] = None,
    ) -> SpectralQuery:
        return SpectralQuery(
            self.catalog_path,
            storage_dir=self.storage_dir,
            _conditions=self._conditions if conditions is None else conditions,
            _order_by=self._order_by if order_by is None else order_by,
            _limit=self._limit if limit is None else limit,
        )

    def _ensure_catalog_ready(self) -> Path:
        """
        Verifica que el archivo `catalog.duckdb` exista; si fue borrado o aún no se ha creado,
        lo reconstruye automáticamente desde los ficheros Parquet/Zarr fuente de verdad.
        """
        cat_path = Path(self.catalog_path)
        if not cat_path.is_file():
            indexer = SpectralCatalogIndexer(self.storage_dir, catalog_path=cat_path)
            indexer.rebuild_catalog()
        return cat_path

    def _execute_df(self, sql: str, params: Sequence[Any]) -> pd.DataFrame:
        cat_path = self._ensure_catalog_ready()
        conn = duckdb.connect(str(cat_path), read_only=True)
        try:
            return conn.execute(sql, list(params)).df()
        finally:
            conn.close()

    # ──────────────────────────────────────────────────────────────────────────
    # API Fluida e Inmutable de Filtrado Seguro
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_filter_kwarg(key: str, value: Any) -> FilterCondition:
        if "__" in key:
            col_name, op_name = key.rsplit("__", 1)
        else:
            col_name, op_name = key, "eq"
        return FilterCondition(column=col_name, operator=op_name, value=value)

    def filter(self, **kwargs: Any) -> SpectralQuery:
        """
        Añade uno o más filtros parametrizados devolviendo una nueva instancia de `SpectralQuery`.

        Soporta:
        - Igualdad exacta: `sample_type="calibration_lamp"`, `grating_l_mm=3600.0`
        - Comparación: `integration_time_s__gte=0.05`, `central_wavelength_nm__lte=550.0`, `__gt`, `__lt`, `__ne`
        - Pertenencia: `sample_type__in=["sample", "blank"]`
        - Subcadena: `sample_name__contains="lamp"`, `source_file__contains=".SPE"`
        """
        new_conds = list(self._conditions)
        for k, v in kwargs.items():
            new_conds.append(self._parse_filter_kwarg(k, v))
        return self._clone(conditions=tuple(new_conds))

    def filter_wavelength_approx(
        self,
        target_nm: float,
        tolerance_nm: float = 2.0,
    ) -> SpectralQuery:
        """
        Filtra espectros cuya `central_wavelength_nm` se encuentre en
        `[target_nm - tolerance_nm, target_nm + tolerance_nm]` usando SQL parametrizado.
        """
        if isinstance(target_nm, bool) or not np.isfinite(float(target_nm)):
            raise ValueError(f"target_nm debe ser un número finito, recibido: {target_nm!r}")
        if isinstance(tolerance_nm, bool) or not np.isfinite(float(tolerance_nm)) or float(tolerance_nm) < 0.0:
            raise ValueError(
                f"tolerance_nm debe ser un número finito >= 0.0, recibido: {tolerance_nm!r}"
            )
        t_val = float(target_nm)
        tol_val = float(tolerance_nm)
        cond = FilterCondition(
            column="central_wavelength_nm",
            operator="between",
            value=(t_val - tol_val, t_val + tol_val),
        )
        return self._clone(conditions=self._conditions + (cond,))

    def filter_date_range(
        self,
        start: Optional[Union[str, datetime]] = None,
        end: Optional[Union[str, datetime]] = None,
    ) -> SpectralQuery:
        """
        Filtra por rango temporal de adquisición (`acquisition_time`).
        """
        q = self
        if start is not None:
            q = q.filter(acquisition_time__gte=start)
        if end is not None:
            q = q.filter(acquisition_time__lte=end)
        return q

    def order_by(self, *columns: str) -> SpectralQuery:
        """
        Define el orden de los resultados validando cada columna contra `ALLOWED_QUERY_COLUMNS`.
        Admite prefijo `'-'` o sufijo `' DESC'` para orden descendente.
        """
        parsed_orders: List[Tuple[str, str]] = []
        for raw_col in columns:
            token = raw_col.strip()
            direction = "ASC"
            if token.startswith("-"):
                direction = "DESC"
                col_name = token[1:].strip()
            elif token.upper().endswith(" DESC"):
                direction = "DESC"
                col_name = token[:-5].strip()
            elif token.upper().endswith(" ASC"):
                direction = "ASC"
                col_name = token[:-4].strip()
            else:
                col_name = token

            if col_name not in ALLOWED_QUERY_COLUMNS:
                raise ValueError(
                    f"Columna de ordenación no permitida: {col_name!r}. "
                    f"Columnas válidas: {sorted(ALLOWED_QUERY_COLUMNS)}"
                )
            parsed_orders.append((col_name, direction))

        if not parsed_orders:
            raise ValueError("order_by requiere al menos una columna válida.")
        return self._clone(order_by=tuple(parsed_orders))

    def limit(self, max_rows: int) -> SpectralQuery:
        """Limita el número máximo de filas devueltas usando `LIMIT ?` parametrizado."""
        if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 0:
            raise ValueError(f"limit requiere un entero >= 0, recibido: {max_rows!r}")
        return self._clone(limit=max_rows)

    def build_sql(
        self,
        view_name: str = "v_spectra_catalog",
        select_expr: str = "*",
    ) -> Tuple[str, List[Any]]:
        """
        Construye la sentencia SQL parametrizada (`?`) y su lista de parámetros vinculados.
        """
        if view_name not in ("v_spectra_catalog", "v_ml_conditions", "axes"):
            raise ValueError(f"Vista de catálogo no permitida: {view_name!r}")

        where_clauses: List[str] = []
        params: List[Any] = []

        for cond in self._conditions:
            clause, cond_params = cond.to_sql_and_params()
            where_clauses.append(clause)
            params.extend(cond_params)

        sql_parts = [f"SELECT {select_expr} FROM {view_name}"]
        if where_clauses:
            sql_parts.append("WHERE " + " AND ".join(where_clauses))

        if select_expr == "*" and self._order_by:
            order_str = ", ".join(f"{col} {direction}" for col, direction in self._order_by)
            sql_parts.append(f"ORDER BY {order_str}")

        if self._limit is not None and select_expr == "*":
            sql_parts.append("LIMIT ?")
            params.append(self._limit)

        return " ".join(sql_parts), params

    # ──────────────────────────────────────────────────────────────────────────
    # Métodos de Salida y Recuperación de Registros
    # ──────────────────────────────────────────────────────────────────────────

    def to_dataframe(self) -> pd.DataFrame:
        """
        Ejecuta la consulta parametrizada y devuelve un `pd.DataFrame` con los metadatos
        tabulares de los espectros que cumplen los filtros.
        """
        sql, params = self.build_sql(view_name="v_spectra_catalog", select_expr="*")
        return self._execute_df(sql, params)

    def to_ml_conditions_dataframe(self) -> pd.DataFrame:
        """
        Recupera las filas precalculadas de `v_ml_conditions` para los espectros que cumplen
        la consulta actual, sin necesidad de instanciar modelos Pydantic.
        """
        where_clauses: List[str] = []
        params: List[Any] = []
        for cond in self._conditions:
            clause, cond_params = cond.to_sql_and_params(table_alias="c")
            where_clauses.append(clause)
            params.extend(cond_params)

        sql_parts = [
            "SELECT m.* FROM v_ml_conditions m",
            "INNER JOIN v_spectra_catalog c ON m.spectrum_id = c.spectrum_id",
        ]
        if where_clauses:
            sql_parts.append("WHERE " + " AND ".join(where_clauses))
        if self._order_by:
            order_str = ", ".join(f"c.{col} {direction}" for col, direction in self._order_by)
            sql_parts.append(f"ORDER BY {order_str}")
        if self._limit is not None:
            sql_parts.append("LIMIT ?")
            params.append(self._limit)

        return self._execute_df(" ".join(sql_parts), params)

    def count(self) -> int:
        """Devuelve el número total de espectros que cumplen la consulta."""
        sql, params = self.build_sql(
            view_name="v_spectra_catalog",
            select_expr="COUNT(*) AS total_count",
        )
        df = self._execute_df(sql, params)
        return int(df["total_count"].iloc[0]) if not df.empty else 0

    def fetch_records(self) -> List[CanonicalSpectralRecord]:
        """
        Recupera la lista de `CanonicalSpectralRecord` completos (`metadata`, `wl`, `I`)
        a través de `SpectralStorageRepository` para todos los espectros que cumplen la consulta.
        """
        df = self.to_dataframe()
        if df.empty:
            return []
        repo = SpectralStorageRepository(self.storage_dir)
        return [repo.get_record(str(sid)) for sid in df["spectrum_id"].tolist()]

    # ──────────────────────────────────────────────────────────────────────────
    # Auditoría de Réplicas y Resolución Muestra <-> Blanco
    # ──────────────────────────────────────────────────────────────────────────

    def audit_group_consistency(self, group_id: str) -> Dict[str, Any]:
        """
        Agrupa las réplicas pertenecientes a `group_id` y audita sus parámetros físicos.

        Reporta qué campos físicos son idénticos en todas las réplicas (`consistent_fields`)
        y cuáles presentan discrepancias (`mismatched_fields`, p. ej. `central_wavelength_nm`
        variando en `W_lamp_0..7.SPE` frente a réplicas uniformes en `blanco.xlsx`).
        """
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("group_id debe ser un string no vacío.")

        df = (
            SpectralQuery(self.catalog_path, storage_dir=self.storage_dir)
            .filter(group_id=group_id)
            .order_by("replicate_index", "spectrum_id")
            .to_dataframe()
        )

        if df.empty:
            return {
                "group_id": group_id,
                "num_replicates": 0,
                "spectrum_ids": [],
                "source_files": [],
                "is_consistent": True,
                "consistent_fields": {},
                "mismatched_fields": {},
                "distinct_mismatched_values": {},
                "summary": f"Grupo '{group_id}' sin registros en el catálogo.",
            }

        consistent_fields: Dict[str, Any] = {}
        mismatched_fields: Dict[str, List[Any]] = {}
        distinct_mismatched: Dict[str, List[Any]] = {}

        for field in AUDITED_PHYSICAL_FIELDS:
            if field not in df.columns:
                continue
            raw_vals = [_normalize_scalar(v) for v in df[field].tolist()]
            first_val = raw_vals[0]
            all_same = all(_values_equal(first_val, v) for v in raw_vals[1:])

            if all_same:
                consistent_fields[field] = first_val
            else:
                mismatched_fields[field] = raw_vals
                unique_vals: List[Any] = []
                for v in raw_vals:
                    if not any(_values_equal(v, u) for u in unique_vals):
                        unique_vals.append(v)
                distinct_mismatched[field] = unique_vals

        is_consistent = len(mismatched_fields) == 0
        if is_consistent:
            summary = (
                f"Grupo '{group_id}' ({len(df)} réplicas): 100% consistente en todos los "
                "parámetros físicos auditados."
            )
        else:
            mismatch_keys = ", ".join(sorted(mismatched_fields.keys()))
            summary = (
                f"Grupo '{group_id}' ({len(df)} réplicas): detectado mismatch en "
                f"[{mismatch_keys}]."
            )

        return {
            "group_id": group_id,
            "num_replicates": int(len(df)),
            "spectrum_ids": [str(s) for s in df["spectrum_id"].tolist()],
            "source_files": [str(f) for f in df["source_file"].tolist()],
            "is_consistent": is_consistent,
            "consistent_fields": consistent_fields,
            "mismatched_fields": mismatched_fields,
            "distinct_mismatched_values": distinct_mismatched,
            "summary": summary,
        }

    def find_matching_blanks(
        self,
        spectrum_id_or_record: Union[str, CanonicalSpectralRecord, CanonicalMetadata],
        tolerance_s: float = 0.05,
    ) -> pd.DataFrame:
        """
        Resuelve blancos o corrientes de oscuridad (`sample_type IN ('blank', 'dark')`)
        candidatos para una muestra dada:
        1. Si el espectro define `blank_ref` explícito y existe en el catálogo, lo prioriza.
        2. Busca candidatos compatibles por `instrument_type`, `grating_l_mm` e
           `integration_time_s` dentro de `±tolerance_s`.
        """
        if isinstance(tolerance_s, bool) or float(tolerance_s) < 0.0:
            raise ValueError(f"tolerance_s debe ser >= 0.0, recibido: {tolerance_s!r}")

        if isinstance(spectrum_id_or_record, CanonicalSpectralRecord):
            target_meta = spectrum_id_or_record.metadata
            target_id = target_meta.spectrum_id
            blank_ref = target_meta.blank_ref
            inst_type = target_meta.instrument_type
            grating = target_meta.instrument_params.grating_l_mm
            int_time = target_meta.instrument_params.integration_time_s
        elif isinstance(spectrum_id_or_record, CanonicalMetadata):
            target_meta = spectrum_id_or_record
            target_id = target_meta.spectrum_id
            blank_ref = target_meta.blank_ref
            inst_type = target_meta.instrument_type
            grating = target_meta.instrument_params.grating_l_mm
            int_time = target_meta.instrument_params.integration_time_s
        elif isinstance(spectrum_id_or_record, str):
            target_id = spectrum_id_or_record.strip().lower()
            target_df = (
                SpectralQuery(self.catalog_path, storage_dir=self.storage_dir)
                .filter(spectrum_id=target_id)
                .to_dataframe()
            )
            if target_df.empty:
                raise KeyError(
                    f"spectrum_id {spectrum_id_or_record!r} no encontrado en el catálogo."
                )
            row = target_df.iloc[0]
            blank_ref = _normalize_scalar(row.get("blank_ref"))
            inst_type = str(row["instrument_type"])
            grating = _normalize_scalar(row.get("grating_l_mm"))
            int_time = _normalize_scalar(row.get("integration_time_s"))
        else:
            raise TypeError(
                "spectrum_id_or_record debe ser un spectrum_id (str), CanonicalSpectralRecord o CanonicalMetadata."
            )

        results: List[pd.DataFrame] = []

        # 1. Resolución por blank_ref explícito
        if blank_ref is not None and str(blank_ref).strip():
            explicit_df = (
                SpectralQuery(self.catalog_path, storage_dir=self.storage_dir)
                .filter(spectrum_id=str(blank_ref).strip().lower())
                .to_dataframe()
            )
            if not explicit_df.empty:
                explicit_df = explicit_df.copy()
                explicit_df["match_type"] = "explicit_blank_ref"
                explicit_df["time_diff_s"] = 0.0
                results.append(explicit_df)

        # 2. Resolución por coincidencia física parametrizada
        candidate_query = (
            SpectralQuery(self.catalog_path, storage_dir=self.storage_dir)
            .filter(
                sample_type__in=["blank", "dark"],
                instrument_type=inst_type,
                spectrum_id__ne=target_id,
            )
        )
        if grating is not None:
            candidate_query = candidate_query.filter(grating_l_mm=float(grating))
        if int_time is not None:
            t_val = float(int_time)
            tol = float(tolerance_s)
            candidate_query = candidate_query.filter(
                integration_time_s__gte=max(0.0, t_val - tol),
                integration_time_s__lte=t_val + tol,
            )

        phys_df = candidate_query.to_dataframe()
        if not phys_df.empty:
            phys_df = phys_df.copy()
            phys_df["match_type"] = "physical_match"
            if int_time is not None:
                phys_df["time_diff_s"] = np.abs(
                    phys_df["integration_time_s"].astype(float) - float(int_time)
                )
            else:
                phys_df["time_diff_s"] = 0.0
            phys_df.sort_values(
                by=["time_diff_s", "replicate_index", "spectrum_id"],
                inplace=True,
            )
            results.append(phys_df)

        if not results:
            empty_df = phys_df.copy()
            empty_df["match_type"] = pd.Series(dtype="object")
            empty_df["time_diff_s"] = pd.Series(dtype="float64")
            return empty_df

        combined = pd.concat(results, ignore_index=True)
        combined.drop_duplicates(subset=["spectrum_id"], keep="first", inplace=True)
        return combined.reset_index(drop=True)

    # ──────────────────────────────────────────────────────────────────────────
    # Serialización Reproducible de Recetas de Consulta (JSON-safe)
    # ──────────────────────────────────────────────────────────────────────────

    def to_recipe_dict(self) -> Dict[str, Any]:
        """
        Exporta la consulta actual a un diccionario serializable en JSON y reproducible.
        """
        return {
            "recipe_version": SCHEMA_VERSION,
            "storage_dir": self.storage_dir.as_posix(),
            "catalog_path": Path(self.catalog_path).as_posix(),
            "filters": [c.to_dict() for c in self._conditions],
            "order_by": [[col, direction] for col, direction in self._order_by],
            "limit": self._limit,
        }

    @classmethod
    def from_recipe_dict(
        cls,
        recipe: Dict[str, Any],
        catalog_or_storage: Optional[
            Union[str, Path, SpectralCatalogIndexer, SpectralStorageRepository]
        ] = None,
    ) -> SpectralQuery:
        """
        Reconstruye una instancia idéntica de `SpectralQuery` a partir de un diccionario
        generado por `to_recipe_dict()`.
        """
        if not isinstance(recipe, dict):
            raise TypeError("recipe debe ser un diccionario.")

        target = catalog_or_storage or recipe.get("catalog_path") or recipe.get("storage_dir")
        if target is None:
            raise ValueError(
                "Se requiere catalog_or_storage o 'storage_dir'/'catalog_path' en la receta."
            )

        storage_dir = recipe.get("storage_dir") if catalog_or_storage is None else None
        conditions = tuple(
            FilterCondition.from_dict(item) for item in recipe.get("filters", [])
        )

        raw_order = recipe.get("order_by")
        if raw_order:
            order_by: Optional[Tuple[Tuple[str, str], ...]] = tuple(
                (str(col), str(direction).upper()) for col, direction in raw_order
            )
            for col, direction in order_by:
                if col not in ALLOWED_QUERY_COLUMNS or direction not in ("ASC", "DESC"):
                    raise ValueError(f"Orden inválido en receta: {(col, direction)!r}")
        else:
            order_by = None

        raw_limit = recipe.get("limit")
        limit = int(raw_limit) if raw_limit is not None else None

        return cls(
            target,
            storage_dir=storage_dir,
            _conditions=conditions,
            _order_by=order_by,
            _limit=limit,
        )
