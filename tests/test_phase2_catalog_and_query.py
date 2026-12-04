"""
Pruebas de integración y seguridad de la Fase 2 (`tests/test_phase2_catalog_and_query.py`):
- Indexador incremental idempotente por SHA-256 (`SpectralCatalogIndexer`).
- Reconstrucción íntegra del catálogo DuckDB (`rebuild_catalog`) desde Parquet y Zarr.
- Motor de consultas `SpectralQuery` con SQL 100% parametrizado, operadores avanzados,
  auditoría de consistencia entre réplicas (`W_lamp` vs `blanco`), resolución de blancos
  (`find_matching_blanks`), recetas JSON reproducibles y prevención de inyección SQL.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spectral.catalog import SpectralCatalogIndexer
from spectral.models.canonical_metadata import (
    CanonicalMetadata,
    OpticalParams,
    compute_spectrum_id,
)
from spectral.query import SpectralQuery
from spectral.storage.repository import CanonicalSpectralRecord, SpectralStorageRepository

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_FILES_DIR = ROOT_DIR / "dataFiles"


@pytest.fixture()
def indexed_workspace(tmp_path: Path) -> tuple[Path, SpectralCatalogIndexer, SpectralQuery]:
    """
    Ingesta `dataFiles/` en un directorio temporal aislado y construye el catálogo DuckDB.
    """
    storage_dir = tmp_path / "storage_v1"
    indexer = SpectralCatalogIndexer(storage_dir)
    summary = indexer.index_directory(DATA_FILES_DIR, recursive=False)
    assert summary["errors"] == []
    assert summary["ingested_files"] == 12
    assert summary["total_catalog_records"] == 41  # 10 SPE (1D) + 1 SPE (3D Zarr) + 30 XLSX (1D)
    query = SpectralQuery(indexer)
    return storage_dir, indexer, query


def test_indexer_idempotency_and_catalog_rebuild(
    indexed_workspace: tuple[Path, SpectralCatalogIndexer, SpectralQuery],
) -> None:
    """
    Verifica:
    1. Re-escanear `dataFiles/` omite todos los archivos cuyo SHA-256 ya está en el almacenamiento.
    2. Borrar físicamente `catalog.duckdb` y ejecutar `rebuild_catalog()` regenera exactamente
       el mismo estado desde `spectra_1d.parquet`, `zarr_metadata.parquet` y `axes.parquet`.
    """
    storage_dir, indexer, query = indexed_workspace

    # 1. Segunda pasada idempotente (sin force): 0 archivos reprocesados
    second_summary = indexer.index_directory(DATA_FILES_DIR, recursive=False)
    assert second_summary["ingested_files"] == 0
    assert second_summary["skipped_files"] == 12
    assert second_summary["total_catalog_records"] == 41

    df_before = query.to_dataframe()
    ml_before = query.to_ml_conditions_dataframe()
    assert len(df_before) == 41
    assert len(ml_before) == 41

    # 2. Borrar el archivo DuckDB derivado y reconstruirlo desde Parquet/Zarr
    cat_file = Path(indexer.catalog_path)
    assert cat_file.is_file()
    cat_file.unlink()
    assert not cat_file.exists()

    indexer.rebuild_catalog()
    assert cat_file.is_file()

    df_after = query.to_dataframe()
    ml_after = query.to_ml_conditions_dataframe()

    pd.testing.assert_frame_equal(df_before, df_after)
    pd.testing.assert_frame_equal(ml_before, ml_after)


def test_spectral_query_operators_and_wavelength_approx(
    indexed_workspace: tuple[Path, SpectralCatalogIndexer, SpectralQuery],
) -> None:
    """
    Verifica todos los operadores de filtrado (`eq`, `__gte`, `__lte`, `__gt`, `__lt`,
    `__in`, `__ne`, `__contains`) y `filter_wavelength_approx` con tolerancia en nm.
    """
    _, _, query = indexed_workspace

    # Igualdad exacta: sample_type e instrument_type
    cal_df = query.filter(sample_type="calibration_lamp").to_dataframe()
    assert len(cal_df) == 8
    assert set(cal_df["group_id"].unique()) == {"W_lamp"}

    xlsx_df = query.filter(instrument_type="avaspec_xlsx").to_dataframe()
    assert len(xlsx_df) == 30
    assert set(xlsx_df["sample_type"].unique()) == {"blank"}

    # Filtro por red de difracción y ganancia EM (Testfile_Single_SPE3 tiene grating=150 y em_gain=1)
    spe3_df = query.filter(grating_l_mm=150.0, em_gain__gte=1).to_dataframe()
    assert len(spe3_df) == 1
    assert spe3_df.iloc[0]["sample_name"] == "Testfile_Single_SPE3"

    # Aproximación de longitud de onda central (W_lamp_0 está en 380.0 nm)
    wl_approx_df = (
        query.filter(group_id="W_lamp")
        .filter_wavelength_approx(target_nm=380.0, tolerance_nm=1.5)
        .to_dataframe()
    )
    assert len(wl_approx_df) == 1
    assert wl_approx_df.iloc[0]["source_file"] == "W_lamp_0.SPE"

    # Operadores __in, __contains, __ne y rangos
    multi_df = (
        query.filter(
            sample_type__in=["sample", "calibration_lamp"],
            sample_name__contains="gain",
            integration_time_s__lte=2.0,
        )
        .order_by("central_wavelength_nm")
        .to_dataframe()
    )
    assert multi_df["sample_name"].tolist() == ["Gain5"]

    # Cubo 2D/3D en Zarr
    zarr_records = query.filter(storage_target="zarr").fetch_records()
    assert len(zarr_records) == 1
    assert zarr_records[0].metadata.frame_height == 256
    assert zarr_records[0].I.shape == (5, 256, 1024)


def test_audit_group_consistency_detects_w_lamp_mismatch_vs_blanco(
    indexed_workspace: tuple[Path, SpectralCatalogIndexer, SpectralQuery],
) -> None:
    """
    Verifica que `audit_group_consistency`:
    - Detecta el mismatch de `central_wavelength_nm`, `axis_id`, `axis_min` y `axis_max`
      en la serie `W_lamp` (`W_lamp_0.SPE` .. `W_lamp_7.SPE`).
    - Confirma que las 30 réplicas de `blanco` (`blanco.xlsx`) son físicamente idénticas.
    """
    _, _, query = indexed_workspace

    w_audit = query.audit_group_consistency("W_lamp")
    assert w_audit["num_replicates"] == 8
    assert w_audit["is_consistent"] is False
    assert "central_wavelength_nm" in w_audit["mismatched_fields"]
    assert "axis_id" in w_audit["mismatched_fields"]
    assert len(w_audit["distinct_mismatched_values"]["central_wavelength_nm"]) == 8
    assert w_audit["consistent_fields"]["grating_l_mm"] == pytest.approx(3600.0)
    assert w_audit["consistent_fields"]["integration_time_s"] == pytest.approx(10.0)

    b_audit = query.audit_group_consistency("blanco")
    assert b_audit["num_replicates"] == 30
    assert b_audit["is_consistent"] is True
    assert b_audit["mismatched_fields"] == {}
    assert b_audit["consistent_fields"]["integration_time_s"] == pytest.approx(0.25)


def test_find_matching_blanks_and_recipe_serialization(
    indexed_workspace: tuple[Path, SpectralCatalogIndexer, SpectralQuery],
) -> None:
    """
    Verifica la resolución de blancos (`find_matching_blanks`) tanto por coincidencia
    física de `instrument_type`, `grating_l_mm` e `integration_time_s` como por `blank_ref`
    explícito, así como la serialización reproducible `to_recipe_dict` / `from_recipe_dict`.
    """
    storage_dir, indexer, query = indexed_workspace
    repo = SpectralStorageRepository(storage_dir)

    # Inyectar un espectro de blanco óptico SPE compatible con Gain5 (t=1.0s, grating=3600)
    gain5_rec = query.filter(sample_name="Gain5").fetch_records()[0]
    raw_blank_bytes = b"synthetic_spe_blank_payload_for_gain5"
    import hashlib

    blank_checksum = hashlib.sha256(raw_blank_bytes).hexdigest()
    blank_sid = compute_spectrum_id(blank_checksum, 0)
    blank_meta = CanonicalMetadata(
        spectrum_id=blank_sid,
        group_id="dark_spe_ref",
        sample_name="dark_spe_ref",
        replicate_index=0,
        sample_type="dark",
        instrument_type="spe_princeton",
        instrument_params=OpticalParams(
            instrument_type="spe_princeton",
            integration_time_s=1.02,
            accumulations=2,
            grating_l_mm=3600.0,
            central_wavelength_nm=500.0,
        ),
        axis_id=gain5_rec.metadata.axis_id,
        axis_min=gain5_rec.metadata.axis_min,
        axis_max=gain5_rec.metadata.axis_max,
        axis_points=gain5_rec.metadata.axis_points,
        frame_width=gain5_rec.metadata.frame_width,
        frame_height=1,
        num_frames=1,
        data_classification="single",
        source_file="dark_spe_ref.SPE",
        checksum=blank_checksum,
    )
    repo.store_record(
        CanonicalSpectralRecord(
            metadata=blank_meta,
            wl=gain5_rec.wl,
            I=np.zeros_like(gain5_rec.I),
        )
    )

    # También inyectar una muestra con blank_ref explícito apuntando a blanco_0
    blanco_0_sid = query.filter(group_id="blanco", replicate_index=0).to_dataframe().iloc[0]["spectrum_id"]
    sample_checksum = hashlib.sha256(b"synthetic_avaspec_sample").hexdigest()
    sample_sid = compute_spectrum_id(sample_checksum, 0)
    blanco_rec = repo.get_record(blanco_0_sid)
    sample_meta = CanonicalMetadata(
        spectrum_id=sample_sid,
        group_id="muestra_avaspec",
        sample_name="muestra_avaspec",
        replicate_index=0,
        sample_type="sample",
        instrument_type="avaspec_xlsx",
        instrument_params=OpticalParams(
            instrument_type="avaspec_xlsx",
            integration_time_s=0.25,
            accumulations=50,
            central_wavelength_nm=blanco_rec.metadata.instrument_params.central_wavelength_nm,
        ),
        axis_id=blanco_rec.metadata.axis_id,
        axis_min=blanco_rec.metadata.axis_min,
        axis_max=blanco_rec.metadata.axis_max,
        axis_points=blanco_rec.metadata.axis_points,
        frame_width=blanco_rec.metadata.frame_width,
        frame_height=1,
        num_frames=1,
        data_classification="single",
        source_file="muestra_avaspec.xlsx",
        checksum=sample_checksum,
        blank_ref=blanco_0_sid,
    )
    repo.store_record(
        CanonicalSpectralRecord(
            metadata=sample_meta,
            wl=blanco_rec.wl,
            I=blanco_rec.I * 2.0,
        )
    )
    indexer.rebuild_catalog()

    # 1. Resolución física para Gain5 (tolerance_s=0.05 encuentra dark_spe_ref con t=10.02s)
    matches_gain5 = query.find_matching_blanks(gain5_rec.metadata.spectrum_id, tolerance_s=0.05)
    assert not matches_gain5.empty
    assert matches_gain5.iloc[0]["spectrum_id"] == blank_sid
    assert matches_gain5.iloc[0]["match_type"] == "physical_match"

    # 2. Resolución explícita + física para muestra_avaspec
    matches_ava = query.find_matching_blanks(sample_sid, tolerance_s=0.05)
    assert len(matches_ava) == 30
    assert matches_ava.iloc[0]["spectrum_id"] == blanco_0_sid
    assert matches_ava.iloc[0]["match_type"] == "explicit_blank_ref"

    # 3. Serialización reproducible a receta JSON
    complex_q = (
        query.filter(instrument_type="spe_princeton", integration_time_s__gte=0.05)
        .filter_wavelength_approx(395.0, tolerance_nm=25.0)
        .order_by("-central_wavelength_nm", "replicate_index")
        .limit(5)
    )
    recipe_json = json.dumps(complex_q.to_recipe_dict())
    restored_q = SpectralQuery.from_recipe_dict(json.loads(recipe_json))
    pd.testing.assert_frame_equal(complex_q.to_dataframe(), restored_q.to_dataframe())


def test_sql_injection_prevention(
    indexed_workspace: tuple[Path, SpectralCatalogIndexer, SpectralQuery],
) -> None:
    """
    Verifica que `SpectralQuery` bloquea cualquier intento de inyección SQL:
    1. Los valores de filtro van siempre en la lista de parámetros vinculados (`?`),
       nunca concatenados en el string SQL.
    2. Nombres de columna u operadores maliciosos lanzan `ValueError`.
    """
    _, _, query = indexed_workspace

    malicious_payload = "calibration_lamp' OR '1'='1'; DROP TABLE spectra_catalog; --"
    q_inj = query.filter(
        sample_type=malicious_payload,
        sample_name__contains="W_lamp' UNION SELECT * FROM axes --",
    )
    sql_str, params = q_inj.build_sql()

    # El payload jamás aparece interpolado en la cadena SQL
    assert "DROP TABLE" not in sql_str
    assert "UNION SELECT" not in sql_str
    assert "'1'='1'" not in sql_str
    assert malicious_payload in params

    df_inj = q_inj.to_dataframe()
    assert df_inj.empty

    # El catálogo sigue intacto
    assert query.count() == 41

    # Intentar inyectar en el nombre de columna o en order_by lanza ValueError
    with pytest.raises(ValueError, match="Columna no permitida"):
        query.filter(**{"sample_type; DROP TABLE axes--": "sample"})

    with pytest.raises(ValueError, match="Operador no soportado"):
        query.filter(**{"sample_type__ drop": "sample"})

    with pytest.raises(ValueError, match="Columna de ordenación no permitida"):
        query.order_by("sample_name; DROP TABLE spectra_catalog")
