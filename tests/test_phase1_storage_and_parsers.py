"""
Tests de Fase 1 (Subfase 1A + 1B): Parsers Ópticos Canónicos y Capa de Persistencia
(`AxisStore`, `ParquetSpectrumStore`, `ZarrHypercubeStore`, `SpectralStorageRepository`).

Verifica:
1. Ida y vuelta (*round-trip*: parsear -> Parquet/Zarr -> leer) con fidelidad numérica bit a bit
   (`rtol=0, atol=0`) y conservación exacta de `dtype` y `CanonicalMetadata` en TODOS los
   archivos ópticos de `dataFiles/`:
   - `Gain5.SPE` (SPE v2.2, 1D simple -> Parquet)
   - `Testfile_Single_SPE3.spe` (SPE v3.0, 1D no uniforme -> Parquet)
   - `W_lamp_0..7.SPE` (SPE v2.2, serie de 8 archivos -> Parquet)
   - `blanco.xlsx` (AvaSpec Mini, 30 réplicas 1D con eje compartido -> Parquet)
   - `imagen_espectral_310.SPE` (SPE v2.2, hipercubo 3D `(5, 256, 1024)` -> Zarr v3)
2. Idempotencia estricta: reingestar dos veces los mismos archivos no duplica `spectrum_id` ni `axis_id`.
3. Inmutabilidad absoluta de los archivos crudos en `dataFiles/`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectral.models import compute_checksum
from spectral.parsers import CanonicalSpeParser, CanonicalXLSXParser
from spectral.storage import AxisStore, SpectralStorageRepository

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataFiles"

EXPECTED_SHA256_PREFIXES = {
    "Gain5.SPE": "6470e0c9227e9db2",
    "Testfile_Single_SPE3.spe": "24ce163eb88b09ac",
    "W_lamp_0.SPE": "beaa5949d8b644e2",
    "W_lamp_1.SPE": "5515990d7fd66b83",
    "W_lamp_2.SPE": "da5ca02512fdf7fc",
    "W_lamp_3.SPE": "4956065bcba7e1bc",
    "W_lamp_4.SPE": "f91b0e24914b46a0",
    "W_lamp_5.SPE": "9399d0784711555c",
    "W_lamp_6.SPE": "c5a3529e5cb218b0",
    "W_lamp_7.SPE": "d2d33773b27262bd",
    "imagen_espectral_310.SPE": "acb62b5fe5e5a262",
    "blanco.xlsx": "39efd9cc511e7c75",
}


def test_axis_store_idempotence_and_round_trip(tmp_path: Path) -> None:
    store = AxisStore(tmp_path / "axes.parquet")
    wl_non_uniform = np.array([200.125, 200.65, 201.4, 202.95], dtype=np.float64)

    aid1 = store.upsert_axis(wl_non_uniform, axis_type="wavelength", axis_unit="nm")
    aid2 = store.upsert_axis(wl_non_uniform, axis_type="wavelength", axis_unit="nm")

    assert aid1 == aid2
    assert store.count() == 1

    # Reabrir desde disco para verificar persistencia Parquet
    reopened = AxisStore(tmp_path / "axes.parquet")
    assert reopened.count() == 1
    recovered_wl = reopened.get_axis(aid1)
    np.testing.assert_allclose(recovered_wl, wl_non_uniform, rtol=0, atol=0)
    assert np.array_equal(recovered_wl, wl_non_uniform)
    rec_info = reopened.get_axis_record(aid1)
    assert rec_info["is_uniform"] is False


def test_round_trip_spe_1d_single_v2_and_v3(tmp_path: Path) -> None:
    repo = SpectralStorageRepository(tmp_path)
    spe_parser = CanonicalSpeParser()

    # 1. Gain5.SPE (SPE v2.2)
    recs_gain5 = spe_parser.parse_records(DATA_DIR / "Gain5.SPE")
    assert len(recs_gain5) == 1
    orig_g5 = recs_gain5[0]
    assert orig_g5.metadata.storage_target == "parquet"
    assert orig_g5.metadata.instrument_params.detector_temp_c == pytest.approx(-20.0)

    sid_g5 = repo.store_record(orig_g5)
    loaded_g5 = repo.get_record(sid_g5)

    assert loaded_g5.metadata == orig_g5.metadata
    assert loaded_g5.I.dtype == orig_g5.I.dtype == np.uint16
    np.testing.assert_allclose(loaded_g5.wl, orig_g5.wl, rtol=0, atol=0)
    np.testing.assert_allclose(loaded_g5.I, orig_g5.I, rtol=0, atol=0)

    # 2. Testfile_Single_SPE3.spe (SPE v3.0)
    recs_spe3 = spe_parser.parse_records(DATA_DIR / "Testfile_Single_SPE3.spe")
    assert len(recs_spe3) == 1
    orig_s3 = recs_spe3[0]
    assert orig_s3.metadata.storage_target == "parquet"
    assert orig_s3.metadata.instrument_params.integration_time_s == pytest.approx(3.0, rel=1e-6)
    assert orig_s3.metadata.instrument_params.detector_temp_c == pytest.approx(-47.0)

    sid_s3 = repo.store_record(orig_s3)
    loaded_s3 = repo.get_record(sid_s3)

    assert loaded_s3.metadata == orig_s3.metadata
    assert loaded_s3.I.dtype == orig_s3.I.dtype == np.float32
    np.testing.assert_allclose(loaded_s3.wl, orig_s3.wl, rtol=0, atol=0)
    np.testing.assert_allclose(loaded_s3.I, orig_s3.I, rtol=0, atol=0)


def test_round_trip_w_lamp_series_parquet(tmp_path: Path) -> None:
    repo = SpectralStorageRepository(tmp_path)
    spe_parser = CanonicalSpeParser()

    w_paths = [DATA_DIR / f"W_lamp_{i}.SPE" for i in range(8)]
    orig_records = spe_parser.parse_group_records(w_paths)
    assert len(orig_records) == 8

    stored_ids = repo.store_records(orig_records)
    assert len(stored_ids) == 8
    assert repo.parquet_store.count() == 8
    assert repo.axis_store.count() == 8

    # Reabrir repositorio desde disco y recuperar por group_id
    repo_reopened = SpectralStorageRepository(tmp_path)
    loaded_group = repo_reopened.get_group_records("W_lamp")
    assert len(loaded_group) == 8

    for orig, loaded in zip(orig_records, loaded_group):
        assert loaded.metadata == orig.metadata
        assert loaded.I.dtype == orig.I.dtype == np.uint16
        np.testing.assert_allclose(loaded.wl, orig.wl, rtol=0, atol=0)
        np.testing.assert_allclose(loaded.I, orig.I, rtol=0, atol=0)


def test_round_trip_blanco_xlsx_parquet_and_axis_deduplication(tmp_path: Path) -> None:
    repo = SpectralStorageRepository(tmp_path)
    xlsx_parser = CanonicalXLSXParser()

    orig_records = xlsx_parser.parse_records(DATA_DIR / "blanco.xlsx")
    assert len(orig_records) == 30

    repo.store_records(orig_records)
    assert repo.parquet_store.count() == 30
    # Las 30 réplicas comparten exactamente el mismo eje -> 1 sola fila en axes.parquet
    assert repo.axis_store.count() == 1

    repo_reopened = SpectralStorageRepository(tmp_path)
    loaded_group = repo_reopened.get_group_records("blanco")
    assert len(loaded_group) == 30

    for orig, loaded in zip(orig_records, loaded_group):
        assert loaded.metadata == orig.metadata
        assert loaded.I.dtype == orig.I.dtype == np.float64
        np.testing.assert_allclose(loaded.wl, orig.wl, rtol=0, atol=0)
        np.testing.assert_allclose(loaded.I, orig.I, rtol=0, atol=0)


def test_round_trip_hypercube_3d_zarr(tmp_path: Path) -> None:
    repo = SpectralStorageRepository(tmp_path)
    spe_parser = CanonicalSpeParser()

    recs_cube = spe_parser.parse_records(DATA_DIR / "imagen_espectral_310.SPE")
    assert len(recs_cube) == 1
    orig_cube = recs_cube[0]
    assert orig_cube.metadata.storage_target == "zarr"
    assert orig_cube.I.shape == (5, 256, 1024)
    assert orig_cube.I.dtype == np.int32
    assert orig_cube.metadata.instrument_params.detector_temp_c == pytest.approx(-30.0)
    assert orig_cube.metadata.instrument_params.laser_wavelength_nm is None

    sid_cube = repo.store_record(orig_cube)
    assert repo.zarr_store.count() == 1
    assert repo.parquet_store.count() == 0

    repo_reopened = SpectralStorageRepository(tmp_path)
    loaded_cube = repo_reopened.get_record(sid_cube)

    assert loaded_cube.metadata == orig_cube.metadata
    assert loaded_cube.I.shape == (5, 256, 1024)
    assert loaded_cube.I.dtype == np.int32
    np.testing.assert_allclose(loaded_cube.wl, orig_cube.wl, rtol=0, atol=0)
    np.testing.assert_allclose(loaded_cube.I, orig_cube.I, rtol=0, atol=0)

    # Verificar acceso selectivo por chunk/frame individual (frame 3)
    frame_3 = repo_reopened.zarr_store.get_frame(sid_cube, frame_index=3)
    assert frame_3.shape == (256, 1024)
    assert frame_3.dtype == np.int32
    np.testing.assert_allclose(frame_3, orig_cube.I[3], rtol=0, atol=0)


def test_full_directory_reingestion_idempotence_and_raw_immutability(tmp_path: Path) -> None:
    repo = SpectralStorageRepository(tmp_path)
    spe_parser = CanonicalSpeParser()
    xlsx_parser = CanonicalXLSXParser()

    def ingest_all() -> None:
        repo.store_records(spe_parser.parse_records(DATA_DIR / "Gain5.SPE"))
        repo.store_records(spe_parser.parse_records(DATA_DIR / "Testfile_Single_SPE3.spe"))
        repo.store_records(
            spe_parser.parse_group_records([DATA_DIR / f"W_lamp_{i}.SPE" for i in range(8)])
        )
        repo.store_records(spe_parser.parse_records(DATA_DIR / "imagen_espectral_310.SPE"))
        repo.store_records(xlsx_parser.parse_records(DATA_DIR / "blanco.xlsx"))

    # Primera ingesta completa
    ingest_all()
    assert repo.parquet_store.count() == 40  # 1 + 1 + 8 + 30
    assert repo.zarr_store.count() == 1      # 1 hipercubo 3D
    assert repo.axis_store.count() == 12     # 1 + 1 + 8 + 1 + 1 ejes únicos
    assert len(repo.list_all_metadata()) == 41

    # Segunda ingesta completa del mismo directorio (debe ser 100% idempotente)
    ingest_all()
    assert repo.parquet_store.count() == 40
    assert repo.zarr_store.count() == 1
    assert repo.axis_store.count() == 12
    all_meta = repo.list_all_metadata()
    assert len(all_meta) == 41
    assert len({m.spectrum_id for m in all_meta}) == 41

    # Certificar que ningún archivo crudo en dataFiles/ ha sido modificado
    for fname, expected_prefix in EXPECTED_SHA256_PREFIXES.items():
        actual_sha = compute_checksum(DATA_DIR / fname)
        assert actual_sha.startswith(expected_prefix), f"Checksum alterado en {fname}"
