"""
Suite de validación de contratos congelados `CanonicalMetadata` v0.1 (Fase 0 · Espectroscopía Óptica).
Verifica determinismo, idempotencia, prohibición de centinelas, unión discriminada e ingesta de
todos los ficheros reales de `dataFiles/` sin alterar jamás ningún archivo crudo.

Ejecutable tanto con `pytest` como directamente con `python tests/test_canonical_metadata.py`.
"""

from __future__ import annotations

import io
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
SPECTRAL_PROCESSOR_DIR = ROOT_DIR / "SPECTRAL_PROCESSOR"
if str(SPECTRAL_PROCESSOR_DIR) not in sys.path:
    sys.path.insert(0, str(SPECTRAL_PROCESSOR_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from SPECTRAL_PROCESSOR.parsers.spe_parser import SpeParser
from SPECTRAL_PROCESSOR.parsers.xlsx_parser import XLSXParser
from spectral.models import (
    CanonicalMetadata,
    OpticalParams,
    build_canonical_from_spe,
    build_canonical_list_from_xlsx,
    compute_axis_id,
    compute_checksum,
    compute_spectrum_id,
)

DATA_DIR = ROOT_DIR / "dataFiles"


class TestCanonicalMetadataV01(unittest.TestCase):
    """Validación exhaustiva de CanonicalMetadata v0.1 y datos ópticos reales."""

    def test_compute_checksum_idempotent_and_stream_safe(self) -> None:
        spe_path = DATA_DIR / "Gain5.SPE"
        c1 = compute_checksum(spe_path)
        c2 = compute_checksum(str(spe_path))
        raw_bytes = spe_path.read_bytes()
        c3 = compute_checksum(raw_bytes)

        buf = io.BytesIO(raw_bytes)
        buf.seek(128)
        c4 = compute_checksum(buf)
        self.assertEqual(buf.tell(), 128)  # Restaura la posición original del stream

        self.assertEqual(c1, c2)
        self.assertEqual(c2, c3)
        self.assertEqual(c3, c4)
        self.assertEqual(len(c1), 64)

    def test_compute_spectrum_id_deterministic(self) -> None:
        checksum = compute_checksum(DATA_DIR / "Gain5.SPE")
        s0_a = compute_spectrum_id(checksum, 0)
        s0_b = compute_spectrum_id(checksum.upper(), 0)
        s1 = compute_spectrum_id(checksum, 1)

        self.assertEqual(s0_a, s0_b)
        self.assertNotEqual(s0_a, s1)
        self.assertEqual(len(s0_a), 64)

        with self.assertRaisesRegex(ValueError, "checksum inválido"):
            compute_spectrum_id("not_a_sha256", 0)

        with self.assertRaisesRegex(ValueError, "replicate_index"):
            compute_spectrum_id(checksum, -1)

    def test_compute_axis_id_normalization_and_immutability(self) -> None:
        wl = np.array([300.0, -0.0, 500.25, 800.5], dtype=np.float64)
        wl_copy = wl.copy()
        wl_plus_zero = np.array([300.0, +0.0, 500.25, 800.5], dtype=np.float64)

        aid_1 = compute_axis_id(wl)
        aid_2 = compute_axis_id(wl_plus_zero)
        aid_3 = compute_axis_id(list(wl_plus_zero))

        self.assertEqual(aid_1, aid_2)
        self.assertEqual(aid_2, aid_3)
        self.assertTrue(np.array_equal(wl, wl_copy))  # No muta el array de entrada

        with self.assertRaisesRegex(ValueError, "1D"):
            compute_axis_id(np.ones((4, 2)))

        with self.assertRaisesRegex(ValueError, "vacío"):
            compute_axis_id(np.array([]))

        with self.assertRaisesRegex(ValueError, "no finitos"):
            compute_axis_id(np.array([400.0, np.nan, 500.0]))

    def test_optical_params_rejects_sentinel_values(self) -> None:
        sentinel_cases = [
            ("integration_time_s", 0),
            ("integration_time_s", -1.0),
            ("accumulations", 0),
            ("accumulations", -1),
            ("grating_l_mm", 0.0),
            ("grating_l_mm", -300.0),
            ("central_wavelength_nm", 0.0),
            ("central_wavelength_nm", -1.0),
            ("slit_width_um", 0.0),
            ("slit_width_um", -10.0),
            ("laser_wavelength_nm", 0.0),
            ("em_gain", 0),
            ("em_gain", -1),
            ("analog_gain", ""),
            ("analog_gain", "0"),
            ("analog_gain", "-1"),
            ("detector_name", ""),
            ("detector_name", "-1"),
        ]
        for field_name, bad_value in sentinel_cases:
            with self.subTest(field_name=field_name, bad_value=bad_value):
                with self.assertRaises(ValidationError):
                    OpticalParams(instrument_type="spe_princeton", **{field_name: bad_value})

    def test_optical_params_allows_none_and_negative_celsius_temp(self) -> None:
        params = OpticalParams(
            instrument_type="avaspec_xlsx",
            integration_time_s=0.25,
            accumulations=50,
            grating_l_mm=None,
            central_wavelength_nm=622.464,
            analog_gain=None,
            em_gain=None,
            detector_temp_c=-47.0,
            slit_width_um=None,
        )
        self.assertIsNone(params.grating_l_mm)
        self.assertEqual(params.detector_temp_c, -47.0)

        with self.assertRaises(ValidationError):
            params.integration_time_s = 1.0  # type: ignore[misc]

    def test_real_spe_files_validation(self) -> None:
        spe_parser = SpeParser()

        # 1. Gain5.SPE (SPE v2.2, 1D simple)
        fp_gain5 = DATA_DIR / "Gain5.SPE"
        parsed_gain5 = spe_parser.parse_single(str(fp_gain5))
        meta_gain5 = build_canonical_from_spe(
            fp_gain5, parsed_gain5["wl"], parsed_gain5["metadata"]
        )

        self.assertEqual(meta_gain5.instrument_type, "spe_princeton")
        self.assertAlmostEqual(meta_gain5.instrument_params.integration_time_s or 0.0, 1.0)
        self.assertAlmostEqual(meta_gain5.instrument_params.grating_l_mm or 0.0, 3600.0)
        self.assertAlmostEqual(meta_gain5.instrument_params.central_wavelength_nm or 0.0, 500.0)
        self.assertEqual(meta_gain5.instrument_params.analog_gain, "5")
        self.assertIsNone(meta_gain5.instrument_params.em_gain)
        self.assertEqual(meta_gain5.instrument_params.accumulations, 2)
        self.assertEqual(meta_gain5.frame_width, 1024)
        self.assertEqual(meta_gain5.frame_height, 1)
        self.assertEqual(meta_gain5.num_frames, 1)
        self.assertEqual(meta_gain5.storage_target, "parquet")

        # 2. Testfile_Single_SPE3.spe (SPE v3.0, 1D simple con XML LightField)
        fp_spe3 = DATA_DIR / "Testfile_Single_SPE3.spe"
        parsed_spe3 = spe_parser.parse_single(str(fp_spe3))
        meta_spe3 = build_canonical_from_spe(fp_spe3, parsed_spe3["wl"], parsed_spe3["metadata"])

        self.assertEqual(meta_spe3.instrument_type, "spe_princeton")
        self.assertAlmostEqual(
            meta_spe3.instrument_params.integration_time_s or 0.0, 3.0, places=6
        )
        self.assertAlmostEqual(meta_spe3.instrument_params.grating_l_mm or 0.0, 150.0)
        self.assertAlmostEqual(meta_spe3.instrument_params.central_wavelength_nm or 0.0, 600.0)
        self.assertEqual(meta_spe3.instrument_params.analog_gain, "High")
        self.assertEqual(meta_spe3.instrument_params.em_gain, 1)
        self.assertAlmostEqual(meta_spe3.instrument_params.laser_wavelength_nm or 0.0, 532.0)
        self.assertEqual(meta_spe3.axis_points, 512)
        self.assertEqual(meta_spe3.storage_target, "parquet")

        # 3. W_lamp_0..7.SPE (Serie SPE v2.2 con barrido de longitud de onda central)
        w_lamp_metas: list[CanonicalMetadata] = []
        for idx in range(8):
            fp_w = DATA_DIR / f"W_lamp_{idx}.SPE"
            parsed_w = spe_parser.parse_single(str(fp_w))
            m_w = build_canonical_from_spe(
                fp_w,
                parsed_w["wl"],
                parsed_w["metadata"],
                data_classification="overlay",
            )
            w_lamp_metas.append(m_w)

        self.assertEqual(len({m.spectrum_id for m in w_lamp_metas}), 8)
        self.assertEqual({m.group_id for m in w_lamp_metas}, {"W_lamp"})
        self.assertEqual([m.replicate_index for m in w_lamp_metas], list(range(8)))
        self.assertEqual({m.sample_type for m in w_lamp_metas}, {"calibration_lamp"})
        self.assertEqual(
            [m.instrument_params.central_wavelength_nm for m in w_lamp_metas],
            [380.0, 384.0, 388.0, 392.0, 396.0, 400.0, 404.0, 408.0],
        )
        self.assertEqual(len({m.axis_id for m in w_lamp_metas}), 8)

        # 4. imagen_espectral_310.SPE (SPE v2.2, Hipercubo 3D -> Zarr)
        fp_img = DATA_DIR / "imagen_espectral_310.SPE"
        parsed_img = spe_parser.parse_single(str(fp_img))
        meta_img = build_canonical_from_spe(fp_img, parsed_img["wl"], parsed_img["metadata"])

        self.assertEqual(meta_img.frame_width, 1024)
        self.assertEqual(meta_img.frame_height, 256)
        self.assertEqual(meta_img.num_frames, 5)
        self.assertEqual(meta_img.data_classification, "spectral_image_repetitions")
        self.assertEqual(meta_img.storage_target, "zarr")
        # Verifica que el valor centinela Laser Wavelength = 0.0 se convierte en None
        self.assertIsNone(meta_img.instrument_params.laser_wavelength_nm)

    def test_real_xlsx_avaspec_validation(self) -> None:
        xlsx_parser = XLSXParser()
        fp_xlsx = DATA_DIR / "blanco.xlsx"
        parsed_xlsx = xlsx_parser.parse_single(str(fp_xlsx))

        records = build_canonical_list_from_xlsx(
            fp_xlsx,
            parsed_xlsx["wl"],
            parsed_xlsx["I"],
            parsed_xlsx["metadata"],
        )

        self.assertEqual(len(records), 30)
        self.assertEqual(len({r.spectrum_id for r in records}), 30)
        # Las 30 réplicas comparten el mismo eje no uniforme -> mismo axis_id
        self.assertEqual(len({r.axis_id for r in records}), 1)
        self.assertEqual({r.group_id for r in records}, {"blanco"})
        self.assertEqual({r.sample_type for r in records}, {"blank"})
        self.assertEqual([r.replicate_index for r in records], list(range(30)))

        first = records[0]
        self.assertEqual(first.instrument_type, "avaspec_xlsx")
        self.assertAlmostEqual(first.instrument_params.integration_time_s or 0.0, 0.25)
        self.assertEqual(first.instrument_params.accumulations, 50)
        self.assertEqual(first.instrument_params.detector_name, "7413488SP")
        self.assertIsNone(first.instrument_params.grating_l_mm)
        self.assertIsNone(first.instrument_params.analog_gain)
        self.assertIsNone(first.instrument_params.em_gain)
        self.assertIsNone(first.instrument_params.detector_temp_c)
        self.assertIsNone(first.instrument_params.slit_width_um)
        self.assertEqual(first.axis_points, 1629)
        self.assertEqual(first.storage_target, "parquet")
        self.assertIsNotNone(first.acquisition_time)


if __name__ == "__main__":
    unittest.main(verbosity=2)

