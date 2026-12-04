"""
Suite de Pruebas Numéricas y de Seguridad — Fase 3:
Cálculo Analítico Óptico (`spectral.analysis`) y Remuestreo Seguro (`spectral.resample`).

Verifica:
1. Exactitud analítica de interpolación lineal, spline cúbico y PCHIP sobre funciones conocidas,
   incluyendo supresión de oscilaciones de Runge en picos estrechos con PCHIP.
2. Prohibición de extrapolación silenciosa (`out_of_bounds_policy`: `"nan_mask"`, `"clip_overlap"`,
   `"raise"`) y bloqueo de seguridad en `axis_type == "mass_charge"`.
3. Inmutabilidad estricta de todos los arrays de entrada (`wl`, `I`, `target_wl`, `sample_I`, `blank_I`)
   e inmutabilidad de los archivos en `PRINCETON/`.
4. Cero acoplamiento con librerías de UI/visualización (`matplotlib`, `streamlit`).
5. Exactitud numérica de `subtract_blank`, `correct_baseline`, `compute_optical_snr`,
   `compute_replicate_rsd`, `load_grating_efficiency` y `apply_grating_efficiency_correction`
   con las curvas reales `2400l_mm.txt` y `3600l_mm.txt` de `PRINCETON/`.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from spectral.analysis import (
    BaselineCorrectionResult,
    BlankSubtractionResult,
    GratingCorrectionResult,
    GratingEfficiencyCurve,
    OpticalSNRResult,
    ReplicateRSDResult,
    apply_grating_efficiency_correction,
    compute_optical_snr,
    compute_replicate_rsd,
    correct_baseline,
    load_grating_efficiency,
    subtract_blank,
)
from spectral.models.canonical_metadata import compute_checksum
from spectral.resample import (
    CubicSplineStrategy,
    LinearInterpolateStrategy,
    MassBinningStrategy,
    PchipStrategy,
    ResampledSpectrum,
    SpectralGridResampler,
    resample_spectrum,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PRINCETON_DIR = ROOT_DIR / "PRINCETON"


# ──────────────────────────────────────────────────────────────────────────────
# 1. Pruebas de Remuestreo Seguro (`SpectralGridResampler` y `ResampleStrategy`)
# ──────────────────────────────────────────────────────────────────────────────


class TestSpectralGridResampler:
    """Validación analítica, de bordes y de seguridad de `SpectralGridResampler`."""

    def test_linear_interpolation_exact_on_affine_function(self) -> None:
        wl = np.linspace(300.0, 700.0, 41, dtype=np.float64)
        # Función afín exacta: I(wl) = 2.5 * wl - 120.0
        I = 2.5 * wl - 120.0
        target_wl = np.linspace(305.3, 694.7, 137, dtype=np.float64)

        wl_orig = wl.copy()
        I_orig = I.copy()
        target_orig = target_wl.copy()

        resampler = SpectralGridResampler(
            target_wl=target_wl,
            method="linear",
            axis_type="wavelength",
            out_of_bounds_policy="nan_mask",
        )
        res = resampler.resample(wl, I)

        assert isinstance(res, ResampledSpectrum)
        expected = 2.5 * target_wl - 120.0
        np.testing.assert_allclose(res.intensities, expected, rtol=1e-13, atol=1e-12)
        assert np.all(res.valid_mask)
        assert res.config["method"] == "linear"
        assert res.config["valid_fraction"] == 1.0

        # Inmutabilidad de entradas
        np.testing.assert_array_equal(wl, wl_orig)
        np.testing.assert_array_equal(I, I_orig)
        np.testing.assert_array_equal(target_wl, target_orig)

    def test_cubic_spline_exact_on_cubic_polynomial(self) -> None:
        wl = np.linspace(200.0, 600.0, 25, dtype=np.float64)
        x = (wl - 400.0) / 100.0
        # Polinomio cúbico exacto para CubicSpline not-a-knot
        I = 1.5 * x**3 - 2.0 * x**2 + 0.75 * x + 10.0

        target_wl = np.linspace(210.0, 590.0, 80, dtype=np.float64)
        tx = (target_wl - 400.0) / 100.0
        expected = 1.5 * tx**3 - 2.0 * tx**2 + 0.75 * tx + 10.0

        res = resample_spectrum(wl, I, target_wl, method="cubic_spline")
        np.testing.assert_allclose(res.intensities, expected, rtol=1e-12, atol=1e-11)
        assert np.all(res.valid_mask)
        assert res.config["method"] == "cubic_spline"

    def test_pchip_preserves_monotonicity_and_avoids_runge_overshoot(self) -> None:
        # Escalón y pico estrecho libre de valores negativos; CubicSpline oscila bajo 0, PCHIP no
        wl = np.array([300.0, 310.0, 320.0, 330.0, 335.0, 340.0, 350.0, 360.0, 370.0], dtype=np.float64)
        I = np.array([0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        target_wl = np.linspace(300.0, 370.0, 701, dtype=np.float64)

        res_pchip = resample_spectrum(wl, I, target_wl, method="pchip")
        res_spline = resample_spectrum(wl, I, target_wl, method="cubic_spline")

        # PCHIP preserva cotas locales [0.0, 1000.0] sin producir valles negativos espurios
        assert float(np.min(res_pchip.intensities)) >= -1e-12
        assert float(np.max(res_pchip.intensities)) <= 1000.0 + 1e-12
        # CubicSpline presenta subimpulso negativo por fenómeno de Runge
        assert float(np.min(res_spline.intensities)) < -10.0

    def test_out_of_bounds_policies_forbid_silent_extrapolation(self) -> None:
        wl = np.linspace(400.0, 500.0, 51, dtype=np.float64)
        I = 3.0 * wl + 5.0
        # Grid destino excede por ambos extremos: [380, 520] nm
        target_wl = np.array([380.0, 390.0, 400.0, 450.0, 500.0, 510.0], dtype=np.float64)

        # 1. Política "nan_mask": NaN fuera de [400, 500] y valid_mask exacta
        res_nan = resample_spectrum(wl, I, target_wl, method="linear", out_of_bounds_policy="nan_mask")
        expected_mask = np.array([False, False, True, True, True, False], dtype=bool)
        np.testing.assert_array_equal(res_nan.valid_mask, expected_mask)
        assert np.all(np.isnan(res_nan.intensities[~expected_mask]))
        np.testing.assert_allclose(
            res_nan.intensities[expected_mask],
            3.0 * target_wl[expected_mask] + 5.0,
            rtol=1e-12,
        )

        # 2. Política "clip_overlap": recorta al solapamiento [400, 500]
        res_clip = resample_spectrum(
            wl, I, target_wl, method="linear", out_of_bounds_policy="clip_overlap"
        )
        np.testing.assert_allclose(res_clip.target_wl, np.array([400.0, 450.0, 500.0]))
        np.testing.assert_allclose(res_clip.intensities, 3.0 * res_clip.target_wl + 5.0)
        assert np.all(res_clip.valid_mask)

        # 3. Política "raise": lanza ValueError explícito
        with pytest.raises(ValueError, match="Extrapolación prohibida"):
            resample_spectrum(wl, I, target_wl, method="linear", out_of_bounds_policy="raise")

    def test_mass_charge_axis_type_blocked_for_continuous_interpolation(self) -> None:
        wl = np.linspace(50.0, 250.0, 100)
        I = np.ones_like(wl)
        target_wl = np.linspace(60.0, 240.0, 50)

        for method in ("linear", "cubic_spline", "pchip"):
            with pytest.raises(ValueError, match="mass_charge"):
                SpectralGridResampler(target_wl=target_wl, method=method, axis_type="mass_charge")

            resampler = SpectralGridResampler(target_wl=target_wl, method=method, axis_type="wavelength")
            with pytest.raises(ValueError, match="mass_charge"):
                resampler.resample(wl, I, axis_type="mass_charge")

        # MassBinningStrategy rechaza ejes ópticos y reserva implementación para v2
        bin_strategy = MassBinningStrategy()
        with pytest.raises(ValueError, match="mass_charge"):
            bin_strategy.validate_axis_type("wavelength")
        with pytest.raises(NotImplementedError, match="v2"):
            bin_strategy.interpolate_1d(wl, I, target_wl)

    def test_resampler_2d_and_cache_immutability(self) -> None:
        wl = np.linspace(300.0, 500.0, 21, dtype=np.float64)
        # 3 réplicas en filas (3, 21)
        I_2d = np.vstack([wl * 1.0, wl * 2.0, wl * 3.0])
        resampler = SpectralGridResampler(
            wl_min=320.0,
            wl_max=480.0,
            num_points=17,
            method="pchip",
            enable_cache=True,
        )

        r1 = resampler.resample(wl, I_2d)
        assert r1.intensities.shape == (3, 17)
        assert resampler.cache_misses == 1
        assert resampler.cache_hits == 0

        # Mutar el array devuelto en r1 NO debe corromper la caché para r2
        r1.intensities[0, 0] = -999999.0
        r2 = resampler.resample(wl, I_2d)
        assert resampler.cache_hits == 1
        np.testing.assert_allclose(r2.intensities[0], r2.target_wl * 1.0)
        np.testing.assert_allclose(r2.intensities[2], r2.target_wl * 3.0)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Pruebas de Cálculo Analítico Óptico (`spectral.analysis`)
# ──────────────────────────────────────────────────────────────────────────────


class TestOpticalAnalysis:
    """Validación numérica y de inmutabilidad de las operaciones en `spectral.analysis`."""

    def test_subtract_blank_1d_and_2d_replicates_and_immutability(self) -> None:
        # 1D
        sample_1d = np.array([120.0, 250.0, 510.0, 140.0], dtype=np.float64)
        blank_1d = np.array([20.0, 50.0, 10.0, 40.0], dtype=np.float64)
        s_copy, b_copy = sample_1d.copy(), blank_1d.copy()

        net_1d = subtract_blank(sample_1d, blank_1d)
        np.testing.assert_allclose(net_1d, np.array([100.0, 200.0, 500.0, 100.0]))
        np.testing.assert_array_equal(sample_1d, s_copy)
        np.testing.assert_array_equal(blank_1d, b_copy)

        # 2D: muestra (2 réplicas, 4 wl) y blanco con 3 réplicas (3, 4) -> promedia el blanco
        sample_2d = np.array(
            [
                [120.0, 250.0, 510.0, 140.0],
                [130.0, 260.0, 520.0, 150.0],
            ],
            dtype=np.float64,
        )
        blank_2d = np.array(
            [
                [18.0, 48.0, 8.0, 38.0],
                [20.0, 50.0, 10.0, 40.0],
                [22.0, 52.0, 12.0, 42.0],
            ],
            dtype=np.float64,
        )
        s2_copy, b2_copy = sample_2d.copy(), blank_2d.copy()

        net_2d = subtract_blank(sample_2d, blank_2d)
        expected_2d = np.array(
            [
                [100.0, 200.0, 500.0, 100.0],
                [110.0, 210.0, 510.0, 110.0],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(net_2d, expected_2d)
        np.testing.assert_array_equal(sample_2d, s2_copy)
        np.testing.assert_array_equal(blank_2d, b2_copy)

        # Convención SpectralData (N_wl, N_replicas): (4, 2) y (4, 3)
        net_col = subtract_blank(sample_2d.T, blank_2d.T)
        np.testing.assert_allclose(net_col, expected_2d.T)

        # Escalado por tiempo de integración y return_details=True
        det = subtract_blank(
            sample_1d,
            blank_1d,
            sample_exposure_s=2.0,
            blank_exposure_s=1.0,
            clip_negative=True,
            return_details=True,
        )
        assert isinstance(det, BlankSubtractionResult)
        np.testing.assert_allclose(det.net_intensities, np.array([80.0, 150.0, 490.0, 60.0]))

    def test_correct_baseline_polynomial_and_window_modes(self) -> None:
        wl = np.linspace(300.0, 500.0, 201, dtype=np.float64)
        # Línea de base lineal exacta + pico gaussiano intenso en 400 nm
        true_baseline = 0.45 * wl + 25.0
        gaussian_peak = 800.0 * np.exp(-0.5 * ((wl - 400.0) / 3.0) ** 2)
        I = true_baseline + gaussian_peak

        wl_orig, I_orig = wl.copy(), I.copy()

        # Modo "window": ajusta sobre las regiones libres de pico [300, 360] y [440, 500]
        res_win = correct_baseline(
            wl,
            I,
            method="window",
            degree=1,
            windows=[(300.0, 360.0), (440.0, 500.0)],
            return_baseline=True,
        )
        assert isinstance(res_win, BaselineCorrectionResult)
        np.testing.assert_allclose(res_win.baseline, true_baseline, rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(res_win.corrected_intensities, gaussian_peak, rtol=1e-5, atol=1e-3)

        # Modo "polynomial" de grado 2 sobre continuo cuadrático puro
        quad_base = 0.002 * (wl - 350.0) ** 2 - 0.3 * wl + 100.0
        corr_quad = correct_baseline(wl, quad_base, method="polynomial", degree=2)
        np.testing.assert_allclose(corr_quad, np.zeros_like(wl), atol=1e-9)

        # Verificar inmutabilidad
        np.testing.assert_array_equal(wl, wl_orig)
        np.testing.assert_array_equal(I, I_orig)

    def test_compute_optical_snr_conventions_and_shot_noise(self) -> None:
        wl = np.linspace(400.0, 500.0, 101, dtype=np.float64)
        # Región de fondo [400, 420] (21 puntos) con valores alternantes alrededor de 100.0
        I = np.full_like(wl, 100.0)
        bkg_indices = np.where((wl >= 400.0) & (wl <= 420.0))[0]
        # Ruido determinista de media 0 en el fondo
        noise_pattern = np.linspace(-2.0, 2.0, bkg_indices.size, dtype=np.float64)
        I[bkg_indices] += noise_pattern

        # Región de señal [448, 452] (5 puntos): [150, 200, 300, 200, 150] -> neto [50, 100, 200, 100, 50]
        # Media neta = 100.0, Pico neto = 200.0
        sig_indices = np.where((wl >= 448.0) & (wl <= 452.0))[0]
        I[sig_indices] = np.array([150.0, 200.0, 300.0, 200.0, 150.0], dtype=np.float64)

        wl_orig, I_orig = wl.copy(), I.copy()

        expected_bkg_mean = 100.0
        expected_sigma_bkg = float(np.std(noise_pattern, ddof=1))
        expected_shot_noise = math.sqrt(expected_sigma_bkg)
        expected_snr_mean = 100.0 / expected_sigma_bkg
        expected_snr_peak = 200.0 / expected_sigma_bkg

        res_mean = compute_optical_snr(
            wl,
            I,
            signal_window=(448.0, 452.0),
            background_window=(400.0, 420.0),
            convention="mean",
        )
        assert isinstance(res_mean, OpticalSNRResult)
        assert math.isclose(res_mean.background_mean, expected_bkg_mean, rel_tol=1e-12)
        assert math.isclose(res_mean.background_std, expected_sigma_bkg, rel_tol=1e-12)
        assert math.isclose(res_mean.shot_noise, expected_shot_noise, rel_tol=1e-12)
        assert math.isclose(res_mean.snr, expected_snr_mean, rel_tol=1e-12)
        assert math.isclose(res_mean.snr_peak, expected_snr_peak, rel_tol=1e-12)

        # Desempaquetado de 4-tupla y acceso por clave
        snr_val, bkg_m, sigma_b, shot_n = res_mean
        assert math.isclose(snr_val, expected_snr_mean, rel_tol=1e-12)
        assert math.isclose(res_mean["sigma_bkg"], sigma_b, rel_tol=1e-12)
        assert math.isclose(res_mean["shot_noise"], shot_n, rel_tol=1e-12)

        # Convención "peak"
        res_peak = compute_optical_snr(
            wl,
            I,
            signal_window=(448.0, 452.0),
            background_window=(400.0, 420.0),
            convention="peak",
        )
        assert math.isclose(res_peak.snr, expected_snr_peak, rel_tol=1e-12)

        # Inmutabilidad
        np.testing.assert_array_equal(wl, wl_orig)
        np.testing.assert_array_equal(I, I_orig)

    def test_compute_replicate_rsd_and_zero_division_handling(self) -> None:
        # 4 longitudes de onda x 3 réplicas (axis=-1)
        # Canal 0: [100, 100, 100] -> std=0, mean=100 -> RSD = 0.0
        # Canal 1: [90, 100, 110] -> std=10, mean=100 -> RSD = 0.1
        # Canal 2: [0, 0, 0] -> mean=0 -> RSD = np.nan
        # Canal 3: [-5, 0, 5] -> mean=0 -> RSD = np.nan
        I = np.array(
            [
                [100.0, 100.0, 100.0],
                [90.0, 100.0, 110.0],
                [0.0, 0.0, 0.0],
                [-5.0, 0.0, 5.0],
            ],
            dtype=np.float64,
        )
        I_orig = I.copy()

        res = compute_replicate_rsd(I, axis=-1)
        assert isinstance(res, ReplicateRSDResult)
        assert math.isclose(float(res.pointwise_rsd[0]), 0.0, abs_tol=1e-14)
        assert math.isclose(float(res.pointwise_rsd[1]), 0.1, rel_tol=1e-12)
        assert np.isnan(res.pointwise_rsd[2])
        assert np.isnan(res.pointwise_rsd[3])

        # Mediana y media global sobre los canales finitos [0.0, 0.1] -> 0.05
        assert math.isclose(res.median_rsd, 0.05, rel_tol=1e-12)
        assert math.isclose(res.mean_rsd, 0.05, rel_tol=1e-12)

        # Inmutabilidad
        np.testing.assert_array_equal(I, I_orig)

    def test_grating_efficiency_loading_and_correction_from_princeton_files(self) -> None:
        f2400 = PRINCETON_DIR / "2400l_mm.txt"
        f3600 = PRINCETON_DIR / "3600l_mm.txt"
        sha_2400_before = compute_checksum(f2400)
        sha_3600_before = compute_checksum(f3600)

        curve_2400 = load_grating_efficiency(2400, princeton_dir=PRINCETON_DIR)
        curve_3600 = load_grating_efficiency("3600l_mm", princeton_dir=PRINCETON_DIR)

        assert isinstance(curve_2400, GratingEfficiencyCurve)
        assert curve_2400.grating_l_mm == 2400
        assert curve_2400.wl.shape == (33861,)
        assert float(curve_2400.wl[0]) == pytest.approx(200.003, abs=1e-3)
        assert float(curve_2400.wl[-1]) == pytest.approx(699.999, abs=1e-3)

        assert curve_3600.grating_l_mm == 3600
        assert curve_3600.wl.shape == (35728,)
        assert float(curve_3600.wl[0]) == pytest.approx(200.007, abs=1e-3)
        assert float(curve_3600.wl[-1]) == pytest.approx(499.998, abs=1e-3)

        # Si el espectro medido es exactamente proporcional a la eficiencia, el espectro corregido es plano
        wl_sample = np.linspace(250.0, 450.0, 50, dtype=np.float64)
        res_eff = resample_spectrum(curve_2400.wl, curve_2400.efficiency, wl_sample, method="pchip")
        true_source_intensity = 500.0
        measured_I = true_source_intensity * res_eff.intensities

        wl_orig = wl_sample.copy()
        I_orig = measured_I.copy()

        corrected = apply_grating_efficiency_correction(
            wl_sample,
            measured_I,
            grating_l_mm=2400,
            princeton_dir=PRINCETON_DIR,
            method="pchip",
        )
        np.testing.assert_allclose(
            corrected,
            np.full_like(wl_sample, true_source_intensity),
            rtol=1e-12,
        )

        # Puntos fuera del soporte de 3600 l/mm (> 500 nm) se enmascaran con NaN sin extrapolar
        wl_oob = np.array([300.0, 400.0, 550.0], dtype=np.float64)
        I_oob = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        det_oob = apply_grating_efficiency_correction(
            wl_oob,
            I_oob,
            grating_l_mm=3600,
            princeton_dir=PRINCETON_DIR,
            out_of_bounds_policy="nan_mask",
            return_details=True,
        )
        assert isinstance(det_oob, GratingCorrectionResult)
        assert np.isfinite(det_oob.corrected_intensities[0])
        assert np.isfinite(det_oob.corrected_intensities[1])
        assert np.isnan(det_oob.corrected_intensities[2])
        np.testing.assert_array_equal(det_oob.valid_mask, np.array([True, True, False]))

        # Verificar inmutabilidad de arrays y de archivos crudos en PRINCETON/
        np.testing.assert_array_equal(wl_sample, wl_orig)
        np.testing.assert_array_equal(measured_I, I_orig)
        assert compute_checksum(f2400) == sha_2400_before
        assert compute_checksum(f3600) == sha_3600_before

    def test_zero_ui_and_matplotlib_coupling_in_analysis_and_resample(self) -> None:
        """Audita estáticamente el AST de spectral/analysis y spectral/resample."""
        forbidden_roots = {"matplotlib", "pylab", "streamlit", "tkinter"}
        target_dirs = [ROOT_DIR / "spectral" / "analysis", ROOT_DIR / "spectral" / "resample"]

        for folder in target_dirs:
            for py_file in folder.glob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root_pkg = alias.name.split(".")[0]
                            assert root_pkg not in forbidden_roots, (
                                f"Import prohibido '{alias.name}' en {py_file}"
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        root_pkg = node.module.split(".")[0]
                        assert root_pkg not in forbidden_roots, (
                            f"Import prohibido 'from {node.module}' en {py_file}"
                        )
