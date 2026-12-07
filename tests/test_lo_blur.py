"""Protect the public blur calculations from silently misaligned input axes."""

from dataclasses import replace

import numpy as np
import pytest
from astropy import units as u
from scipy.ndimage import map_coordinates, spline_filter

from ao_core.models import FullPsfModel
from ao_core.models.control import FixedGainIntegrator, TipTiltControl
from ao_core.models.lo import (
    CentroidErrorFourierTable,
    FourierCentroidErrorBlurModel,
    GaussianBlurModel,
    LoBlurModel,
    SampledCentroidErrorBlurModel,
)
from ao_core.models.optics import apply_finite_fov_otfs


def test_rectangular_covariance_blocks_require_the_documented_axis_order():
    model = GaussianBlurModel()
    controller = FixedGainIntegrator(gain=0.5, delay=1, frame_rate=500 * u.Hz)
    control = model.solve_control(
        reconstructor_covariances=None, sensing_gains=[0.5] * u.one, controller=controller,
    )
    axes = 2 * len(control.scalar_feedback.strengths)
    blocks = LoBlurModel.CovarianceBlocks(
        science_tilt=np.repeat(np.eye(2)[None], 3, axis=0),
        filtered_tilt=np.zeros((axes, axes)),
        science_filtered_tilt=np.zeros((6, axes)),
        filtered_coma=np.zeros((axes, axes)),
        filtered_tilt_coma=np.zeros((axes, axes)),
        science_filtered_coma=np.zeros((6, axes)),
    )
    inputs = {
        "control": control,
        "sensing_variances": [0.5] * u.mas**2,
        "coma_responses": np.zeros((1, 1)),
    }
    baseline = model.compute_blur(covariance_blocks=blocks, **inputs)
    assert baseline.residual_covariance.total.shape == (3, 2, 2)
    assert baseline.error_breakdown is None
    science_ngs = np.zeros((3, 2, 2))
    science_ngs[0] = np.eye(2)
    result = model.compute_blur(
        covariance_blocks=replace(blocks, unfiltered_tilt=(np.eye(2), science_ngs)),
        **inputs,
    )
    breakdown = result.error_breakdown
    np.testing.assert_array_equal(breakdown.tilt_anisoplanatism.to_value(u.mas**2), [0, 4, 4])
    np.testing.assert_array_equal(breakdown.temporal_tilt.to_value(u.mas**2), [2, -2, -2])
    np.testing.assert_array_equal(breakdown.ho_tilt.to_value(u.mas**2), [0, 0, 0])
    np.testing.assert_allclose(
        breakdown.tilt_anisoplanatism + breakdown.temporal_tilt + breakdown.ho_tilt + breakdown.wfs_noise,
        baseline.displacement_distribution.covariance.trace(axis1=-2, axis2=-1),
    )
    with pytest.raises(ValueError, match="science_filtered_tilt must have shape"):
        model.compute_blur(
            covariance_blocks=replace(blocks, science_filtered_tilt=blocks.science_filtered_tilt.T),
            **inputs,
        )


def test_numerical_blur_rejects_broadcasting_one_history_across_frames():
    control = TipTiltControl(
        reconstructor=np.tile(np.eye(2) * 0.5, (1, 2)) * u.one,
        sensing_gains=[0.5, 0.6] * u.one,
        controller=FixedGainIntegrator(gain=0.5, delay=1, frame_rate=500 * u.Hz),
    )

    def sample_noise(frames):
        yield np.random.default_rng(7).normal(size=(frames, 2))
        yield np.ones(2)

    model = SampledCentroidErrorBlurModel(sample_noise=sample_noise, frames=32)
    with pytest.raises(ValueError, match="one finite real array"):
        model.displacement_distribution(
            control, np.eye(2)[None] * u.mas**2, np.eye(2) * u.mas**2,
        )


def test_fourier_centroid_error_blur_preserves_joint_shift_and_sign():
    errors = np.array([[1.5, 0.5], [-0.5, 1.5], [-1.0, -2.0]])
    errors -= errors.mean(axis=0)
    covariance = errors.T @ errors / len(errors)

    def characteristic(frequency, displacements):
        fx, fy = np.meshgrid(frequency, frequency)
        phase = fx[..., None] * displacements[:, 0] + fy[..., None] * displacements[:, 1]
        return np.exp(-2j * np.pi * phase).mean(axis=-1)

    spacing = 0.001
    samples = characteristic(np.arange(-120, 121) * spacing, errors)
    table = CentroidErrorFourierTable(
        coefficients=spline_filter(samples, output=np.complex128),
        covariance=covariance * u.mas**2,
        frequency_spacing=spacing / u.mas,
        frequency_band=0.11 / u.mas,
    )
    model = FourierCentroidErrorBlurModel(tables=(table,), dtype=np.float64)
    control = model.solve_control(
        controller=FixedGainIntegrator(gain=1, delay=1, frame_rate=500 * u.Hz),
        sensing_gains=[1] * u.one,
        reconstructor_covariances=None,
    )
    scale = 1.2
    target = covariance * scale**2 * u.mas**2
    distribution = model.displacement_distribution(
        control, np.zeros((1, 2, 2)) * u.mas**2, target,
    )
    np.testing.assert_array_equal(distribution.covariance[0].value, target.value)
    pixel_scale = 6 * u.mas
    fft_side = 32
    expected_otf = characteristic(np.fft.fftfreq(fft_side, d=6), -scale * errors)
    np.testing.assert_allclose(
        distribution.noise_otf(side=fft_side, pixel_scale=pixel_scale),
        expected_otf, atol=1e-8, rtol=0,
    )
    odd_frequency = np.fft.fftfreq(fft_side - 1, d=6)
    np.testing.assert_allclose(
        distribution.noise_otf(side=fft_side - 1, pixel_scale=pixel_scale),
        characteristic(odd_frequency, -scale * errors), atol=1e-8, rtol=0,
    )
    ho_psfs = np.zeros((1, 16, 16))
    ho_psfs[0, 8, 8] = 1
    expected_psfs = ho_psfs.copy()
    apply_finite_fov_otfs(expected_psfs, expected_otf[None])
    np.testing.assert_allclose(
        FullPsfModel.apply_blur(
            ho_psfs=ho_psfs,
            pixel_scale=pixel_scale,
            displacement_distribution=distribution,
        ),
        expected_psfs, atol=1e-8, rtol=0,
    )
    with pytest.raises(ValueError, match="frequency query exceeds the table band"):
        distribution.noise_otf(side=fft_side, pixel_scale=2 * u.mas)

    asymmetric = table.coefficients.copy()
    asymmetric[:100] += 0.05j
    supplied = replace(distribution, tables=(replace(table, coefficients=asymmetric),))
    frequency = np.fft.fftfreq(fft_side, d=6)
    fx, fy = np.meshgrid(frequency, frequency)
    frequencies = np.column_stack((fx.ravel(), fy.ravel()))
    expected = np.ones(len(frequencies), dtype=complex)
    for response in supplied.responses[0]:
        coordinates = (frequencies @ response).T[::-1] / spacing + len(asymmetric) // 2
        expected *= map_coordinates(asymmetric, coordinates, order=3, prefilter=False)
    np.testing.assert_allclose(
        supplied.noise_otf(side=fft_side, pixel_scale=pixel_scale),
        expected.reshape(fft_side, fft_side), atol=1e-13, rtol=0,
    )


def test_centroid_fourier_table_from_samples_centres_paired_errors():
    errors = np.array([[1.25, 0.5], [0.5, 1.25], [-1.75, -1.75]])
    options = {"fft_side": 128, "frequency_band": 0.025 / u.mas}
    table = CentroidErrorFourierTable.from_samples(errors * u.mas, **options)
    shifted = CentroidErrorFourierTable.from_samples((errors + (2, 10)) * u.mas, **options)
    np.testing.assert_array_equal(table.coefficients, shifted.coefficients)
    np.testing.assert_allclose(table.covariance.value, np.cov(errors.T, bias=True))
    assert table.frequency_spacing == (1 / 160) / u.mas
