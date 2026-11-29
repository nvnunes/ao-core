"""Protect the public blur calculations from silently misaligned input axes."""

from dataclasses import replace

import numpy as np
import pytest
from astropy import units as u

from ao_core.models.control import FixedGainIntegrator, TipTiltControl
from ao_core.models.lo import (
    DualGaussianBlurModel,
    GaussianBlurModel,
    LoBlurModel,
    NumericalBlurModel,
)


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
    assert model.compute_blur(covariance_blocks=blocks, **inputs).residual_covariance.total.shape == (3, 2, 2)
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

    model = NumericalBlurModel(sample_noise=sample_noise, frames=32)
    with pytest.raises(ValueError, match="one finite real array"):
        model.displacement_distribution(
            control, np.eye(2)[None] * u.mas**2, np.eye(2) * u.mas**2,
        )


def test_dual_gaussian_checks_weights_at_construction():
    with pytest.raises(ValueError, match="positive mixture weights must sum to one"):
        DualGaussianBlurModel(weights=(-1, 2), noise_scales=(1, 1))
