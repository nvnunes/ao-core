"""Exercise Full HO field selection through the public prediction call."""

from dataclasses import replace
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
import test_ho_psf as ho_cases
from astropy import units as u

from ao_core.dispatch import (
    Backend,
    EquivalenceContext,
    Precision,
    dispatch,
)
from ao_core.models.ho import HoPsfModel, HoPsfRequest, _model
from ao_core.models.ho._components import _PreparedPhaseFit

config = ho_cases.config
corrected_config = ho_cases.corrected_config


def test_requested_mps_field_falls_back_before_device_allocation(corrected_config, monkeypatch):
    request = HoPsfRequest(config=corrected_config)
    expected = HoPsfModel(precision=Precision.F32).predict(request)
    # Keep constructor validation separate from operation dispatch.
    monkeypatch.setattr(_model, "require_mps", lambda: None)
    model = HoPsfModel(backend=Backend.MPS, precision=Precision.F32)
    monkeypatch.setattr("ao_core.dispatch._backend_available", lambda backend: backend != Backend.MPS)
    with patch.object(model, "_mps_workspace", side_effect=AssertionError("allocated on fallback")):
        actual = model.predict(request)
    np.testing.assert_array_equal(actual.psfs, expected.psfs)
    assert actual.full_flux == expected.full_flux


def test_cpu_field_fits_several_groups_with_one_bound_fitter(corrected_config, monkeypatch):
    directions = [[0, 0], [12, 3], [-24, 8]] * u.arcsec
    sources = replace(corrected_config.science_sources, directions=directions)
    request = HoPsfRequest(config=replace(corrected_config, science_sources=sources))
    model = HoPsfModel(backend=Backend.CPU, precision=Precision.F64)
    bind = _PreparedPhaseFit._bind_directional_fit

    def bind_standard(reconstructor, shape):
        return partial(reconstructor._directional_matrices, shape=shape)

    with patch.object(_PreparedPhaseFit, "_bind_directional_fit", bind_standard):
        expected = model.predict(request)

    bindings = []
    groups = []

    def bind_once(reconstructor, shape):
        bindings.append(shape)
        fit = bind(reconstructor, shape)

        def predict(points):
            groups.append(points.to_value(u.arcsec))
            return fit(points)

        return predict

    monkeypatch.setattr(_model, "_phase_command_batch_size", lambda *_: 1)
    monkeypatch.setattr(_PreparedPhaseFit, "_bind_directional_fit", bind_once)
    actual = model.predict(request)
    assert len(bindings) == 1
    assert [len(group) for group in groups] == [1, 1, 1]
    np.testing.assert_allclose(np.concatenate(groups), directions.value, rtol=1e-14, atol=0)
    np.testing.assert_allclose(actual.psfs, expected.psfs, rtol=1e-11, atol=1e-11)
    assert actual.full_flux == expected.full_flux


def test_equivalence_context_runs_normal_ho_predictions(corrected_config):
    request = HoPsfRequest(config=corrected_config)
    with EquivalenceContext(
        reference=(Backend.CPU, Precision.F64),
        alternates=[(Backend.CPU, Precision.F32)],
    ) as context:
        for backend, precision in context.runs():
            model = HoPsfModel(backend=backend, precision=precision)
            model.predict(request)

        context.check(expected_passes=("field_phase_command_covariance", "pupil_coherence"))

    for alternate in context.alternates:
        covered = {
            result.name
            for result in context.results
            if result.status == "covered"
            and result.alternate == alternate
            and result.reference_backend == context.reference
            and result.alternate_backend == alternate
        }
        assert "ho_field_covariances" in covered
        assert "ho_pupil_coherence_lags" in covered


@pytest.mark.slow_dispatch
@pytest.mark.parametrize("lgs_count", [1, 4, 6])
def test_mps_field_dispatch_runs_queries_contraction_and_coherence(
    corrected_config, monkeypatch, record_property, lgs_count
):
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shaders are unavailable")
    if lgs_count > 1:
        angle = np.arange(lgs_count) * (2 * np.pi / lgs_count)
        ring = 30 * np.column_stack((np.cos(angle), np.sin(angle))) * u.arcsec
        guides = replace(corrected_config.high_order_sources, directions=ring)
        corrected_config = replace(corrected_config, high_order_sources=guides)
    request = HoPsfRequest(config=corrected_config)
    reference = HoPsfModel(precision=Precision.F32).predict(request)
    calls = []
    errors = []
    bind = _PreparedPhaseFit._bind_directional_fit

    def bind_fit(reconstructor, shape):
        cropped = bind(reconstructor, shape)

        def compare(directions):
            actual = cropped(directions)
            expected = reconstructor._directional_matrices(directions, shape)
            for new, old in zip(actual, expected, strict=True):
                errors.append(np.linalg.norm(new - old) / np.linalg.norm(old))
            return actual

        return compare

    monkeypatch.setattr(_PreparedPhaseFit, "_bind_directional_fit", bind_fit)

    def track(name, backend, precision, methods, /, *args, **kwargs):
        method = methods[backend, precision]
        calls.append(getattr(method, "func", method).__name__)
        # Require the Metal implementation in this test of Metal execution.
        kwargs["fallbacks"] = {Backend.MPS: None}
        return dispatch(name, backend, precision, methods, *args, **kwargs)

    monkeypatch.setattr(_model, "dispatch", track)
    prediction = HoPsfModel(backend=Backend.MPS, precision=Precision.F32).predict(request)
    assert calls == ["_mps_field_covariances"] + ["_mps_coherence_lags"] * len(prediction.positions)
    assert prediction.full_flux == reference.full_flux
    error = abs(reference.psfs - prediction.psfs).sum(axis=(1, 2)) / reference.full_flux
    assert len(errors) == len(prediction.positions)
    assert max(errors) < 1e-6
    record_property("relative_command_matrix_error", float(max(errors)))
    record_property("image_error_over_full_flux", float(max(error)))
    assert max(error) < 1e-5
