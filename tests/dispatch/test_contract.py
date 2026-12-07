"""Exercise dispatch with stand-in methods and device availability."""

import sys

import pytest

from ao_core.models import _dispatch


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cpu_uses_the_method_for_the_selected_precision(precision):
    methods = {
        ("cpu", "float32"): lambda: "float32",
        ("cpu", "float64"): lambda: "float64",
    }

    assert _dispatch.dispatch("cpu", precision, methods) == precision


def test_available_backend_receives_arguments_and_returns_its_result(monkeypatch):
    value, expected_state, result = object(), object(), object()

    def run_mps(argument, *, state, precision):
        assert argument is value
        assert state is expected_state
        assert precision == "float32"
        return result

    methods = {("cpu", "float32"): lambda: None, ("mps", "float32"): run_mps}
    monkeypatch.setattr(
        _dispatch, "_backend_available", lambda backend: backend == "mps"
    )

    actual = _dispatch.dispatch(
        "mps", "float32", methods, value, state=expected_state, precision="float64"
    )

    assert actual is result


@pytest.mark.parametrize(
    ("register_method", "available"), [(False, True), (True, False)]
)
def test_mps_falls_back_to_cpu_at_the_same_precision(
    monkeypatch, register_method, available
):
    def run_cpu(precision):
        return ("cpu", precision)

    methods = {("cpu", "float32"): run_cpu, ("cpu", "float64"): run_cpu}
    if register_method:
        methods["mps", "float32"] = lambda: ("mps", "float32")
    monkeypatch.setattr(_dispatch, "_backend_available", lambda backend: available)

    assert _dispatch.dispatch("mps", "float32", methods) == ("cpu", "float32")


def test_missing_optional_metal_dependency_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    methods = {
        ("cpu", "float32"): lambda: "cpu",
        ("mps", "float32"): lambda: "mps",
    }

    assert _dispatch.dispatch("mps", "float32", methods) == "cpu"


def test_cpu_method_is_required_at_the_requested_precision():
    methods = {("cpu", "float64"): lambda: None, ("mps", "float32"): lambda: None}

    with pytest.raises(ValueError, match="CPU method for precision='float32'"):
        _dispatch.dispatch("mps", "float32", methods)


def test_arbitrary_keywords_do_not_opt_in_to_precision():
    def run_cpu(**kwargs):
        return kwargs

    methods = {("cpu", "float32"): run_cpu}

    assert _dispatch.dispatch(
        "cpu", "float32", methods, precision="float64", value=3
    ) == {
        "value": 3,
    }


def test_positional_only_method_parameter_is_forwarded_as_an_ordinary_argument():
    def run_cpu(precision, /, **kwargs):
        return precision, kwargs

    methods = {("cpu", "float32"): run_cpu}

    assert _dispatch.dispatch("cpu", "float32", methods, "argument") == ("argument", {})


def test_callable_without_signature_metadata_receives_ordinary_arguments():
    methods = {("cpu", "float32"): dict}

    assert _dispatch.dispatch("cpu", "float32", methods, value=3) == {"value": 3}
