"""Verify normal backend runs, nested scopes, and equivalence reporting."""

import numpy as np
import pytest

from ao_core.dispatch import (
    Backend,
    Equivalence,
    EquivalenceContext,
    Precision,
    compare_arrays,
    dispatch,
    equivalence_scope,
)

_REFERENCE = (Backend.SIMPLE, Precision.F64)
_ALTERNATE = (Backend.CPU, Precision.F32)


def test_equivalence_context_drives_one_normal_run_per_backend_and_precision():
    calls = []
    comparisons = []

    def compute(backend):
        calls.append(backend)
        return np.array([1.0, 2.0])

    def compare(actual, reference, *, rtol, atol):
        comparisons.append((rtol, atol))
        return compare_arrays(actual, reference, rtol=rtol, atol=atol)

    spec = Equivalence(
        summarize=(np.mean, np.max),
        rtol={_ALTERNATE: (1e-5, 1e-4), (Backend.CPU, Precision.F64): 1e-3},
        compare=compare,
    )
    with EquivalenceContext(
        reference=_REFERENCE, alternates=[_ALTERNATE, (Backend.CPU, Precision.F64)],
    ) as context:
        for backend in context.runs():
            methods = {backend: compute}
            dispatch("slope", *backend, methods, backend, equivalence=spec)

        assert calls == [_REFERENCE, _ALTERNATE, (Backend.CPU, Precision.F64)]
        assert comparisons == []
        context.check(expected_passes=("slope",))
        assert context.report() == "cpu/float32 / slope: 1/1 pass\ncpu/float64 / slope: 1/1 pass"

    assert set(comparisons) == {(1e-5, 0), (1e-4, 0), (1e-3, 0)}


def test_nested_scopes_match_reordered_points_and_report_by_dispatch():
    def compute(point, lag):
        return np.array([point, lag])

    methods = {_REFERENCE: compute, _ALTERNATE: compute}
    spec = Equivalence(summarize=(np.min, np.max))
    with EquivalenceContext(reference=_REFERENCE, alternates=[_ALTERNATE]) as context:
        for backend in context.runs():
            points = range(109) if backend == _REFERENCE else reversed(range(109))
            with equivalence_scope("observation", key="K"):
                for point in points:
                    with equivalence_scope("point", key=point):
                        for lag in range(10):
                            with equivalence_scope("lag", key=lag):
                                dispatch("do_a_thing", *backend, methods, point, lag, equivalence=spec)

        context.check(expected_passes=("do_a_thing",))
        assert context.report() == "do_a_thing: 1090/1090 pass"

    assert context.results[0].scope == (("observation", "K"), ("point", 0), ("lag", 0))


def test_skip_is_covered_only_by_an_enclosing_comparison_that_ran():
    methods = {_REFERENCE: lambda: [1], _ALTERNATE: lambda: (2,)}
    spec = Equivalence(skip="Different coordination data")
    with EquivalenceContext(reference=_REFERENCE, alternates=[_ALTERNATE]) as context:
        for backend in context.runs():
            dispatch("outside", *backend, methods, equivalence=spec)
            dispatch("undeclared", *backend, methods)
            with equivalence_scope("outer") as scope:
                dispatch("inside", *backend, methods, equivalence=spec)
                scope.result(
                    1 if backend == _REFERENCE else 2,
                    equivalence=Equivalence(summarize=int),
                )
            with equivalence_scope("unmatched") as scope:
                dispatch("unpaired_dispatch", *backend, methods, equivalence=spec)
                if backend == _REFERENCE:
                    scope.result(1, equivalence=Equivalence(summarize=int))

        assert {item.name: item.status for item in context.results} == {
            "inside": "covered", "outside": "uncovered", "undeclared": "uncovered",
            "outer": "failed", "unpaired_dispatch": "uncovered", "unmatched": "uncovered",
        }
        assert "inside: 1 covered by outer scope" in context.report()
        assert "outside: 1 uncovered" in context.report()
        with pytest.raises(AssertionError, match="Different coordination data"):
            context.check()


def test_a_fallback_record_preserves_the_key_that_actually_ran():
    spec = Equivalence(summarize=int)
    methods = {_REFERENCE: lambda: 1, (Backend.CPU, Precision.F32): lambda: 1}
    with EquivalenceContext(reference=_REFERENCE, alternates=[(Backend.MPS, Precision.F32)]) as context:
        for backend, precision in context.runs():
            dispatch("method", backend, precision, methods, equivalence=spec)

    outcome, = context.results
    assert outcome.status == "uncovered"
    assert outcome.alternate_backend == (Backend.CPU, Precision.F32)
    assert outcome.detail == "Alternate used cpu/float32"


def test_check_requires_named_passes_and_expected_fallbacks(monkeypatch):
    monkeypatch.setattr("ao_core.dispatch._backend_available", lambda backend: True)
    cpu = (Backend.CPU, Precision.F64)
    mps = (Backend.MPS, Precision.F32)
    spec = Equivalence(summarize=int)
    resample = {_REFERENCE: lambda: 1, cpu: lambda: 1}
    render = {**resample, mps: lambda: 1}
    with EquivalenceContext(reference=_REFERENCE, alternates=[cpu, mps]) as context:
        for pair in context.runs():
            dispatch("resample", *pair, resample, fallbacks={mps: cpu}, equivalence=spec)
            dispatch("render", *pair, render, equivalence=spec)

    context.check(expected_passes=("resample", "render"), expected_fallbacks={("resample", mps): cpu})
    with pytest.raises(AssertionError, match="Alternate used cpu/float64"):
        context.check(expected_passes=("resample", "render"))
    with pytest.raises(AssertionError, match="Expected fallback to cpu/float32"):
        context.check(expected_fallbacks={("resample", mps): _ALTERNATE})
    with pytest.raises(AssertionError, match="Expected fallback for missing"):
        context.check(expected_fallbacks={("resample", mps): cpu, ("missing", mps): cpu})


def test_check_requires_named_pass_in_each_alternate():
    other = (Backend.CPU, Precision.F64)
    spec = Equivalence(summarize=int)
    with EquivalenceContext(reference=_REFERENCE, alternates=[_ALTERNATE, other]) as context:
        for pair in context.runs():
            with equivalence_scope("outer") as outer_scope:
                if pair != other:
                    dispatch("inner", *pair, {pair: lambda: 1}, equivalence=spec)
                outer_scope.result(1, equivalence=spec)

    context.check()
    with pytest.raises(AssertionError, match="Expected a direct pass for inner on cpu/float64"):
        context.check(expected_passes=("inner",))


@pytest.mark.parametrize("scenario", ["called_cpu_directly", "failed", "missing_reference"])
def test_check_only_accepts_a_recorded_successful_fallback(scenario):
    mps = (Backend.MPS, Precision.F32)
    spec = Equivalence(summarize=int)

    def fail():
        raise RuntimeError("Fallback failed")

    methods = {_REFERENCE: lambda: 1, _ALTERNATE: fail if scenario == "failed" else lambda: 1}
    with EquivalenceContext(reference=_REFERENCE, alternates=[mps]) as context:
        for pair in context.runs():
            with equivalence_scope("outer") as outer_scope:
                if pair == _REFERENCE and scenario == "missing_reference":
                    outer_scope.result(1, equivalence=spec)
                    continue
                requested = _ALTERNATE if pair == mps and scenario == "called_cpu_directly" else pair
                if pair == mps and scenario == "failed":
                    with pytest.raises(RuntimeError, match="Fallback failed"):
                        dispatch("inner", *requested, methods, equivalence=spec)
                else:
                    dispatch("inner", *requested, methods, equivalence=spec)
                outer_scope.result(1, equivalence=spec)

    with pytest.raises(AssertionError, match="Expected fallback to cpu/float32"):
        context.check(expected_fallbacks={("inner", mps): _ALTERNATE})


def test_enclosing_coverage_keeps_fallback_and_missing_invocations_visible():
    spec = Equivalence(summarize=int)
    methods = {_REFERENCE: lambda: 1, _ALTERNATE: lambda: 1}
    with EquivalenceContext(reference=_REFERENCE, alternates=[(Backend.MPS, Precision.F32)]) as context:
        for backend, precision in context.runs():
            with equivalence_scope("group") as group_scope:
                value = dispatch("fallback", backend, precision, methods, equivalence=spec)
                if backend == Backend.SIMPLE:
                    dispatch("reference_only", backend, precision, methods, equivalence=spec)
                group_scope.result(value, equivalence=spec)

        context.check()
        with pytest.raises(AssertionError, match="Alternate used cpu/float32"):
            context.check(expected_fallbacks={})
        results = {result.name: result for result in context.results}
    assert results["fallback"].status == "covered"
    assert results["fallback"].alternate_backend == _ALTERNATE
    assert results["reference_only"].status == "covered"
    assert results["reference_only"].alternate_backend is None


def test_summary_is_evaluated_during_the_run_and_scales_per_value():
    def compute(backend):
        return np.array([100, 0 if backend == _REFERENCE else 1e-6])

    methods = {_REFERENCE: compute, _ALTERNATE: compute}
    spec = Equivalence(summarize=(np.max, np.min), rtol=(1e-5, 0), atol=(0, 1e-8))
    work = dispatch("stage", *_REFERENCE, methods, _REFERENCE, equivalence=spec)
    assert work[0] == 100
    with EquivalenceContext(reference=_REFERENCE, alternates=[_ALTERNATE]) as context:
        for backend in context.runs():
            work = dispatch("stage", *backend, methods, backend, equivalence=spec)
            work[:] = 0

    outcome, = context.results
    assert outcome.status == "failed"
    assert outcome.detail.startswith("Summary 2:")
    assert context.report() == "stage: 0/1 pass"


def test_tolerance_sequences_must_match_the_summary_functions():
    with pytest.raises(ValueError, match="rtol must have one value per summary"):
        Equivalence(summarize=(np.min, np.max), rtol={_ALTERNATE: (1e-5,)})


@pytest.mark.parametrize(
    ("actual", "reference", "message"),
    [([0], [[0]], "Shape differs"), ([np.inf], [np.inf], "Non-finite values")],
)
def test_default_comparator_requires_equal_shapes_and_finite_values(actual, reference, message):
    assert message in compare_arrays(actual, reference, rtol=0, atol=0)


def test_zero_tolerance_compares_integer_summaries_exactly():
    reference = np.array([2**53, 2**63 - 1], dtype=np.int64)
    same = np.array([2**53, 2**63 - 1], dtype=np.uint64)
    different = np.array([2**53 + 1, 2**63 - 1], dtype=np.uint64)

    assert compare_arrays(same, reference, rtol=0, atol=0) is None
    assert compare_arrays(different, reference, rtol=0, atol=0) == "Integer values differ"
