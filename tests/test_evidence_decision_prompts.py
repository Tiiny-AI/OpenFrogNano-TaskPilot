"""Review report compatibility and synthetic scope counterexamples."""
from collections import OrderedDict
import inspect

import pytest

from test_quality_review import model_report, parse


@pytest.mark.parametrize('verdict,kind', [
    ('clean', 'gold_error'), ('uncertain', 'gold_error'),
    ('defect', 'gold_error'), ('defect', 'test_gap'),
    ('defect', 'contradiction'), ('defect', 'requirement_drift'),
])
def test_decisions_still_use_the_existing_thin_report_protocol(verdict, kind):
    report = model_report(verdict=verdict, kind=kind)
    source = b'def test_example():\n    assert True\n' if report.get('counterexample') else None
    converted, files = parse(report, source)
    assert converted['verdict'] == verdict
    assert ('counterexample.py' in files) == bool(source)
    assert set(report) <= {'schema_version', 'verdict', 'requirements', 'findings', 'counterexample'}


def test_same_code_pattern_on_different_inputs_is_not_a_regression_comparison():
    # Trusted synthetic example, not execution of an archived task or its patch.
    def refresh(front_on_add, repeat):
        cache = OrderedDict()
        for key in ('a', 'b', repeat):
            if len(cache) >= 2:
                cache.popitem()
            cache[key] = key
            if front_on_add:
                cache.move_to_end(key, last=False)
        return set(cache)

    assert refresh(False, 'b') == {'a', 'b'}
    assert refresh(True, 'b') == {'b'}
    assert refresh(False, 'a') == {'a'}  # A different old failure does not excuse the first regression.


def test_arity_acceptance_does_not_establish_optional_parameter_meaning():
    positional = [p for p in inspect.signature(str.split).parameters.values()
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    assert len(positional) >= 2
    assert str.split('Alpha beta') == ['Alpha', 'beta']
    with pytest.raises(TypeError):
        str.split('Alpha beta', True)
