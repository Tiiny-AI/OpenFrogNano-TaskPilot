"""Synthetic review blind spots, independent of retired prompt wording."""
from copy import deepcopy


def test_special_key_success_does_not_cover_general_key_collision():
    def merge(source, outputs, retained):
        result = dict(source)
        for key, value in outputs.items():
            if key not in retained or key not in result:
                result[key] = value
        return result

    source = dict(special='SOURCE', general='SOURCE')
    outputs = dict(special='OUTPUT', general='OUTPUT')
    result = merge(source, outputs, retained={'special'})
    assert result['special'] == source['special']
    assert result['general'] != source['general']
    assert merge({'source_only': 1}, {'output_only': 2}, set()) == dict(source_only=1, output_only=2)


def test_equal_columns_do_not_establish_equal_values():
    original = {'columns': ['geometry', 'speed'], 'values': [(0, 1), (2, 3)]}
    mutated = deepcopy(original)
    mutated['values'][0] = (0, 99)
    assert mutated['columns'] == original['columns']
    assert mutated != original


def test_shared_nonmutation_does_not_imply_equal_mode_outputs():
    points = ((0, 0), (2, 0), (4, 4), (8, 8))
    before = deepcopy(points)
    point_result = tuple(p for p in points if 1 <= p[0] <= 5 and -1 <= p[1] <= 5)
    line_result = ((1, 0), (2, 0), (4, 4), (5, 5))
    assert points == before
    assert point_result == ((2, 0), (4, 4))
    assert point_result != line_result
