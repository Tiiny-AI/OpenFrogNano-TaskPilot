import pytest

import offline_example as builder


@pytest.fixture
def example(tmp_path):
    return builder.build(tmp_path / "example")
