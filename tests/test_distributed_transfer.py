"""Retired transfer methods cannot be assigned to workers."""

import pytest

from lorafactory import worker_operations


@pytest.mark.parametrize(
    "op", ["trans_preview", "trans_launch", "trans_kit_preview", "trans_kit_prepare"]
)
def test_retired_operations_are_not_advertised(op):
    assert op not in worker_operations.OPERATIONS
