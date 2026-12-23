import pytest

np = pytest.importorskip("numpy")

from lorafactory.cross import UnsupportedMapping, project_matrix


def test_projection_matches_independent_diagonal_example_and_scaling():
    source = np.diag([5.0, 4.0, 1.0])
    target = np.diag([7.0, 6.0, 2.0])
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    result = project_matrix(
        source,
        target,
        a,
        b,
        decomposition_rank=2,
        export_rank=2,
        source_scale=0.5,
        exported_scale=2.0,
    )
    expected = np.zeros((3, 3))
    expected[:2, :2] = 0.5 * (b @ a)[:2, :2]
    np.testing.assert_allclose(2.0 * result.b @ result.a, expected, atol=1e-12)
    assert result.diagnostics["source_adapter_rank"] == 2
    assert result.diagnostics["export_reconstruction_error"] < 1e-12


def test_rectangular_explicit_coordinate_mapping_matches_reference():
    source = np.diag([5.0, 3.0])
    target = np.diag([7.0, 5.0, 3.0])
    row = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    column = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    a = np.array([[2.0, 3.0]])
    b = np.array([[4.0], [5.0]])
    result = project_matrix(
        source,
        target,
        a,
        b,
        decomposition_rank=2,
        export_rank=1,
        row_map=row,
        column_map=column,
        mapping_id="fixture-verified-basis",
    )
    expected = row @ (b @ a) @ column.T
    np.testing.assert_allclose(result.b @ result.a, expected, atol=1e-12)
    assert result.diagnostics["mapping_id"] == "fixture-verified-basis"
    assert "extension" in result.diagnostics["algorithm"]


def test_unsupported_shapes_and_unvalidated_mapping_are_rejected():
    args = (np.eye(2), np.eye(3), np.ones((1, 2)), np.ones((2, 1)))
    with pytest.raises(UnsupportedMapping, match="coordinate mapping"):
        project_matrix(*args, decomposition_rank=1, export_rank=1)
    with pytest.raises(UnsupportedMapping, match="orthonormal"):
        project_matrix(
            *args,
            decomposition_rank=1,
            export_rank=1,
            row_map=np.ones((3, 2)),
            column_map=np.ones((3, 2)),
            mapping_id="invalid",
        )


def test_invalid_adapter_and_nonfinite_inputs_are_rejected():
    with pytest.raises(ValueError, match="LoRA factor dimensions"):
        project_matrix(
            np.eye(2),
            np.eye(2),
            np.ones((2, 3)),
            np.ones((2, 2)),
            decomposition_rank=1,
            export_rank=1,
        )
    with pytest.raises(ValueError, match="non-finite"):
        project_matrix(
            np.eye(2),
            np.eye(2),
            np.array([[np.nan, 1.0]]),
            np.ones((2, 1)),
            decomposition_rank=1,
            export_rank=1,
        )


def test_svd_cache_reuse_and_damage(tmp_path):
    import numpy as np

    from lorafactory.decompositions import decompose

    matrix = np.array([[2.0, 0.0], [0.0, 1.0]])
    first = decompose(matrix, 1, "proj", tmp_path)
    assert not first[-1] and decompose(matrix, 1, "proj", tmp_path)[-1]
    next(tmp_path.glob("*.npz")).write_bytes(b"damaged")
    assert not decompose(matrix, 1, "proj", tmp_path)[-1]
    assert not decompose(matrix, 2, "proj", tmp_path)[-1]
    assert not decompose(matrix * 2, 1, "proj", tmp_path)[-1]
