"""Numerical core for a deliberately limited Cross-LoRA projection.

The equations in Xia et al. (arXiv:2508.05232), section 3, require the
source update and aligned target bases to have the same outer dimensions in
equation (7).  A caller can supply explicit semiorthogonal coordinate maps
to transform the update for unequal shapes. This extension is not specified
by the paper and needs independent validation for each model pair. We do not
infer mappings for fused tensors, experts, or unequal layer counts.

NumPy is a connector dependency, imported lazily so the catalogue can run
without the numerical environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


class UnsupportedMapping(ValueError):
    """The requested projection has no implemented and validated mapping."""


@dataclass(frozen=True)
class Projection:
    # PEFT-style factors: exported_scale * B @ A is the exported update.
    a: Any
    b: Any
    diagnostics: dict[str, Any]


def project_matrix(
    source_weight: Any,
    target_weight: Any,
    source_a: Any,
    source_b: Any,
    *,
    decomposition_rank: int,
    export_rank: int,
    source_scale: float = 1.0,
    exported_scale: float = 1.0,
    precision: str = "float64",
    row_map: Any = None,
    column_map: Any = None,
    mapping_id: str | None = None,
    cache=None,
    module="",
) -> Projection:
    """Align SVD subspaces, project an update and factorise it for export.

    All arrays use the conventional linear weight layout (out, in), A has
    shape (adapter rank, in), and B has shape (out, adapter rank). The caller
    must verify module semantics and arrange a one-to-one mapping before using
    this numerical function. Neither input is modified.
    """
    import numpy as np

    if precision not in ("float32", "float64"):
        raise ValueError("precision must be float32 or float64")
    dtype = np.dtype(precision)
    try:
        ws, wt, a, b = (
            np.asarray(x, dtype=dtype)
            for x in (source_weight, target_weight, source_a, source_b)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("weights must be numeric arrays") from exc
    if any(x.ndim != 2 for x in (ws, wt, a, b)):
        raise ValueError("weights and LoRA factors must be matrices")
    mapped = row_map is not None or column_map is not None
    if ws.shape != wt.shape and not mapped:
        raise UnsupportedMapping(
            f"unequal matrix shapes {ws.shape} and {wt.shape}: "
            "supply a validated explicit coordinate mapping"
        )
    if mapped:
        if (
            row_map is None
            or column_map is None
            or not mapping_id
            or not mapping_id.strip()
        ):
            raise UnsupportedMapping(
                "both coordinate maps and a mapping identity are required"
            )
        row_map, column_map = (
            np.asarray(x, dtype=dtype) for x in (row_map, column_map)
        )
        for name, matrix, expected in (
            ("row", row_map, (wt.shape[0], ws.shape[0])),
            ("column", column_map, (wt.shape[1], ws.shape[1])),
        ):
            if matrix.shape != expected or not np.isfinite(matrix).all():
                raise UnsupportedMapping(
                    f"{name} map must be finite with shape {expected}"
                )
            # A rectangular map can preserve only the smaller space. Reject
            # arbitrary scaling or padding masquerading as a basis mapping.
            gram = (
                matrix.T @ matrix if expected[0] >= expected[1] else matrix @ matrix.T
            )
            tolerance = 1e-5 if precision == "float32" else 1e-10
            if not np.allclose(
                gram, np.eye(min(expected)), atol=tolerance, rtol=tolerance
            ):
                raise UnsupportedMapping(
                    f"{name} map must have orthonormal rows or columns"
                )
    if (
        a.shape[0] < 1
        or b.shape[1] != a.shape[0]
        or (b.shape[0], a.shape[1]) != ws.shape
    ):
        raise ValueError("LoRA factor dimensions do not match source weight")
    if any(not np.isfinite(x).all() for x in (ws, wt, a, b)):
        raise ValueError("input contains non-finite values")
    if (
        not math.isfinite(source_scale)
        or not math.isfinite(exported_scale)
        or exported_scale == 0
    ):
        raise ValueError("scales must be finite and exported_scale must be nonzero")
    limit = min(*ws.shape, *wt.shape)
    if (
        isinstance(decomposition_rank, bool)
        or not isinstance(decomposition_rank, int)
        or not 1 <= decomposition_rank <= limit
    ):
        raise ValueError(f"decomposition_rank must be between 1 and {limit}")
    if (
        isinstance(export_rank, bool)
        or not isinstance(export_rank, int)
        or not 1 <= export_rank <= limit
    ):
        raise ValueError(f"export_rank must be between 1 and {limit}")

    from .decompositions import decompose

    us, ss, vhs, source_hit = decompose(ws, decomposition_rank, module, cache)
    ut, st, vht, target_hit = decompose(wt, decomposition_rank, module, cache)
    vs, vt = vhs.T, vht.T
    # For orthonormal SVD columns, P = U_target @ U_source.T is a
    # minimum-norm solution of min_P ||P @ U_source - U_target||_F.
    # Associate products this way to avoid materialising a huge dense P.
    aligned_u = ut @ (us.T @ us)
    aligned_v = vt @ (vs.T @ vs)
    update = (b @ a) * source_scale
    if mapped:
        update = row_map @ update @ column_map.T
    shifted = aligned_u @ (aligned_u.T @ update @ aligned_v) @ aligned_v.T
    u, singular, vh = np.linalg.svd(shifted, full_matrices=False)
    # SVD factorisation provides the Frobenius-optimal exported rank. Scaling
    # is kept separate from the source scale and may differ from it.
    root = np.sqrt(singular[:export_rank])
    exported_b = (u[:, :export_rank] * root) / exported_scale
    exported_a = root[:, None] * vh[:export_rank, :]
    actual = exported_scale * (exported_b @ exported_a)
    if not np.isfinite(actual).all():
        raise ValueError("projection produced non-finite output")
    source_approx = (us * ss[:decomposition_rank]) @ vs.T
    target_approx = (ut * st[:decomposition_rank]) @ vt.T
    return Projection(
        a=exported_a,
        b=exported_b,
        diagnostics={
            "algorithm": "xia-2025-explicit-coordinate-map-extension-v1"
            if mapped
            else "xia-2025-equal-shape-v1",
            "mapping_id": mapping_id if mapped else None,
            "precision": precision,
            "cache_hits": {"source": source_hit, "target": target_hit},
            "source_shape": list(ws.shape),
            "target_shape": list(wt.shape),
            "decomposition_rank": decomposition_rank,
            "source_adapter_rank": a.shape[0],
            "export_rank": export_rank,
            "source_scale": source_scale,
            "exported_scale": exported_scale,
            "source_base_reconstruction_error": float(
                np.linalg.norm(ws - source_approx)
            ),
            "target_base_reconstruction_error": float(
                np.linalg.norm(wt - target_approx)
            ),
            "alignment_u_error": float(np.linalg.norm(aligned_u - ut)),
            "alignment_v_error": float(np.linalg.norm(aligned_v - vt)),
            "update_projection_error": float(np.linalg.norm(update - shifted)),
            "export_reconstruction_error": float(np.linalg.norm(shifted - actual)),
            "non_finite_output": False,
        },
    )
