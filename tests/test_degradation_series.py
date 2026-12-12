"""Deterministic tests for the P1/P3 series diagnostics."""

from __future__ import annotations

import numpy as np

from scripts.run_degradation_series import linear_cka


def test_cka_identity_scale_and_rotation() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 8))
    assert abs(linear_cka(x, x) - 1.0) < 1e-9
    # Isotropic scaling and orthogonal rotation leave linear CKA unchanged.
    assert abs(linear_cka(x, 3.5 * x) - 1.0) < 1e-9
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert abs(linear_cka(x, x @ q) - 1.0) < 1e-6


def test_cka_row_order_and_translation() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 6))
    y = rng.normal(size=(40, 6))
    perm = rng.permutation(40)
    assert abs(linear_cka(x, y) - linear_cka(x[perm], y[perm])) < 1e-9
    shift = np.full((1, 6), 5.0)
    assert abs(linear_cka(x, y) - linear_cka(x + shift, y + shift)) < 1e-9


def test_cka_unrelated_matrices_are_small() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(128, 16))
    y = rng.normal(size=(128, 16))
    assert 0.0 <= linear_cka(x, y) < 0.4
