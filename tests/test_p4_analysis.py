"""Unit tests for the P4 seed analysis helpers."""

from __future__ import annotations

import pytest

from scripts.analyze_sst2_seeds import common_fingerprint, percentile_interval


def fingerprint(**overrides):
    base = {
        "dataset": "nyu-mll/glue",
        "config": "sst2",
        "sampling_seed": 42,
        "train_rows": 6000,
        "test_rows": 2000,
        "revision": "bcdcba79",
    }
    base.update(overrides)
    return base


def test_matching_fingerprints_pass() -> None:
    verified = common_fingerprint([fingerprint(), fingerprint()])
    assert verified["revision"] == "bcdcba79"
    assert verified["train_rows"] == 6000


def test_older_artifact_without_revision_is_accepted() -> None:
    verified = common_fingerprint([fingerprint(revision=None), fingerprint()])
    assert "revision" not in verified
    assert verified["test_rows"] == 2000


def test_conflicting_fingerprints_are_rejected() -> None:
    with pytest.raises(SystemExit, match="disagree"):
        common_fingerprint([fingerprint(), fingerprint(train_rows=5000)])


def test_percentile_interval_is_deterministic_and_ordered() -> None:
    low_a, high_a = percentile_interval([-0.05, -0.02, -0.01])
    low_b, high_b = percentile_interval([-0.05, -0.02, -0.01])
    assert (low_a, high_a) == (low_b, high_b)
    assert low_a <= high_a
    assert low_a <= -0.02 <= high_a
