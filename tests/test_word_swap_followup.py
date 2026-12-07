"""The follow-up report must not silently accept a stale or bounded probe."""

import json

import pytest

from scripts import package_word_swap_trajectory as packaging
from scripts.build_word_swap_followup import ENDPOINT, render, verify_endpoint


def test_followup_reports_the_saved_readouts_and_marks_missing_trajectory() -> None:
    evidence = json.loads(ENDPOINT.read_bytes())
    verify_endpoint(evidence)
    report = render(evidence)
    assert "637 test pairs" in report
    assert "| Untrained | 50.7% | 55.2% |" in report
    assert "| A2 (latent prediction) | 48.3% | 52.7% |" in report
    assert "No completed trajectory is included" in report


def test_followup_rejects_a_metric_that_disagrees_with_raw_pair_outcomes() -> None:
    evidence = json.loads(ENDPOINT.read_bytes())
    evidence["accuracies"]["init-s17"]["L4.site"] = 0.900
    with pytest.raises(ValueError, match="Outcome score mismatch"):
        verify_endpoint(evidence)


def test_packaging_preserves_archived_task_identity_in_an_lf_checkout() -> None:
    repo_task = b'{\n  "pairs_data": []\n}\n'
    archived = packaging._sha(repo_task.replace(b"\n", b"\r\n"))
    assert packaging.task_hashes(repo_task, repo_task, archived) == (
        archived, packaging._sha(repo_task),
    )
    with pytest.raises(ValueError, match="differ beyond line endings"):
        packaging.task_hashes(repo_task.replace(b"[]", b"[1]"), repo_task, archived)
    with pytest.raises(ValueError, match="digest does not match"):
        packaging.task_hashes(repo_task, repo_task, "0" * 64)
