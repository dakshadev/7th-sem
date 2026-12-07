"""Checks for the review generator; never download a dataset or train a model."""

from copy import deepcopy
from pathlib import Path
from shutil import copytree

import pytest

from scripts.build_failure_review import (
    RESULTS,
    bert_scores,
    build_report,
    load_evidence,
    read_json,
)


def test_report_reuses_the_verified_bert_table_and_qualifies_lsa() -> None:
    evidence = load_evidence()
    text = build_report(evidence)
    expected = [
        ("Released BERT", "71.6%", "85.6%"),
        ("BERT + normal text", "70.6%", "84.5%"),
        ("BERT + scrambled text", "51.1%", "85.3%"),
    ]
    assert evidence.bert_rows() == expected
    assert all("| " + " | ".join(row) + " |" in text for row in expected)
    assert "The comparison is not\nhead-to-head." in text
    assert "have not isolated its cause" in text


def test_report_refuses_missing_arm() -> None:
    word = deepcopy(read_json(RESULTS / "bert_cpt" / "word_order_cpu.json"))
    news = read_json(RESULTS / "bert_cpt" / "ag_news_cpu.json")
    del word["students"]["cpt:shuffled"]
    with pytest.raises(ValueError, match="Both BERT arms"):
        bert_scores(word, news)


def test_report_refuses_changed_raw_result(tmp_path: Path) -> None:
    path = tmp_path / "bert_cpt"
    copytree(RESULTS / "bert_cpt", path)
    result = path / "word_order_cpu.json"
    result.write_bytes(result.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest mismatch: word_order_cpu.json"):
        load_evidence(tmp_path)


def test_swap_task_duplicates_are_reported() -> None:
    evidence = load_evidence()
    assert evidence.pair_audit == (4000, 5)
    assert "found 5 unique exact normalised originals" in build_report(evidence)
