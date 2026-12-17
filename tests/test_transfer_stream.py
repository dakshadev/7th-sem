"""Tests for the pinned three-track corpus builder."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_transfer_stream import is_usable_line


def test_filter_drops_blank_headers_and_keeps_prose() -> None:
    assert is_usable_line("  ") is None
    assert is_usable_line(" = Article title = ") is None
    assert is_usable_line(" A real line. ") == "A real line."
    assert is_usable_line(" A = B equation. ") == "A = B equation."


def test_committed_corpus_manifest_has_enough_common_stream_for_budget() -> None:
    manifest = json.loads(Path("results/person1/transfer_corpus.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["source"]["revision"] == "b08601e04326c79dfdd32d625aee71d232d685c3"
    assert set(manifest["seeds"]) == {"17", "43", "59"}
    assert len(manifest["source"]["base_order_sha256"]) == 64
    assert manifest["source"]["selected_rows"] == len(manifest["row_ids"])
    for seed in manifest["seeds"].values():
        assert seed["counts"]["nonpadding_tokens"] >= manifest["budget_tokens"]
        assert seed["shuffle"]["base_order_sha256"] == manifest["source"]["base_order_sha256"]
        assert len(seed["artifact"]["sha256"]) == 64
