"""Unit tests for the saved quotes CRUD module (issue #338, Phase 6)."""

from __future__ import annotations

import pytest

from voxint.api.saved_quotes import csv_safe


class TestCsvSafe:
    def test_plain_text_unchanged(self) -> None:
        assert csv_safe("hello world") == "hello world"

    def test_empty_string_unchanged(self) -> None:
        assert csv_safe("") == ""

    @pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
    def test_formula_prefix_escaped(self, prefix: str) -> None:
        value = f"{prefix}SUM(A1:A10)"
        assert csv_safe(value) == f"'{prefix}SUM(A1:A10)"

    def test_number_string_unchanged(self) -> None:
        assert csv_safe("42.5") == "42.5"

    @pytest.mark.parametrize("ws", ["\t", "\r", "\n", " "])
    def test_whitespace_prefixed_formula_escaped(self, ws: str) -> None:
        value = f"{ws}=SUM(A1)"
        assert csv_safe(value) == f"'{ws}=SUM(A1)"

    def test_whitespace_only_unchanged(self) -> None:
        assert csv_safe("   ") == "   "

    @pytest.mark.parametrize("leader", ["\t", "\r"])
    def test_tab_or_carriage_return_leader_escaped(self, leader: str) -> None:
        # OWASP lists both as formula leaders on their own (#893 review L4).
        assert csv_safe(f"{leader}hello") == f"'{leader}hello"

    @pytest.mark.parametrize("value", ["\nhello", " hello", "hello\tthere"])
    def test_other_whitespace_before_plain_text_unchanged(self, value: str) -> None:
        assert csv_safe(value) == value
