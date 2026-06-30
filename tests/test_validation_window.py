"""Tests for ValidationWindow — Phase 17A.

Coverage:
  - valid property: chronological ordering, no overlap, non-empty periods.
  - valid property: adjacent periods (train_end == validation_start) accepted.
  - valid property: various invalid configurations.
  - to_dict(): all six fields present as ISO-format date strings.
  - from_dict(): all six fields restored correctly.
  - Round-trip: to_dict() → from_dict() preserves all fields and valid state.
  - No network calls.
"""

from __future__ import annotations

import socket
from datetime import date
from typing import Any

from src.validation.validation_window import ValidationWindow


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_window(
    *,
    train_start: date = date(2015, 1, 1),
    train_end: date = date(2018, 12, 31),
    validation_start: date = date(2019, 1, 1),
    validation_end: date = date(2020, 12, 31),
    out_of_sample_start: date = date(2021, 1, 1),
    out_of_sample_end: date = date(2023, 12, 31),
) -> ValidationWindow:
    return ValidationWindow(
        train_start=train_start,
        train_end=train_end,
        validation_start=validation_start,
        validation_end=validation_end,
        out_of_sample_start=out_of_sample_start,
        out_of_sample_end=out_of_sample_end,
    )


def _default_window() -> ValidationWindow:
    return _make_window()


# ---------------------------------------------------------------------------
# valid — True cases
# ---------------------------------------------------------------------------


def test_valid_true_when_all_periods_chronological_and_nonoverlapping() -> None:
    assert _default_window().valid is True


def test_valid_true_when_train_and_validation_adjacent() -> None:
    # train_end == validation_start (no gap required)
    w = _make_window(train_end=date(2018, 12, 31), validation_start=date(2018, 12, 31))
    assert w.valid is True


def test_valid_true_when_validation_and_oos_adjacent() -> None:
    # validation_end == out_of_sample_start
    w = _make_window(validation_end=date(2020, 12, 31), out_of_sample_start=date(2020, 12, 31))
    assert w.valid is True


def test_valid_true_when_all_three_adjacent() -> None:
    w = ValidationWindow(
        train_start=date(2015, 1, 1),
        train_end=date(2018, 12, 31),
        validation_start=date(2018, 12, 31),
        validation_end=date(2020, 12, 31),
        out_of_sample_start=date(2020, 12, 31),
        out_of_sample_end=date(2023, 12, 31),
    )
    assert w.valid is True


def test_valid_true_with_single_day_gap_between_periods() -> None:
    w = _make_window(
        train_end=date(2018, 12, 31),
        validation_start=date(2019, 1, 2),
        validation_end=date(2020, 12, 31),
        out_of_sample_start=date(2021, 1, 2),
    )
    assert w.valid is True


# ---------------------------------------------------------------------------
# valid — False cases
# ---------------------------------------------------------------------------


def test_invalid_when_train_start_equals_train_end() -> None:
    w = _make_window(train_start=date(2018, 12, 31), train_end=date(2018, 12, 31))
    assert w.valid is False


def test_invalid_when_train_start_after_train_end() -> None:
    w = _make_window(train_start=date(2019, 1, 1), train_end=date(2018, 12, 31))
    assert w.valid is False


def test_invalid_when_validation_period_empty() -> None:
    w = _make_window(
        validation_start=date(2020, 1, 1),
        validation_end=date(2020, 1, 1),
    )
    assert w.valid is False


def test_invalid_when_validation_period_reversed() -> None:
    w = _make_window(
        validation_start=date(2020, 12, 31),
        validation_end=date(2019, 1, 1),
    )
    assert w.valid is False


def test_invalid_when_oos_period_empty() -> None:
    w = _make_window(
        out_of_sample_start=date(2023, 1, 1),
        out_of_sample_end=date(2023, 1, 1),
    )
    assert w.valid is False


def test_invalid_when_oos_period_reversed() -> None:
    w = _make_window(
        out_of_sample_start=date(2023, 12, 31),
        out_of_sample_end=date(2021, 1, 1),
    )
    assert w.valid is False


def test_invalid_when_validation_overlaps_training() -> None:
    # validation_start < train_end
    w = _make_window(
        train_end=date(2019, 6, 30),
        validation_start=date(2019, 1, 1),
    )
    assert w.valid is False


def test_invalid_when_oos_overlaps_validation() -> None:
    # out_of_sample_start < validation_end
    w = _make_window(
        validation_end=date(2021, 6, 30),
        out_of_sample_start=date(2021, 1, 1),
    )
    assert w.valid is False


def test_invalid_when_all_dates_are_same() -> None:
    d = date(2020, 1, 1)
    w = ValidationWindow(
        train_start=d, train_end=d,
        validation_start=d, validation_end=d,
        out_of_sample_start=d, out_of_sample_end=d,
    )
    assert w.valid is False


# ---------------------------------------------------------------------------
# to_dict()
# ---------------------------------------------------------------------------


def test_to_dict_has_train_start() -> None:
    assert "train_start" in _default_window().to_dict()


def test_to_dict_has_train_end() -> None:
    assert "train_end" in _default_window().to_dict()


def test_to_dict_has_validation_start() -> None:
    assert "validation_start" in _default_window().to_dict()


def test_to_dict_has_validation_end() -> None:
    assert "validation_end" in _default_window().to_dict()


def test_to_dict_has_out_of_sample_start() -> None:
    assert "out_of_sample_start" in _default_window().to_dict()


def test_to_dict_has_out_of_sample_end() -> None:
    assert "out_of_sample_end" in _default_window().to_dict()


def test_to_dict_all_values_are_strings() -> None:
    d = _default_window().to_dict()
    for key in (
        "train_start", "train_end",
        "validation_start", "validation_end",
        "out_of_sample_start", "out_of_sample_end",
    ):
        assert isinstance(d[key], str), f"{key} should be a string"


def test_to_dict_train_start_is_iso_format() -> None:
    d = _default_window().to_dict()
    parsed = date.fromisoformat(d["train_start"])  # must not raise
    assert parsed == date(2015, 1, 1)


def test_to_dict_out_of_sample_end_is_iso_format() -> None:
    d = _default_window().to_dict()
    parsed = date.fromisoformat(d["out_of_sample_end"])
    assert parsed == date(2023, 12, 31)


# ---------------------------------------------------------------------------
# from_dict()
# ---------------------------------------------------------------------------


def test_from_dict_restores_train_start() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.train_start == w.train_start


def test_from_dict_restores_train_end() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.train_end == w.train_end


def test_from_dict_restores_validation_start() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.validation_start == w.validation_start


def test_from_dict_restores_validation_end() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.validation_end == w.validation_end


def test_from_dict_restores_out_of_sample_start() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.out_of_sample_start == w.out_of_sample_start


def test_from_dict_restores_out_of_sample_end() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.out_of_sample_end == w.out_of_sample_end


def test_from_dict_restores_valid_property() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.valid == w.valid


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------


def test_round_trip_valid_window_all_fields_preserved() -> None:
    w = _default_window()
    restored = ValidationWindow.from_dict(w.to_dict())
    assert restored.train_start == w.train_start
    assert restored.train_end == w.train_end
    assert restored.validation_start == w.validation_start
    assert restored.validation_end == w.validation_end
    assert restored.out_of_sample_start == w.out_of_sample_start
    assert restored.out_of_sample_end == w.out_of_sample_end


def test_round_trip_to_dict_equals_original_dict() -> None:
    w = _default_window()
    assert w.to_dict() == ValidationWindow.from_dict(w.to_dict()).to_dict()


# ---------------------------------------------------------------------------
# No network calls
# ---------------------------------------------------------------------------


def test_no_network_calls() -> None:
    original = socket.getaddrinfo

    def _block(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Unexpected network call: {args}")

    socket.getaddrinfo = _block  # type: ignore[assignment]
    try:
        w = _default_window()
        _ = w.valid
        _ = w.to_dict()
        _ = ValidationWindow.from_dict(w.to_dict())
    finally:
        socket.getaddrinfo = original
