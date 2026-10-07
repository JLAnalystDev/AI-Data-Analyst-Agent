"""FINDING 3 — CSV loader fails closed on unusable input.

A failed/empty/invalid dataset must raise a clear, user-facing error through
the normal job/UI failure path — never become a fake analytical dataframe.
"""

import pandas as pd
import pytest

from analyzer.loader import load_dataset


class DummyUpload:
    def __init__(self, name: str, payload: bytes):
        self.name = name
        self._payload = payload

    def read(self):
        return self._payload


def test_malformed_ragged_csv_raises_instead_of_fake_frame():
    uploaded = DummyUpload("data.csv", b"a,b\n1,2,3\n4\n")

    with pytest.raises(ValueError, match="no data rows|parsed into a usable dataset"):
        load_dataset(uploaded)


def test_short_rows_are_preserved_not_rejected():
    # Established contract (see test_test10_*): short rows are NaN-padded,
    # preserved, and reported through missingness analysis — not rejected.
    uploaded = DummyUpload("data.csv", b"a,b\n1,2\n3\n4,5\n")
    df = load_dataset(uploaded)

    assert len(df) == 3
    assert pd.isna(df["b"].iloc[1])


def test_header_only_csv_raises():
    uploaded = DummyUpload("data.csv", b"a,b,c\n")

    with pytest.raises(ValueError, match="no data rows|usable dataset"):
        load_dataset(uploaded)


def test_garbage_bytes_raise():
    uploaded = DummyUpload("data.csv", b"\x00\x01\x02\xff\xfe\n\x00\x00")

    with pytest.raises(ValueError):
        load_dataset(uploaded)


def test_malformed_quotes_raise():
    uploaded = DummyUpload("data.csv", b'a,b\n"1,2\n3,4\n')

    with pytest.raises(ValueError):
        load_dataset(uploaded)


def test_valid_csv_loads_unaffected():
    uploaded = DummyUpload("data.csv", b"Region,Sales\nWest,100\nEast,80\nNorth,60\n")
    df = load_dataset(uploaded)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert set(df.columns) == {"Region", "Sales"}


def test_valid_semicolon_csv_loads_unaffected():
    uploaded = DummyUpload("data.csv", "Region;Sales\nWest;100\nEast;80\n".encode("utf-8"))
    df = load_dataset(uploaded)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2


def test_empty_bytes_rejected_at_validation():
    from analyzer.loader import validate_uploaded_file

    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_file(DummyUpload("data.csv", b"   \n  "))


def test_failure_message_is_user_facing():
    uploaded = DummyUpload("data.csv", b"a,b,c\n")
    try:
        load_dataset(uploaded)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        message = str(exc).lower()
        assert "header" in message or "data rows" in message
        assert "traceback" not in message
