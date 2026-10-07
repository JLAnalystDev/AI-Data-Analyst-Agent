"""Phase 0 — column type detection for the Global Superstore upload path.

These tests lock the behaviour of the value-driven type inference that fixes
"Numeric: 0 / Categorical: 24 / Date: 0" on a Global Superstore upload:

* the CSV and Excel readers keep pandas' native dtypes (no blanket ``dtype=str``)
* object/string columns that really hold numbers or dates are recovered from
  their *values*, above a documented high-confidence threshold
* genuinely mixed text stays categorical
* rows are never dropped and failed conversions are reported
* filenames and reader selection are driven by the real file extension

Run just these with::

    python -m pytest tests/test_phase0_column_types.py -q
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from analyzer.loader import load_dataset
from analyzer.profiler import profile_dataset
from analyzer.type_inference import (
    DATETIME_INFERENCE_THRESHOLD,
    NUMERIC_INFERENCE_THRESHOLD,
    get_carried_inference_report,
    infer_column_types,
    summarize_inference_report,
)

PESO = chr(0x20B1)  # peso sign, written as a code point to keep the file ASCII


class Upload:
    """Minimal file-like upload object, matching what Streamlit hands over."""

    def __init__(self, name: str, payload: bytes):
        self.name = name
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def seek(self, *args) -> None:
        pass


def _classify(values):
    """Run inference exactly as the profiler does and return the profile."""
    frame = pd.DataFrame({"value": list(values)})
    return profile_dataset(frame)


def _kind(values) -> str:
    profile = _classify(values)
    if profile["numeric_columns"]:
        return "numeric"
    if profile["datetime_columns"]:
        return "datetime"
    return "categorical"


# ============================================================================
# Test 1 — numeric strings
# ============================================================================


def test_test1_numeric_strings_are_inferred_numeric():
    assert _kind(["100", "200", "300"]) == "numeric"

    converted, report = infer_column_types(pd.DataFrame({"value": ["100", "200", "300"]}))
    assert pd.api.types.is_numeric_dtype(converted["value"])
    assert converted["value"].tolist() == [100, 200, 300]
    assert report["converted"]["value"]["inferred_type"] == "numeric"
    assert report["converted"]["value"]["parse_failures"] == 0
    assert report["converted"]["value"]["parse_success_pct"] == 100.0


# ============================================================================
# Test 2 — numeric strings with thousands separators / currency symbols
# ============================================================================


def test_test2_thousands_separators_and_currency_are_numeric():
    values = ["1,000.50", "$2,000.25", PESO + "1,234.56", "3,000", "-4,500.75"]
    assert _kind(values) == "numeric"

    converted, report = infer_column_types(pd.DataFrame({"value": values}))
    assert converted["value"].tolist() == [1000.50, 2000.25, 1234.56, 3000.0, -4500.75]
    assert report["converted"]["value"]["parse_failures"] == 0


def test_test2_plain_and_grouped_numbers_do_not_need_currency_support():
    assert _kind(["1234.56", "0", "-17", "3.5"]) == "numeric"


# ============================================================================
# Test 3 — date strings
# ============================================================================


def test_test3_iso_date_strings_are_inferred_datetime():
    values = ["2024-01-01", "2024-02-01", "2024-03-01"]
    assert _kind(values) == "datetime"

    converted, report = infer_column_types(pd.DataFrame({"value": values}))
    assert pd.api.types.is_datetime64_any_dtype(converted["value"])
    assert converted["value"].iloc[0] == pd.Timestamp("2024-01-01")
    assert report["converted"]["value"]["inferred_type"] == "datetime"


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(["2024-01-31", "01/31/2024", "31-Jan-2024"], id="mixed-us-and-month-name"),
        pytest.param(["31-01-2024", "05-02-2013", "17-10-2013"], id="day-first"),
        pytest.param(["01/31/2024", "02/29/2024", "03/01/2024"], id="us-slash"),
        pytest.param(["31-Jan-2024", "29-Feb-2024", "01-Mar-2024"], id="month-name"),
    ],
)
def test_test3_common_date_layouts_are_datetime(values):
    assert _kind(values) == "datetime"


# ============================================================================
# Test 4 — real categorical data
# ============================================================================


def test_test4_real_categorical_values_stay_categorical():
    values = ["Furniture", "Technology", "Office Supplies"] * 5
    assert _kind(values) == "categorical"


def test_test4_categorical_with_one_date_like_value_stays_categorical():
    values = ["Furniture", "Technology", "Office Supplies", "Critical", "2024-01-31"]
    assert _kind(values) == "categorical"


def test_test4_single_low_cardinality_column_is_not_coerced():
    frame = pd.DataFrame({"Segment": ["Consumer", "Corporate", "Home Office"]})
    profile = profile_dataset(frame)
    assert profile["categorical_columns"] == ["Segment"]
    assert profile["type_inference"]["converted"] == {}


# ============================================================================
# Test 5 — dirty / mixed columns
# ============================================================================


def test_test5_incompatible_mixture_stays_categorical():
    assert _kind(["ABC", "123", "DEF", "XYZ"]) == "categorical"


def test_test5_letter_prefix_codes_are_not_stripped_into_numbers():
    assert _kind(["A123", "B456", "C789"]) == "categorical"
    assert _kind(["RH-19495", "JR-16210", "CR-12730"]) == "categorical"


def test_test5_malformed_grouping_is_not_reinterpreted():
    # "1,2,3" is not a correctly grouped thousands separator; treating it as
    # 123 would silently corrupt the value. pandas would happily read it as the
    # date 2003-02-01, so the date-candidate shape guard has to reject it.
    assert _kind(["1,2,3", "4,5,6", "7,8,9"]) == "categorical"
    # European decimal comma is ambiguous on purpose and stays text.
    assert _kind(["1.234,56", "2.345,67", "3.456,78"]) == "categorical"
    # Version strings are ambiguous with dot-separated dates.
    assert _kind(["1.2.3", "1.2.4", "1.2.5"]) == "categorical"


def test_test5_below_threshold_mixture_stays_categorical():
    # 4 dirty values out of 20 = 80%, under the documented 95% threshold.
    values = [str(value) for value in range(16)] + ["N/A", "oops", "???", "!!!"]
    assert _kind(values) == "categorical"


def test_test5_threshold_is_exactly_the_documented_value():
    assert NUMERIC_INFERENCE_THRESHOLD == 0.95
    assert DATETIME_INFERENCE_THRESHOLD == 0.95

    # 95 of 100 parse -> accepted, and the 5 failures are reported.
    at_threshold = [str(value) for value in range(95)] + ["BAD"] * 5
    profile = _classify(at_threshold)
    assert profile["numeric_columns"] == ["value"]
    assert profile["type_inference"]["converted"]["value"]["parse_failures"] == 5

    # 94 of 100 parse -> rejected, stays text.
    below_threshold = [str(value) for value in range(94)] + ["BAD"] * 6
    assert _kind(below_threshold) == "categorical"


# ============================================================================
# Test 6 — CSV reader
# ============================================================================


def test_test6_csv_upload_uses_csv_reader_and_infers_types(tmp_path: Path):
    payload = (
        "Order ID,Order Date,Category,Sales,Quantity,Discount\n"
        "US-2013-1,16-04-2013,Technology,2309.65,7,0\n"
        "US-2013-2,22-04-2013,Furniture,3709.395,9,0.1\n"
        "US-2013-3,05-12-2011,Office Supplies,5175.171,9,0.1\n"
    ).encode("utf-8")
    csv_file = tmp_path / "orders.csv"
    csv_file.write_bytes(payload)

    df = load_dataset(Upload("orders.csv", csv_file.read_bytes()))

    assert list(df.columns) == ["Order ID", "Order Date", "Category", "Sales", "Quantity", "Discount"]
    assert pd.api.types.is_numeric_dtype(df["Sales"])
    assert pd.api.types.is_numeric_dtype(df["Quantity"])
    assert pd.api.types.is_numeric_dtype(df["Discount"])
    assert pd.api.types.is_datetime64_any_dtype(df["Order Date"])
    assert str(df["Category"].dtype) in {"str", "object"}

    profile = profile_dataset(df)
    assert set(profile["numeric_columns"]) == {"Sales", "Quantity", "Discount"}
    assert profile["datetime_columns"] == ["Order Date"]
    assert profile["categorical_columns"] == ["Order ID", "Category"]


def test_test6_csv_reader_never_forces_every_column_to_string():
    """Regression guard for the root cause: dtype=str in the CSV reader."""
    payload = b"a,b,c\n1,x,2024-01-01\n2,y,2024-02-01\n3,z,2024-03-01\n"
    df = load_dataset(Upload("types.csv", payload))

    assert pd.api.types.is_numeric_dtype(df["a"])
    assert pd.api.types.is_datetime64_any_dtype(df["c"])
    assert pd.api.types.is_numeric_dtype(df["b"]) is False


# ============================================================================
# Test 7 — XLSX reader
# ============================================================================


def _xlsx_bytes(frame: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False)
    return buffer.getvalue()


def test_test7_xlsx_upload_uses_excel_reader_and_infers_types(tmp_path: Path):
    source = pd.DataFrame(
        {
            "Order Date": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "Category": ["Furniture", "Technology", "Office Supplies"],
            "Sales": ["1,000.50", "$2,000.25", PESO + "3,000.00"],
        }
    )
    xlsx_file = tmp_path / "orders.xlsx"
    xlsx_file.write_bytes(_xlsx_bytes(source))

    df = load_dataset(Upload("orders.xlsx", xlsx_file.read_bytes()))

    assert pd.api.types.is_numeric_dtype(df["Sales"])
    assert df["Sales"].tolist() == [1000.50, 2000.25, 3000.00]
    assert pd.api.types.is_datetime64_any_dtype(df["Order Date"])

    profile = profile_dataset(df)
    assert profile["numeric_columns"] == ["Sales"]
    assert profile["datetime_columns"] == ["Order Date"]
    assert profile["categorical_columns"] == ["Category"]


def test_test7_native_numeric_cells_stay_numeric(tmp_path: Path):
    source = pd.DataFrame({"Sales": [1.5, 2.5], "Category": ["A", "B"]})
    xlsx_file = tmp_path / "native.xlsx"
    xlsx_file.write_bytes(_xlsx_bytes(source))

    df = load_dataset(Upload("native.xlsx", xlsx_file.read_bytes()))
    assert df["Sales"].tolist() == [1.5, 2.5]
    assert profile_dataset(df)["numeric_columns"] == ["Sales"]


# ============================================================================
# Test 8 — filename / extension handling
# ============================================================================


def test_test8_csv_filename_is_not_turned_into_csv_xlsx(tmp_path: Path):
    payload = b"a,b\n1,2\n3,4\n"
    uploaded = Upload("Global_Superstore2.csv", payload)

    assert Path(uploaded.name).suffix.lower() == ".csv"
    assert not uploaded.name.endswith(".csv.xlsx")

    df = load_dataset(uploaded)
    assert uploaded.name == "Global_Superstore2.csv", "the loader must not rename the upload"
    assert list(df.columns) == ["a", "b"]


def test_test8_csv_xlsx_name_keeps_the_excel_reader():
    """``.csv.xlsx`` really is an XLSX file that happens to contain CSV text.

    The extension is the only reliable signal, so the Excel reader must win and
    the name must not be rewritten. Stripping ``.xlsx`` here would hand XLSX
    bytes to the CSV reader and break the upload. The payload below reproduces
    the real Global Superstore file: raw CSV rows trapped in a single Excel
    cell because the CSV was imported with the wrong delimiter.
    """
    trapped_header = (
        "Row ID,Order ID,Order Date,Ship Date,Ship Mode,Customer ID,Customer Name,"
        "Segment,City,State,Country,Postal Code,Market,Region,Product ID,Category,"
        "Sub-Category,Product Name,Sales"
    )
    trapped = pd.DataFrame(
        {
            trapped_header: [
                "1,CA-2012-1,31-07-2012,31-07-2012,Same Day,RH-1,Rick Hansen,Consumer,"
                "New York City,New York,United States,10024,US,East,TEC-1,Technology,"
                "Accessories,Plantronics CS510,2309.65",
                "2,IN-2013-2,05-02-2013,07-02-2013,Second Class,JR-1,Justin Ritter,Corporate,"
                "Wollongong,New South Wales,Australia,,APAC,Oceania,FUR-1,Furniture,"
                "Chairs,Novimex Armchair,3709.395",
                "3,IN-2013-3,17-10-2013,18-10-2013,First Class,CR-1,Craig Reiter,Consumer,"
                "Brisbane,Queensland,Australia,,APAC,Oceania,TEC-2,Technology,Phones,"
                "Nokia Smart Phone,5175.171",
            ],
            "Unnamed: 1": [None, None, None],
        }
    )
    payload = _xlsx_bytes(trapped)
    uploaded = Upload("Global_Superstore2.csv.xlsx", payload)

    assert Path(uploaded.name).suffix.lower() == ".xlsx"

    df = load_dataset(uploaded)
    assert uploaded.name == "Global_Superstore2.csv.xlsx", "no implicit rename or conversion"
    assert list(df.columns) == [
        "Row ID",
        "Order ID",
        "Order Date",
        "Ship Date",
        "Ship Mode",
        "Customer ID",
        "Customer Name",
        "Segment",
        "City",
        "State",
        "Country",
        "Postal Code",
        "Market",
        "Region",
        "Product ID",
        "Category",
        "Sub-Category",
        "Product Name",
        "Sales",
    ], "trapped CSV text is recovered into real columns"
    assert pd.api.types.is_numeric_dtype(df["Sales"])
    assert pd.api.types.is_numeric_dtype(df["Row ID"])
    assert pd.api.types.is_datetime64_any_dtype(df["Order Date"])
    assert pd.api.types.is_datetime64_any_dtype(df["Ship Date"])

    profile = profile_dataset(df)
    assert set(profile["numeric_columns"]) == {"Row ID", "Postal Code", "Sales"}
    assert profile["datetime_columns"] == ["Order Date", "Ship Date"]


def test_test8_persistence_keeps_the_original_extension(tmp_path: Path):
    """The stored object keeps the extension of the uploaded file.

    An explicit database is passed so this test never populates the shared
    ``persistence.database._default`` singleton, which would otherwise leak the
    default data/analysis_history.db into unrelated tests.
    """
    from persistence.database import Database
    from persistence.storage import LocalDatasetStore
    from services.persistence_service import PersistenceService

    database = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    store = LocalDatasetStore(storage_dir=tmp_path / "raw")
    service = PersistenceService(database=database, store=store, retention_days=0)

    csv_payload = b"a,b\n1,2\n"
    service.save_dataset("ds-csv", "Global_Superstore2.csv", csv_payload, file_type="csv")
    csv_stored = Path(store.path_to("ds-csv"))
    assert csv_stored.name == "dataset.csv"
    assert csv_stored.suffix == ".csv"
    assert csv_stored.read_bytes() == csv_payload

    xlsx_payload = _xlsx_bytes(pd.DataFrame({"a": [1], "b": [2]}))
    service.save_dataset(
        "ds-xlsx", "Global_Superstore2.csv.xlsx", xlsx_payload, file_type="xlsx"
    )
    xlsx_stored = Path(store.path_to("ds-xlsx"))
    assert xlsx_stored.name == "dataset.xlsx"
    assert xlsx_stored.suffix == ".xlsx"
    assert xlsx_stored.read_bytes() == xlsx_payload


# ============================================================================
# Test 9 — parse failures preserved, no rows dropped
# ============================================================================


def test_test9_dirty_values_do_not_make_rows_disappear():
    values = [str(value) for value in range(992)] + ["oops", "n/a"]
    frame = pd.DataFrame({"value": values})

    converted, report = infer_column_types(frame)

    assert len(converted) == len(frame), "no row may be dropped"
    assert converted["value"].notna().sum() == 992
    entry = report["converted"]["value"]
    assert entry["parse_failures"] == 2
    assert entry["parse_success_pct"] == 99.8
    assert entry["failed_values"] == ["oops", "n/a"], "the original failing text must be reported"


def test_test9_missing_values_are_still_missing_after_inference():
    frame = pd.DataFrame({"value": ["1", "2", None, "4", "5"]})
    converted, _ = infer_column_types(frame)

    assert len(converted) == 5
    assert converted["value"].isna().tolist() == [False, False, True, False, False]


def test_test9_inference_does_not_mutate_the_input_frame():
    frame = pd.DataFrame({"value": ["1,000.50", "$2,000.25", "3,000"]})
    original_dtypes = dict(frame.dtypes.astype(str))

    converted, _ = infer_column_types(frame)

    assert dict(frame.dtypes.astype(str)) == original_dtypes, "input frame must be untouched"
    assert pd.api.types.is_numeric_dtype(converted["value"])


def test_test9_profiler_does_not_mutate_the_input_frame():
    frame = pd.DataFrame({"value": ["1,000.50", "$2,000.25", "3,000"]})
    original_dtypes = dict(frame.dtypes.astype(str))

    profile_dataset(frame)

    assert dict(frame.dtypes.astype(str)) == original_dtypes


def test_test9_ai_context_carries_the_inference_report():
    from analyzer.loader import build_ai_context

    frame = pd.DataFrame({"value": [str(value) for value in range(992)] + ["oops", "n/a"]})
    profile = profile_dataset(frame)
    converted, _ = infer_column_types(frame)

    context = build_ai_context(converted, profile, {"issues": []}, {}, [])
    summary = context["type_inference"]

    assert summary["numeric_threshold"] == 0.95
    assert summary["datetime_threshold"] == 0.95
    assert summary["converted_count"] == 1
    assert summary["converted"][0]["column"] == "value"
    assert summary["converted"][0]["inferred_type"] == "numeric"
    assert summary["converted"][0]["parse_failures"] == 2
    assert summary["converted"][0]["parse_success_pct"] == 99.8
    assert summarize_inference_report(profile["type_inference"])["converted_count"] == 1


def test_test9_load_time_parse_failures_reach_the_profile():
    """A column converted by the loader must keep its failure count downstream."""
    # Plain strings, not pandas' default CSV NA tokens: "n/a" is already read as
    # NaN by the reader, so it would never reach inference as a failed value.
    values = [str(value) for value in range(992)] + ["oops", "not-a-number"]
    payload = ("value\n" + "\n".join(values) + "\n").encode("utf-8")

    df = load_dataset(Upload("dirty.csv", payload))
    profile = profile_dataset(df)

    entry = profile["type_inference"]["converted"]["value"]
    assert entry["parse_failures"] == 2, "the loader's parse failures must not be discarded"
    assert entry["failed_values"] == ["oops", "not-a-number"]

    from analyzer.loader import build_ai_context

    context = build_ai_context(df, profile, {"issues": []}, {}, [])
    assert context["type_inference"]["converted"][0]["parse_failures"] == 2


def test_test9_carried_report_is_dropped_after_a_manual_dtype_override():
    frame = pd.DataFrame({"value": ["1", "2", "3", "4"]})
    converted, _ = infer_column_types(frame)

    assert get_carried_inference_report(converted) is not None

    overridden = converted.copy()
    overridden["value"] = overridden["value"].astype(str)

    assert get_carried_inference_report(overridden) is None, "a stale report must not be trusted"
    assert get_carried_inference_report(pd.DataFrame({"value": ["1", "2", "3"]})) is None


# ============================================================================
# Test 10 — the six suspicious Global Superstore rows
# ============================================================================

# Rows of the real Global Superstore dataset whose trailing six fields
# (Sales, Quantity, Discount, Profit, Shipping Cost, Order Priority) are
# physically absent from the source records. Captured verbatim from
# Global_Superstore2 so the expectations are observed, not fabricated.
SUPERSTORE_SUSPECT_HEADER = (
    "Row ID,Order ID,Order Date,Ship Date,Ship Mode,Customer ID,Customer Name,Segment,"
    "City,State,Country,Postal Code,Market,Region,Product ID,Category,Sub-Category,"
    "Product Name,Sales,Quantity,Discount,Profit,Shipping Cost,Order Priority"
)
SUPERSTORE_SUSPECT_ROWS = [
    "31727,US-2013-123750,16-04-2013,22-04-2013,Standard Class,RB-19795,Ross Baird,"
    "Home Office,Gastonia,North Carolina,United States,28052,US,South,TEC-AC-10004659,"
    "Technology,Accessories,Imation Secure+ Hardware Encrypted USB 2.0 Flash Drive",
    "31728,US-2013-123750,16-04-2013,22-04-2013,Standard Class,RB-19795,Ross Baird,"
    "Home Office,Gastonia,North Carolina,United States,28052,US,South,TEC-AC-10004659,"
    "Technology,Accessories,Imation Secure+ Hardware Encrypted USB 2.0 Flash Drive",
    "31478,CA-2011-166191,05-12-2011,09-12-2011,Second Class,DK-13150,David Kendrick,"
    "Corporate,Decatur,Illinois,United States,62521,US,Central,TEC-AC-10004659,"
    "Technology,Accessories,Imation Secure+ Hardware Encrypted USB 2.0 Flash Drive",
    "32703,US-2011-118486,06-04-2011,08-04-2011,First Class,SD-20485,Shirley Daniels,"
    "Home Office,Philadelphia,Pennsylvania,United States,19143,US,East,TEC-AC-10004659,"
    "Technology,Accessories,Imation Secure+ Hardware Encrypted USB 2.0 Flash Drive",
    "33268,CA-2014-140242,07-05-2014,12-05-2014,Standard Class,ML-17755,Max Ludwig,"
    "Home Office,Chicago,Illinois,United States,60623,US,Central,TEC-AC-10004659,"
    "Technology,Accessories,Imation Secure+ Hardware Encrypted USB 2.0 Flash Drive",
    "33266,CA-2014-117485,24-09-2014,30-09-2014,Standard Class,BD-11320,Bill Donatelli,"
    "Consumer,Tulsa,Oklahoma,United States,74133,US,Central,TEC-AC-10004659,"
    "Technology,Accessories,Imation Secure+ Hardware Encrypted USB 2.0 Flash Drive",
]
SUPERSTORE_COMPLETE_ROW = (
    "32298,CA-2012-124891,31-07-2012,31-07-2012,Same Day,RH-19495,Rick Hansen,Consumer,"
    "New York City,New York,United States,10024,US,East,TEC-AC-10003033,Technology,"
    "Accessories,Plantronics CS510 Headset,2309.65,7,0,762.1845,933.57,Critical"
)
SUPERSTORE_SIX_COLUMNS = [
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
    "Shipping Cost",
    "Order Priority",
]


def _superstore_payload() -> bytes:
    lines = [SUPERSTORE_SUSPECT_HEADER, *SUPERSTORE_SUSPECT_ROWS, SUPERSTORE_COMPLETE_ROW]
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_test10_six_rows_are_preserved_and_reported_not_repaired():
    df = load_dataset(Upload("Global_Superstore2.csv", _superstore_payload()))

    assert len(df) == 7, "the six short rows must be preserved, not dropped"

    missing_mask = df[SUPERSTORE_SIX_COLUMNS].isna()
    assert int(missing_mask.all(axis=1).sum()) == 6, "all six columns are missing on the same rows"
    assert missing_mask.any(axis=1).equals(missing_mask.all(axis=1)), (
        "the six columns share exactly the same missing rows"
    )
    assert list(df.index[missing_mask.all(axis=1)]) == [0, 1, 2, 3, 4, 5]

    # The rest of each short row is intact: the records are truncated at the
    # source, not shifted, so the leading fields must still line up.
    assert list(df["Row ID"][:6]) == [31727, 31728, 31478, 32703, 33268, 33266]
    assert set(df["Category"][:6]) == {"Technology"}
    assert df["Postal Code"][0] == 28052


def test_test10_six_row_missingness_survives_numeric_inference():
    df = load_dataset(Upload("Global_Superstore2.csv", _superstore_payload()))
    profile = profile_dataset(df)

    assert set(profile["numeric_columns"]) == {
        "Row ID",
        "Postal Code",
        "Sales",
        "Quantity",
        "Discount",
        "Profit",
        "Shipping Cost",
    }
    assert profile["datetime_columns"] == ["Order Date", "Ship Date"]
    assert profile["missing_values"]["Sales"] == 6
    assert profile["missing_values"]["Order Priority"] == 6
    assert profile["missing_analysis"]["unexplained"]["Sales"]["missing_count"] == 6

    # The row that has real values is unaffected by the six short rows.
    assert df["Sales"].iloc[6] == pytest.approx(2309.65)


@pytest.mark.skipif(
    not Path(
        r"C:\Users\alyxz\Downloads\Global Superstore\Global_Superstore2.csv.xlsx"
    ).exists(),
    reason="real Global Superstore upload not present on this machine",
)
def test_test10_real_dataset_has_exactly_six_affected_rows():
    source = Path(
        r"C:\Users\alyxz\Downloads\Global Superstore\Global_Superstore2.csv.xlsx"
    )
    df = load_dataset(Upload(source.name, source.read_bytes()))

    assert df.shape == (51290, 24)

    missing_mask = df[SUPERSTORE_SIX_COLUMNS].isna()
    assert missing_mask.any(axis=1).equals(missing_mask.all(axis=1))
    assert list(df.index[missing_mask.all(axis=1)]) == [4946, 6562, 7595, 8140, 10901, 16340]

    profile = profile_dataset(df)
    assert set(profile["numeric_columns"]) == {
        "Row ID",
        "Postal Code",
        "Sales",
        "Quantity",
        "Discount",
        "Profit",
        "Shipping Cost",
    }
    assert profile["datetime_columns"] == ["Order Date", "Ship Date"]
    assert len(profile["categorical_columns"]) == 15