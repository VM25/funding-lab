"""Parsing and normalisation of each provider format, on synthetic fixtures."""

import io
import math
import zipfile
from datetime import date

import polars as pl
import pytest

from marginbound.data.normalize import (
    BILLS_SCHEMA,
    EQUITY_SCHEMA,
    GSW_SCHEMA,
    LAYOUTS,
    SOFR_SCHEMA,
    SourceFormatError,
    normalize,
    read_french_raw,
    read_gsw_raw,
    read_h15_raw,
    read_raw,
    read_sofr_raw,
    sofr_rate_types,
    to_numeric,
)
from marginbound.data.sources import DateWindow, SourceId

WINDOW = DateWindow(date(2024, 1, 1), date(2024, 1, 31))

GSW_CSV = (
    '"Note: synthetic preamble line."\n'
    "\n"
    "Series,Compounding Convention,Mnemonic(s)\n"
    "Zero-coupon yield,Continuously Compounded,SVENYXX\n"
    "\n"
    "Date,BETA0,SVENY01,SVENY02,SVENY03,SVENY05,SVENY07,SVENY10,SVENPY05\n"
    "2023-12-29,1.0,4.0000,4.1000,4.2000,4.3000,4.4000,4.5000,4.3500\n"
    "2024-01-02,1.0,4.0100,4.1100,4.2100,4.3100,4.4100,4.5100,4.3600\n"
    "2024-01-03,NA,NA,NA,NA,NA,NA,NA,NA\n"
    "2024-01-04,1.0,4.0200,4.1200,4.2200,4.3200,4.4200,4.5200,4.3700\n"
)

H15_CSV = (
    '"Series Description","3-month","6-month","5-year"\n'
    '"Unit:","Percent:_Per_Year","Percent:_Per_Year","Percent:_Per_Year"\n'
    '"Multiplier:","1","1","1"\n'
    '"Currency:","NA","NA","NA"\n'
    '"Unique Identifier: ","H15/H15/RIFLGFCM03_N.B","H15/H15/RIFLGFCM06_N.B",'
    '"H15/H15/RIFLGFCY05_N.B"\n'
    '"Time Period","RIFLGFCM03_N.B","RIFLGFCM06_N.B","RIFLGFCY05_N.B"\n'
    "2024-01-02,5.40,5.20,4.00\n"
    "2024-01-03,ND,ND,ND\n"
    "2024-01-04,4.00,4.00,4.10\n"
)

SOFR_CSV = (
    "Effective Date,Rate Type,Rate (%),1st Percentile (%),Volume ($Billions)\n"
    "01/04/2024,SOFR,5.32,5.28,1800\n"
    "01/03/2024,SOFR,5.31,5.27,1790\n"
    "01/02/2024,SOFR,5.40,5.30,1700\n"
    "\n"
)

FRENCH_CSV = (
    "Synthetic file header line.\n"
    "Second header line.\n"
    "\n"
    ",Mkt-RF,SMB,HML,RF\n"
    "20240102,   -0.50,    0.10,    0.20,    0.02\n"
    "20240103,    1.00,   -0.10,    0.00,    0.02\n"
    "20240104,  -99.99,    0.00,    0.00,    0.02\n"
    "\n"
    "Copyright synthetic\n"
)


def french_zip(text: str = FRENCH_CSV, name: str = "factors_daily.csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text)
    return buffer.getvalue()


def test_gsw_parses_and_normalises_to_decimal_zero_rates() -> None:
    raw = read_gsw_raw(GSW_CSV.encode())
    numeric = to_numeric(raw, LAYOUTS[SourceId.FED_GSW])
    assert numeric.height == 4
    frame = normalize(SourceId.FED_GSW, numeric, WINDOW)
    assert dict(frame.schema) == dict(GSW_SCHEMA)
    assert frame.get_column("date").to_list() == [date(2024, 1, 2), date(2024, 1, 4)]
    first = frame.row(0, named=True)
    assert first["y1"] == pytest.approx(0.0401, abs=1e-15)
    assert first["y10"] == pytest.approx(0.0451, abs=1e-15)
    assert first["par5"] == pytest.approx(0.0436, abs=1e-15)


def test_gsw_without_table_header_is_rejected() -> None:
    with pytest.raises(SourceFormatError):
        read_gsw_raw(b"no table here\n1,2,3\n")


def test_h15_parses_bills_and_converts_to_zero_rates() -> None:
    raw = read_h15_raw(H15_CSV.encode())
    frame = normalize(
        SourceId.FED_H15_BILLS, to_numeric(raw, LAYOUTS[SourceId.FED_H15_BILLS]), WINDOW
    )
    assert dict(frame.schema) == dict(BILLS_SCHEMA)
    assert frame.height == 2
    row = frame.row(1, named=True)
    assert row["m3"] == pytest.approx(0.04, abs=1e-15)
    assert row["z3m"] == pytest.approx(math.log(1 + 0.04 * 0.25) / 0.25, rel=1e-14)
    assert row["z6m"] == pytest.approx(math.log(1 + 0.04 * 0.5) / 0.5, rel=1e-14)
    assert row["cmt5"] == pytest.approx(0.041, abs=1e-15)


def test_h15_without_label_block_is_rejected() -> None:
    with pytest.raises(SourceFormatError):
        read_h15_raw(b'"Time Period","RIFLGFCM03_N.B"\n2024-01-02,5.0\n')


def test_sofr_parses_reverses_provider_order_and_converts_to_decimal() -> None:
    raw = read_sofr_raw(SOFR_CSV.encode())
    assert sofr_rate_types(raw) == ["SOFR"]
    frame = normalize(SourceId.NYFED_SOFR, to_numeric(raw, LAYOUTS[SourceId.NYFED_SOFR]), WINDOW)
    assert dict(frame.schema) == dict(SOFR_SCHEMA)
    assert frame.get_column("date").to_list() == [
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert frame.get_column("rate").to_list() == pytest.approx([0.054, 0.0531, 0.0532], abs=1e-15)


def test_french_zip_parses_total_market_log_return_and_keeps_missing_rows() -> None:
    raw = read_french_raw(french_zip())
    frame = normalize(
        SourceId.FRENCH_DAILY_FACTORS,
        to_numeric(raw, LAYOUTS[SourceId.FRENCH_DAILY_FACTORS]),
        WINDOW,
    )
    assert dict(frame.schema) == dict(EQUITY_SCHEMA)
    assert frame.height == 3
    returns = frame.get_column("mkt_log_return").to_list()
    assert returns[0] == pytest.approx(math.log(1 + (-0.50 + 0.02) / 100), rel=1e-14)
    assert returns[1] == pytest.approx(math.log(1 + (1.00 + 0.02) / 100), rel=1e-14)
    assert returns[2] is None


def test_french_archive_with_two_members_is_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", FRENCH_CSV)
        archive.writestr("b.csv", FRENCH_CSV)
    with pytest.raises(SourceFormatError):
        read_french_raw(buffer.getvalue())


def test_french_non_zip_payload_is_rejected() -> None:
    with pytest.raises(SourceFormatError):
        read_french_raw(FRENCH_CSV.encode())


def test_unrecognised_token_is_rejected_not_nulled() -> None:
    corrupted = GSW_CSV.replace("4.0200", "n/a")
    raw = read_gsw_raw(corrupted.encode())
    with pytest.raises(SourceFormatError, match="unrecognised"):
        to_numeric(raw, LAYOUTS[SourceId.FED_GSW])


def test_unparseable_date_is_rejected() -> None:
    raw = read_sofr_raw(SOFR_CSV.replace("01/03/2024", "2024-01-03").encode())
    with pytest.raises(SourceFormatError, match="unparseable dates"):
        to_numeric(raw, LAYOUTS[SourceId.NYFED_SOFR])


def test_missing_required_column_is_rejected() -> None:
    raw = read_raw(SourceId.FED_GSW, GSW_CSV.replace("SVENY07", "SVENX07").encode())
    assert "SVENY07" not in raw.columns
    with pytest.raises(SourceFormatError, match="missing columns"):
        to_numeric(raw, LAYOUTS[SourceId.FED_GSW])


def test_window_restriction_excludes_outside_dates() -> None:
    raw = read_gsw_raw(GSW_CSV.encode())
    numeric = to_numeric(raw, LAYOUTS[SourceId.FED_GSW])
    narrow = DateWindow(date(2024, 1, 3), date(2024, 1, 31))
    frame = normalize(SourceId.FED_GSW, numeric, narrow)
    assert frame.get_column("date").to_list() == [date(2024, 1, 4)]
    assert isinstance(frame, pl.DataFrame)
