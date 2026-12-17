import re
from pathlib import Path

import duckdb
from dc_views import (
    COMPARE_VERSION,
    DERIVED_VERSION,
    EXTENDED_VERSION,
    load_derived,
    load_extended,
)
from test_dc_views_derived import EVENTS_SCHEMA, ROWS, SUMMARIES_SCHEMA, _table
from test_dc_views_extended import CASES, _tables

DOC = Path(__file__).parents[3] / "docs" / "data-contracts.md"


def _section() -> str:
    section = DOC.read_text(encoding="utf-8").split("## Salida Parquet de L3")[1]
    return section.split("\n## ")[0].split("### Vista `derived`")[1].split("\n### ")[0]


def test_derived_doc_matches_view():
    rows = re.findall(r"^\| `(\w+)` \| ([^|]+?) \|", _section(), flags=re.MULTILINE)
    con = duckdb.connect()
    load_derived(
        con,
        _table(SUMMARIES_SCHEMA, [s for s, _ in ROWS.values()]),
        _table(EVENTS_SCHEMA, [e for _, e in ROWS.values()]),
    )
    described = con.execute("DESCRIBE derived").fetchall()
    assert rows == [(name, dtype) for name, dtype, *_ in described]
    assert len(rows) == 25


def test_derived_doc_names_the_version():
    assert f"(hoy `{DERIVED_VERSION}`)" in _section()


def test_compare_doc_names_the_version():
    section = DOC.read_text(encoding="utf-8").split("### Vista `compare`")[1]
    assert f"(hoy `{COMPARE_VERSION}`)" in section.split("\n### ")[0].split("\n## ")[0]


def _extended_section() -> str:
    section = DOC.read_text(encoding="utf-8").split("## Salida Parquet de L3")[1]
    section = section.split("\n## ")[0].split("### Vista `extended`")[1]
    return section.split("\n### ")[0]


def test_extended_doc_matches_view():
    rows = re.findall(
        r"^\| `(\w+)` \| ([^|]+?) \|", _extended_section(), flags=re.MULTILINE
    )
    con = _extended_view()
    described = con.execute("DESCRIBE extended").fetchall()
    assert rows == [(name, dtype) for name, dtype, *_ in described]
    assert len(rows) == 10


def test_extended_doc_names_the_version():
    assert f"(hoy `{EXTENDED_VERSION}`)" in _extended_section()


def test_extended_doc_has_the_hand_cases():
    # Las seis filas de «Casos a mano» salen de CASES: un caso nuevo exige documentarlo.
    table = _extended_section().split("**Casos a mano**")[1]
    assert len(
        re.findall(r"^\| [A-Z][^|]+ \| \d+ \|", table, flags=re.MULTILINE)
    ) == len(CASES)


def _extended_view():
    con = duckdb.connect()
    events, breakeven = _tables([pair for pair, _ in CASES.values()])
    load_extended(con, events, breakeven, "0.002")
    return con
