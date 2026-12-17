"""Vista `extended` (L2e): casos con valor calculado a mano, nulos, signo, unión 1:1 y costo."""

import math
import re
from decimal import Decimal
from importlib.resources import files

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dc_views import EXTENDED_VERSION, load_extended
from test_dc_views_derived import EVENTS_SCHEMA, _table

D18 = pa.decimal128(18, 8)
D9 = pa.decimal128(9, 8)
BREAKEVEN_SCHEMA = pa.schema(
    [
        ("theta", D9),
        ("confirm_agg_trade_id", pa.int64()),
        ("be_reached", pa.bool_()),
        ("be_price", D18),
        ("be_time", pa.int64()),
        ("be_agg_trade_id", pa.int64()),
    ]
)
COST = "0.002"
NULLABLE = ["ceiling", "be_duration", "ceiling_duration", "be_excess"]
REL = 1e-12


def _pair(ident, reference, direction, extreme, cross, confirm="100"):
    """(evento, fila de breakeven). `extreme` y `cross` son (precio, tiempo); `cross` puede ser None."""
    event = {
        "reference_price": reference,
        "reference_time": 0,
        "reference_agg_trade_id": ident - 10,
        "confirm_price": confirm,
        "confirm_time": 1000,
        "confirm_agg_trade_id": ident,
        "extreme_price": extreme[0],
        "extreme_time": extreme[1],
        "extreme_agg_trade_id": ident + 5,
        "direction": direction,
        "theta": "0.01",
    }
    be = {
        "theta": "0.01",
        "confirm_agg_trade_id": ident,
        "be_reached": cross is not None,
        "be_price": cross[0] if cross else None,
        "be_time": cross[1] if cross else None,
        "be_agg_trade_id": ident + 3 if cross else None,
    }
    return event, be


# (nombre, evento, breakeven, net_osv, ceiling, be_duration, ceiling_duration, be_excess)
CASES = {
    "simple": (
        _pair(1, "99", 1, ("100.6", 4000), ("100.25", 3000)),
        (0.4 / 0.99, 0.4 / 0.99, 2000, 1000, 0.05 / 0.99),
    ),
    "no_llega": (
        _pair(2, "99", 1, ("100.19", 3000), None),
        (-0.01 / 0.99, None, None, None, None),
    ),
    "overshoot_vacio": (
        _pair(3, "99", 1, ("100", 1000), None),
        (-0.2 / 0.99, None, None, None, None),
    ),
    "extremo_en_el_nivel": (
        _pair(4, "99", 1, ("100.2", 2000), ("100.2", 2000)),
        (0.0, 0.0, 1000, 0, 0.0),
    ),
    "downturn": (
        _pair(5, "101", -1, ("99.0", 4000), ("99.8", 3000)),
        (0.8 / 1.01, 0.8 / 1.01, 2000, 1000, 0.0),
    ),
    "a_1e-8_del_nivel": (
        _pair(6, "99", 1, ("100.19999999", 2000), None),
        (None, None, None, None, None),  # solo el signo: -1e-8 / 0.99
    ),
}


def _tables(pairs):
    events = _table(EVENTS_SCHEMA, [e for e, _ in pairs])
    breakeven = _table(BREAKEVEN_SCHEMA, [b for _, b in pairs])
    return events, breakeven


def _view(pairs, cost=COST):
    events, breakeven = _tables(pairs)
    con = duckdb.connect()
    assert load_extended(con, events, breakeven, cost) == EXTENDED_VERSION
    return con


def _row(con, ident):
    cursor = con.execute(
        "SELECT * FROM extended WHERE confirm_agg_trade_id = ?", [ident]
    )
    names = [d[0] for d in cursor.description]
    return dict(zip(names, cursor.fetchone(), strict=True))


def _close(actual, expected):
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected, rel=REL, abs=1e-15)


@pytest.mark.parametrize("name", CASES)
def test_hand_computed_cases(name):
    (event, be), expected = CASES[name]
    con = _view([(event, be)])
    row = _row(con, event["confirm_agg_trade_id"])
    net_osv, ceiling, be_duration, ceiling_duration, be_excess = expected
    if net_osv is None:  # 100.19999999 contra el nivel 100.2: -1e-8 / (99 * 0.01)
        assert row["net_osv"] == pytest.approx(-1e-8 / 0.99, rel=1e-9)
    else:
        _close(row["net_osv"], net_osv)
    _close(row["ceiling"], ceiling)
    assert row["be_duration"] == be_duration
    assert row["ceiling_duration"] == ceiling_duration
    _close(row["be_excess"], be_excess)
    assert row["be_reached"] is be["be_reached"]
    assert row["cost"] == Decimal(COST)


def test_be_level_by_direction():
    con = _view([CASES["simple"][0], CASES["downturn"][0]])
    assert _row(con, 1)["be_level"] == Decimal("100.2")
    assert _row(con, 5)["be_level"] == Decimal("99.8")


@pytest.mark.parametrize(
    ("extreme", "reached"), [("65562.97409629", False), ("65562.97409630", True)]
)
def test_eight_decimal_edge(extreme, reached):
    confirm = "65432.10987654"  # nivel: 65562.97409629308
    cross = (extreme, 3000) if reached else None
    pair = _pair(7, "65000", 1, (extreme, 3000), cross, confirm=confirm)
    row = _row(_view([pair]), 7)
    assert row["be_level"] == Decimal("65562.97409629308")
    assert row["be_reached"] is reached
    assert (row["net_osv"] >= 0) is reached
    assert (row["net_osv"] > 0) is reached


def test_sign_invariant_and_null_rule_over_all_cases():
    pairs = [pair for pair, _ in CASES.values()]
    con = _view(pairs)
    rows = con.execute(
        "SELECT be_reached, net_osv, ceiling, be_duration, ceiling_duration, be_excess "
        "FROM extended"
    ).fetchall()
    assert len(rows) == len(pairs)
    for reached, net_osv, *nullable in rows:
        assert (net_osv >= 0) == reached
        assert all((value is not None) == reached for value in nullable)
        for value in (net_osv, *nullable):
            assert value is None or (
                isinstance(value, int) or math.isfinite(value)
            )  # ni NaN ni infinitos


def test_same_rows_as_events_and_keys_first():
    pairs = [pair for pair, _ in CASES.values()]
    con = _view(pairs)
    keys = con.execute(
        "SELECT theta, confirm_agg_trade_id FROM extended ORDER BY 2"
    ).fetchall()
    assert keys == [
        (Decimal("0.01000000"), p[0]["confirm_agg_trade_id"]) for p in pairs
    ]
    names = [r[0] for r in con.execute("DESCRIBE extended").fetchall()]
    assert names[:2] == ["theta", "confirm_agg_trade_id"]


def test_event_without_breakeven_row_is_an_error():
    pairs = [CASES["simple"][0], CASES["no_llega"][0]]
    events = _table(EVENTS_SCHEMA, [e for e, _ in pairs])
    breakeven = _table(BREAKEVEN_SCHEMA, [pairs[0][1]])  # falta el evento 2
    con = duckdb.connect()
    load_extended(con, events, breakeven, COST)
    with pytest.raises(duckdb.Error, match="confirm_agg_trade_id=2"):
        con.execute("SELECT * FROM extended").fetchall()


def test_cost_is_required_with_tables():
    events, breakeven = _tables([CASES["simple"][0]])
    with pytest.raises(ValueError, match="obligatorio"):
        load_extended(duckdb.connect(), events, breakeven)


@pytest.mark.parametrize("bad", ["0", "1", "-0.1", "0.123456789", "abc"])
def test_cost_is_validated(bad):
    events, breakeven = _tables([CASES["simple"][0]])
    with pytest.raises(ValueError, match="cost"):
        load_extended(duckdb.connect(), events, breakeven, bad)


def test_cost_changes_the_level():
    pair = CASES["simple"][0]
    assert _row(_view([pair], "0.001"), 1)["be_level"] == Decimal("100.1")
    assert _row(_view([pair], Decimal("0.01")), 1)["net_osv"] == pytest.approx(
        (0.6 - 1.0) / 0.99
    )


def _write(path, table, cost):
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = table.schema.with_metadata(
        {} if cost is None else {"state_version": "1.0.0", "cost": cost}
    )
    pq.write_table(table.cast(schema), path)
    return path


def test_cost_from_file_metadata(tmp_path):
    pairs = [CASES["simple"][0], CASES["no_llega"][0]]
    events, breakeven = _tables(pairs)
    e = _write(tmp_path / "events.parquet", events, None)
    b = _write(tmp_path / "breakeven.parquet", breakeven, "0.00200000")
    con = duckdb.connect()
    assert load_extended(con, e, b) == EXTENDED_VERSION
    assert _row(con, 1)["cost"] == Decimal(COST)
    assert _row(con, 1)["be_level"] == Decimal("100.2")
    # También como `str` y con el cost explícito igual al de los archivos.
    load_extended(con, str(e), str(b), "0.002")
    with pytest.raises(ValueError, match="no es el de los archivos"):
        load_extended(con, e, b, "0.003")


ASSET = "provider=binance/market=spot/asset=BTCUSDT"
THETA = "theta=0.01000000"


def _root(tmp_path, costs):
    """L2e con la ruta real `asset=/cost=<c>/theta=`; `costs` es `{(directorio cost, mes): metadato}`."""
    pairs = [CASES["simple"][0], CASES["no_llega"][0]]
    events, breakeven = _tables(pairs)
    for (cost_dir, month), cost in costs.items():
        _write(
            tmp_path
            / "l2e"
            / ASSET
            / f"cost={cost_dir}"
            / THETA
            / f"year=2026/month={month}/breakeven.parquet",
            breakeven,
            cost,
        )
    _write(
        tmp_path / "l2" / ASSET / THETA / "year=2026/month=09/events.parquet",
        events,
        None,
    )
    return tmp_path / "l2", tmp_path / "l2e"


def test_cost_from_a_root_with_equal_values(tmp_path):
    costs = {("0.00200000", "09"): "0.00200000", ("0.00200000", "10"): "0.002"}
    events, root = _root(tmp_path, costs)
    con = duckdb.connect()
    # La raíz de activo y la del directorio `cost=<c>` dan lo mismo.
    for source in (root / ASSET, root / ASSET / "cost=0.00200000"):
        load_extended(con, events, source)
        assert _row(con, 1)["cost"] == Decimal(COST)


def test_two_files_with_different_cost_fail(tmp_path):
    costs = {("0.00200000", "09"): "0.00200000", ("0.00200000", "10"): "0.00300000"}
    events, root = _root(tmp_path, costs)
    with pytest.raises(ValueError, match="cost distinto"):
        load_extended(duckdb.connect(), events, root / ASSET)


def test_two_cost_directories_under_one_root_fail(tmp_path):
    costs = {("0.00200000", "09"): "0.00200000", ("0.00300000", "09"): "0.00300000"}
    events, root = _root(tmp_path, costs)
    with pytest.raises(ValueError, match="cost distinto"):
        load_extended(duckdb.connect(), events, root / ASSET)
    # Con la raíz de un solo `cost=<c>` carga.
    con = duckdb.connect()
    load_extended(con, events, root / ASSET / "cost=0.00300000")
    assert _row(con, 1)["cost"] == Decimal("0.003")


def test_file_without_cost_metadata_fails(tmp_path):
    events, root = _root(tmp_path, {("0.00200000", "09"): None})
    with pytest.raises(ValueError, match="metadato `cost`"):
        load_extended(duckdb.connect(), events, root)


def test_sql_first_line_names_the_version():
    sql = files("dc_views").joinpath("extended.sql").read_text(encoding="utf-8")
    assert re.match(rf"-- extended_version: {re.escape(EXTENDED_VERSION)}\n", sql)
