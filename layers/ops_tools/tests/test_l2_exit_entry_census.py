"""`l2_exit_entry_census.py` contra un lago local de L2 hecho a mano (ITSC-445).

Cada número esperado se calculó antes, a mano, sin pasar por el script. Con θ = 0,01, cuatro eventos
seguidos del mismo θ (referencia R, confirmación C, extremo E y dirección d):

  1. 99, 100, 100,6, +1; c_span 5 s. Tramos (excess, c_span, prev_osv) = 2, 7, 26.
     ga = 0,6; follow = (99,5 − 100)/1 = −0,5; b1 = 1,1/1,006; b2 = 1,6/1,006.
  2. 100,6, 99,5, 99,0, −1; c_span 0. Tramos 4, 0, 14.
     ga = 0,5/0,995; follow = −0,5/0,995; b1 = 1/0,99; b2 = 4/0,99.
  3. 99,0, 100,0, 103,0, +1; c_span 3.600 s. Tramos 2, 18, 12. ga = 3; follow = 1,9; b1 = b2 = 1,1/1,03.
  4. 103,0, 101,9, 101,9, −1; c_span 0,5 s. Tramos 4, 4, 21. Sin overshoot y sin siguiente: ga = 0.
Reglas (a y b; «no» = no se alcanza y no hay operación):
  k = 0,5: 1: a = 0,5, b = 1/1,005. 2: a = 0,5, b = (100 − 99,0025)/0,990025.
           3: a = 0,5, b = −1,4/1,005.
  k = 1:   1: a = −0,5, no. 2: a = −0,5/0,995, no. 3: a = 1, b = −0,9/1,01.
  k = 2:   1: a = −0,5, no. 2: a = −0,5/0,995, no. 3: a = 2, b = 0,1/1,02.
"""

import importlib.util
import json
import random
import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).parents[3]
SCRIPTS = ROOT / "layers/ops_tools/scripts"

SERIES = "provider=binance/market=spot/asset=BTCUSDT"
CENSUS = "l2/provider=binance/market=spot/asset=BTCUSDT/exit-entry-census"
THETA = "0.01000000"
EVENT_TYPES = (
    ("reference_price", pa.decimal128(18, 8)),
    ("confirm_price", pa.decimal128(18, 8)),
    ("extreme_price", pa.decimal128(18, 8)),
    ("reference_time", pa.int64()),
    ("confirm_time", pa.int64()),
    ("confirm_agg_trade_id", pa.int64()),
    ("extreme_agg_trade_id", pa.int64()),
    ("direction", pa.int8()),
)
LAST_LINE = re.compile(
    r"exit-entry census: thetas=(?P<thetas>\d+) archivos=(?P<archivos>\d+) "
    r"faltantes=(?P<faltantes>\d+) eventos=(?P<eventos>\d+) pared_s=\d+\.\d$"
)
S = 1_000_000


def load(name: str = "l2_exit_entry_census"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def us(y, mo, d, h=0, mi=0, s=0) -> int:
    return int(datetime(y, mo, d, h, mi, s, tzinfo=UTC).timestamp()) * S


def event(ref, conf, ext, direction, key, span_us=0, confirm=None, extreme_key=None):
    """Un evento. `extreme_key` por defecto es `key + 1` (con overshoot); `span_us` = c_span."""
    when = us(2021, 3, 3) if confirm is None else confirm
    return (
        Decimal(ref),
        Decimal(conf),
        Decimal(ext),
        when - span_us,
        when,
        key,
        key + 1 if extreme_key is None else extreme_key,
        direction,
    )


def hand_events(first_key=10, confirm=None) -> list[tuple]:
    return [
        event("99", "100", "100.6", 1, first_key, 5 * S, confirm),
        event("100.6", "99.5", "99.0", -1, first_key + 10, 0, confirm),
        event("99.0", "100.0", "103.0", 1, first_key + 20, 3600 * S, confirm),
        event(
            "103.0", "101.9", "101.9", -1, first_key + 30, S // 2, confirm,
            extreme_key=first_key + 30,
        ),
    ]  # fmt: skip


def partition(root: Path, theta: str, month: str) -> Path:
    year, number = month.split("-")
    path = root / SERIES / f"theta={theta}/year={year}/month={number}/events.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_events(
    root: Path, month: str, events: list[tuple], theta: str = THETA, row_group_size=2
):
    columns = list(zip(*events, strict=True)) if events else [[]] * len(EVENT_TYPES)
    table = pa.table(
        {
            name: pa.array(list(values), kind)
            for (name, kind), values in zip(EVENT_TYPES, columns, strict=True)
        }
    )
    pq.write_table(table, partition(root, theta, month), row_group_size=row_group_size)


def write_catalog(root: Path, thetas=(THETA,)) -> None:
    numbers = [int(float(t) * 10**8 + 0.5) for t in thetas]
    (root / "thetas.yaml").write_text(
        "scale: 100000000\nthetas:\n" + "".join(f"  - {n}\n" for n in numbers)
    )


@pytest.fixture(autouse=True)
def no_ops_env(monkeypatch):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    monkeypatch.delenv("IMAGE_VERSION", raising=False)


@pytest.fixture
def lake(tmp_path):
    write_catalog(tmp_path)
    return tmp_path


def args(lake: Path, *extra: str) -> list[str]:
    return [
        "--catalog",
        str(lake / "thetas.yaml"),
        "--events-root",
        str(lake / "l2"),
        "--analysis-root",
        str(lake / "analysis"),
        *extra,
    ]


def census(lake: Path, capsys, *extra: str, module=None) -> tuple[int, str]:
    code = (module or load()).main(args(lake, *extra))
    return code, capsys.readouterr().out


def out_dir(lake: Path, sample: str) -> Path:
    return lake / "analysis" / CENSUS / sample


def table(lake: Path, name: str, sample: str) -> list[dict]:
    return pq.read_table(out_dir(lake, sample) / f"{name}.parquet").to_pylist()


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def cell(rows: list[dict], var: int, bin_: int, direction=None, year=None) -> dict:
    found = [
        r
        for r in rows
        if r["var"] == var
        and r["bin"] == bin_
        and (direction is None or r["direction"] == direction)
        and (year is None or r["year"] == year)
    ]
    assert len(found) == 1, (var, bin_, found)
    return found[0]


# Por evento: tramo de c_span, y los valores a mano (ga, follow, b1, b2), o None sin siguiente.
HAND = {
    1: {
        "bins": (2, 7, 26),
        "osv": 0.6 / 0.99,
        "values": (0.6, -0.5, 1.1 / 1.006, 1.6 / 1.006),
        "k05": (1, 0.5, 1 / 1.005),
        "k1": (0, -0.5, 0.0),
        "k2": (0, -0.5, 0.0),
    },
    2: {
        "bins": (4, 0, 14),
        "osv": 0.5 / 1.006,
        "values": (0.5 / 0.995, -0.5 / 0.995, 1 / 0.99, 4 / 0.99),
        "k05": (1, 0.5, (100 - 99.0025) / 0.990025),
        "k1": (0, -0.5 / 0.995, 0.0),
        "k2": (0, -0.5 / 0.995, 0.0),
    },
    3: {
        "bins": (2, 18, 12),
        "osv": 3 / 0.99,
        "values": (3.0, 1.9, 1.1 / 1.03, 1.1 / 1.03),
        "k05": (1, 0.5, -1.4 / 1.005),
        "k1": (1, 1.0, -0.9 / 1.01),
        "k2": (1, 2.0, 0.1 / 1.02),
    },
}
HAND_DIRECTION = {1: 1, 2: -1, 3: 1, 4: -1}


def run_hand(lake, capsys):
    write_events(lake / "l2", "2021-03", hand_events())
    code, text = census(lake, capsys)
    assert code == 0, text
    return table(lake, "groups", "2021-03_2021-03")


@pytest.mark.parametrize("number", [1, 2, 3])
def test_each_hand_event_gets_its_bins_and_its_results(lake, capsys, number):
    rows = run_hand(lake, capsys)
    want = HAND[number]
    direction = HAND_DIRECTION[number]
    excess, span, prev = want["bins"]
    # Cada evento cae en un tramo propio de c_span: su celda tiene solo a él.
    row = cell(rows, 2, span, direction)
    assert (row["events"], row["no_os"], row["with_next"]) == (1, 0, 1)
    assert cell(rows, 1, excess, direction)["events"] >= 1
    assert cell(rows, 3, prev, direction)["events"] == 1
    ga, follow, b1, b2 = want["values"]
    for name, value in (("ga", ga), ("follow", follow), ("b1", b1), ("b2", b2)):
        assert row[f"{name}_sum"] == pytest.approx(value, abs=1e-12)
        assert row[f"{name}_sq_sum"] == pytest.approx(value * value, abs=1e-12)
    assert row["osv_sum"] == pytest.approx(want["osv"], abs=1e-12)
    for k in ("k05", "k1", "k2"):
        fill, a, b = want[k]
        assert row[f"fill_{k}"] == fill
        assert row[f"a_{k}_sum"] == pytest.approx(a, abs=1e-12)
        assert row[f"a_{k}_sq_sum"] == pytest.approx(a * a, abs=1e-12)
        assert row[f"b_{k}_sum"] == pytest.approx(b, abs=1e-12)
        assert row[f"b_{k}_sq_sum"] == pytest.approx(b * b, abs=1e-12)


def test_the_last_event_has_no_next_and_no_overshoot(lake, capsys):
    rows = run_hand(lake, capsys)
    row = cell(rows, 2, 4, -1)  # evento 4: c_span 0,5 s → tramo 4
    assert (row["events"], row["no_os"], row["with_next"]) == (1, 1, 0)
    assert cell(rows, 1, 4, -1)["events"] == 2  # los eventos 2 y 4
    assert cell(rows, 3, 21, -1)["events"] == 1
    zeros = [
        "osv_sum", "osv_sq_sum", "ga_sum", "ga_sq_sum", "follow_sum", "follow_sq_sum",
        "b1_sum", "b1_sq_sum", "b2_sum", "b2_sq_sum", "fill_k05", "a_k05_sum",
        "b_k05_sum", "fill_k1", "a_k1_sum", "b_k1_sum", "fill_k2", "a_k2_sum", "b_k2_sum",
    ]  # fmt: skip
    assert all(row[name] == 0 for name in zeros)


def test_the_four_hand_events_add_up_in_the_total(lake, capsys):
    rows = run_hand(lake, capsys)
    up, down = cell(rows, 0, 0, 1), cell(rows, 0, 0, -1)
    assert (up["events"], up["no_os"], up["with_next"]) == (2, 0, 2)
    assert (down["events"], down["no_os"], down["with_next"]) == (2, 1, 1)
    assert up["ga_sum"] == pytest.approx(0.6 + 3.0)
    assert down["ga_sum"] == pytest.approx(0.5 / 0.995)
    assert up["follow_sum"] == pytest.approx(-0.5 + 1.9)
    assert (up["fill_k05"], up["fill_k1"], up["fill_k2"]) == (2, 1, 1)
    assert (down["fill_k05"], down["fill_k1"], down["fill_k2"]) == (1, 0, 0)
    # Una fila por (θ, año, dirección, var, tramo) con eventos: 2 totales + 3 variables.
    assert all(r["events"] > 0 for r in rows)
    keys = [(r["theta"], r["year"], r["direction"], r["var"], r["bin"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert {r["year"] for r in rows} == {2021}
    files = table(lake, "files", "2021-03_2021-03")
    assert files == [
        {
            "theta": THETA,
            "year": 2021,
            "month": 3,
            "events": 4,
            "no_os": 1,
            "chain_pairs": 3,
        }
    ]


def test_the_year_and_direction_come_from_the_event_not_the_file(lake, capsys):
    # Un evento del archivo de 2021-03 que confirma en 2020-12 cuenta en 2020 (ADR-L2-06).
    events = [
        event("99", "100", "100.6", 1, 10, 0, confirm=us(2020, 12, 31, 23, 59, 59)),
        event("100.6", "99.5", "99.0", -1, 20, 0, confirm=us(2021, 1, 1)),
    ]
    write_events(lake / "l2", "2021-03", events)
    code, _ = census(lake, capsys)
    rows = table(lake, "groups", "2021-03_2021-03")
    assert code == 0
    assert cell(rows, 0, 0, 1, 2020)["events"] == 1
    assert cell(rows, 0, 0, -1, 2021)["events"] == 1
    assert [r["year"] for r in table(lake, "files", "2021-03_2021-03")] == [2021]


@pytest.mark.parametrize(
    ("span_us", "bin_"),
    [
        (0, 0), (999, 1), (1_000, 2), (9_999, 2), (10_000, 3), (S, 5), (5 * S, 7),
        (3600 * S, 18), (7776000 * S - 1, 29), (7776000 * S, 30),
    ],
)  # fmt: skip
def test_the_c_span_bins_use_the_29_edges_of_the_l2_census(lake, capsys, span_us, bin_):
    write_events(lake / "l2", "2021-03", [event("99", "100", "100.6", 1, 10, span_us)])
    census(lake, capsys)
    rows = table(lake, "groups", "2021-03_2021-03")
    assert cell(rows, 2, bin_)["events"] == 1


def test_excess_edges_are_decided_exactly_at_the_edge(lake, capsys):
    # |C − R| = 0,99099 → excess = 0,001 exacto: tramo 1. 8 decimales: 99 + 0,99099 = 99,99099.
    write_events(
        lake / "l2",
        "2021-03",
        [
            event("99", "99.99099", "101", 1, 10),  # justo en 0,001 → tramo 1
            event("99", "99.99098999", "101", 1, 20),  # 10⁻⁸ bajo el borde → tramo 0
            event(
                "99", "100.9801", "102", 1, 30
            ),  # |C − R| = 1,9801 → excess 1,0001 → tramo 8
        ],
    )
    census(lake, capsys)
    rows = table(lake, "groups", "2021-03_2021-03")
    assert {r["bin"]: r["events"] for r in rows if r["var"] == 1} == {0: 1, 1: 1, 8: 1}


def test_prev_osv_bins_zero_no_previous_and_exact_edges(lake, capsys):
    events = [
        event("100", "101", "101", 1, 10, extreme_key=10),  # sin overshoot
        event("100", "99", "98.5", -1, 20),  # prev: sin overshoot → 0; osv 0,5 justo
        event("100", "101", "101.49999999", 1, 30),  # prev: osv 1,5/1 → ver abajo
        event("100", "99", "99.5", -1, 40),
    ]
    write_events(lake / "l2", "2021-03", events)
    census(lake, capsys)
    rows = table(lake, "groups", "2021-03_2021-03")
    assert {r["bin"] for r in rows if r["var"] == 3} == {26, 0, 12 + 1, 11 + 1}
    # evento 2: osv = 0,5 exacto → su tramo es 12 → el 3 lo ve como 13; el 3: 0,49999999 → 11 → 12
    by_dir = {(r["direction"], r["bin"]): r["events"] for r in rows if r["var"] == 3}
    assert by_dir == {(1, 26): 1, (-1, 0): 1, (1, 13): 1, (-1, 12): 1}


def test_the_bin_edges_match_the_sibling_scripts():
    ours = load()
    assert ours.OSV_EDGES == load("l3_overshoot_census").EDGES
    assert ours.SPAN_EDGES_S == load("l2_event_census").EDGES_S
    assert len(ours.SPAN_EDGES_S) == 29 and len(ours.OSV_EDGES) == 24
    assert ours.NO_PREVIOUS_BIN == 26
    assert ours.EXCESS_EDGES == [
        "0.001",
        "0.01",
        "0.02",
        "0.05",
        "0.1",
        "0.25",
        "0.5",
        "1",
    ]


def random_chain(count: int, seed: int = 7, first_key: int = 100) -> list[tuple]:
    """Una serie que alterna dirección, con el extremo del lado del evento y algunos sin overshoot."""
    rng = random.Random(seed)
    events, price, key = [], Decimal(100), first_key
    for i in range(count):
        d = 1 if i % 2 == 0 else -1
        ref = price
        conf = ref + d * Decimal(rng.randint(100, 150)) / 100
        reach = Decimal(rng.randint(0, 300)) / 100 if rng.random() > 0.2 else Decimal(0)
        ext = conf + d * reach
        price = ext
        events.append(
            event(
                str(ref), str(conf), str(ext), d, key, rng.randint(0, 10) * S,
                confirm=us(2021, 3, 3) + i * S,
                extreme_key=key if reach == 0 else key + 1,
            )
        )  # fmt: skip
        key += 5
    return events


def frames(events: list[tuple]):
    module = load()
    names = [n for n, _ in EVENT_TYPES]
    table_ = pa.table(
        {
            n: pa.array([e[i] for e in events], kind)
            for i, (n, kind) in enumerate(EVENT_TYPES)
        }
    )
    assert table_.column_names == names
    return module, table_


def test_with_k_zero_b_is_exactly_minus_follow():
    module, events = frames(random_chain(400))
    params = module.Params(Decimal("0.01"), (Decimal(0),))
    cur, nxt = events.slice(0, len(events) - 1), events.slice(1)
    prev = pa.array([0] * len(cur), pa.int16())
    values = module.row_values(cur, nxt, prev, params)
    follow, b0, fill = (values[n].to_pylist() for n in ("follow", "b_k0", "fill_k0"))
    assert len(follow) == 399 and all(f == 1 for f in fill)
    assert any(x != 0 for x in follow)
    assert all(b == -f for b, f in zip(b0, follow, strict=True))
    # Y con k = 0, a_k0 = 0 (siempre se alcanza): el nivel es la propia confirmación.
    assert all(a == 0 for a in values["a_k0"].to_pylist())


def test_the_k_zero_identity_holds_in_the_tables_of_a_run(lake, capsys, monkeypatch):
    write_events(lake / "l2", "2021-03", random_chain(60))
    module = load()
    monkeypatch.setattr(module, "KS", (Decimal(0),))
    code, _ = census(lake, capsys, module=module)
    assert code == 0
    for row in table(lake, "groups", "2021-03_2021-03"):
        assert row["b_k0_sum"] == -row["follow_sum"]
        assert row["b_k0_sq_sum"] == row["follow_sq_sum"]
        assert row["fill_k0"] == row["with_next"]


def comparable(rows: list[dict]) -> list[tuple]:
    return [
        tuple(pytest.approx(v, rel=1e-12, abs=1e-12) if isinstance(v, float) else v
              for v in r.values())
        for r in rows
    ]  # fmt: skip


def test_the_same_chain_split_in_two_files_and_row_groups_gives_the_same_tables(
    tmp_path, capsys
):
    chain = random_chain(23)
    whole = tmp_path / "whole"
    whole.mkdir()
    write_catalog(whole)
    write_events(whole / "l2", "2021-03", chain, row_group_size=100)
    split = tmp_path / "split"
    split.mkdir()
    write_catalog(split)
    # Dos archivos de meses distintos, y cada uno en row groups de 3 y de 2.
    write_events(split / "l2", "2021-03", chain[:11], row_group_size=3)
    write_events(split / "l2", "2021-04", chain[11:], row_group_size=2)
    other = tmp_path / "other"
    other.mkdir()
    write_catalog(other)
    write_events(other / "l2", "2021-03", chain, row_group_size=1)
    assert census(whole, capsys, "--sample", "x")[0] == 0
    assert census(split, capsys, "--sample", "x")[0] == 0
    assert census(other, capsys, "--sample", "x")[0] == 0
    groups = table(whole, "groups", "x")
    assert groups
    assert comparable(table(split, "groups", "x")) == comparable(groups)
    assert comparable(table(other, "groups", "x")) == comparable(groups)
    files = table(split, "files", "x")
    assert [(f["month"], f["events"], f["chain_pairs"]) for f in files] == [
        (3, 11, 10),
        (4, 12, 12),
    ]
    assert table(whole, "files", "x")[0]["chain_pairs"] == 22


def test_a_missing_month_breaks_the_chain_in_both_directions(lake, capsys):
    chain = random_chain(9)
    write_events(lake / "l2", "2021-03", chain[:4])
    write_events(lake / "l2", "2021-05", chain[4:])
    code, text = census(lake, capsys)
    assert code == 0 and last_line(text)["faltantes"] == "1"
    rows = table(lake, "groups", "2021-03_2021-05")
    total = [r for r in rows if r["var"] == 0]
    assert sum(r["events"] for r in total) == 9
    assert sum(r["with_next"] for r in total) == 3 + 4  # sin el par de la frontera
    # El primer evento tras el hueco no tiene anterior: tramo 26 de prev_osv.
    assert sum(r["events"] for r in rows if r["var"] == 3 and r["bin"] == 26) == 2
    assert [f["chain_pairs"] for f in table(lake, "files", "2021-03_2021-05")] == [3, 4]
    meta = json.loads((out_dir(lake, "2021-03_2021-05") / "meta.json").read_text())
    assert meta["missing_files"] == [
        {"theta": THETA, "month": "2021-04", "reason": "sin events.parquet"}
    ]


def test_an_empty_month_does_not_break_the_chain(lake, capsys):
    chain = random_chain(6)
    write_events(lake / "l2", "2021-03", chain[:3])
    write_events(lake / "l2", "2021-04", [])
    write_events(lake / "l2", "2021-05", chain[3:])
    code, _ = census(lake, capsys)
    assert code == 0
    files = table(lake, "files", "2021-03_2021-05")
    assert [(f["month"], f["events"], f["chain_pairs"]) for f in files] == [
        (3, 3, 2),
        (4, 0, 0),
        (5, 3, 3),
    ]


def test_a_bad_file_is_missing_leaves_no_rows_and_cuts_the_chain(lake, capsys):
    chain = random_chain(9)
    write_events(lake / "l2", "2021-03", chain[:3])
    bad = [*chain[3:6]]
    bad[2] = bad[2][:7] + (0,)  # dirección 0
    write_events(lake / "l2", "2021-04", bad)
    write_events(lake / "l2", "2021-05", chain[6:])
    code, text = census(lake, capsys)
    assert code == 0 and "FALLO θ=0.01000000 2021-04" in text
    assert last_line(text)["faltantes"] == "1"
    rows = table(lake, "groups", "2021-03_2021-05")
    assert sum(r["events"] for r in rows if r["var"] == 0) == 6
    assert [
        (f["month"], f["chain_pairs"]) for f in table(lake, "files", "2021-03_2021-05")
    ] == [
        (3, 2),
        (5, 2),
    ]
    assert sum(r["with_next"] for r in rows if r["var"] == 0) == 4


def test_keys_that_go_back_between_months_make_the_second_missing(lake, capsys):
    chain = random_chain(6)
    write_events(lake / "l2", "2021-03", chain[3:])
    write_events(lake / "l2", "2021-04", chain[:3])
    code, text = census(lake, capsys)
    assert code == 0 and last_line(text)["faltantes"] == "1"
    assert "no crece" in text


def test_events_and_no_os_match_the_overshoot_census_and_pairs_match_the_files(
    lake, capsys
):
    write_events(lake / "l2", "2020-12", random_chain(40, seed=1, first_key=10))
    write_events(lake / "l2", "2021-01", random_chain(40, seed=2, first_key=1000))
    other = load("l3_overshoot_census")
    code = other.main(
        [
            "--cost", "0.002", "--fee", "0.001",
            "--catalog", str(lake / "thetas.yaml"),
            "--events-root", str(lake / "l2"),
            "--analysis-root", str(lake / "analysis"),
            "--sample", "x",
        ]
    )  # fmt: skip
    assert code == 0
    capsys.readouterr()
    code, _ = census(lake, capsys, "--sample", "x")
    assert code == 0
    monthly = pq.read_table(
        lake / "analysis/l3/provider=binance/market=spot/asset=BTCUSDT"
        / "overshoot-census/x/monthly.parquet"
    ).to_pylist()  # fmt: skip
    theirs: dict[tuple, list] = {}
    for r in monthly:
        cell_ = theirs.setdefault((r["month"].year, r["direction"]), [0, 0, 0.0])
        cell_[0] += r["events"]
        cell_[1] += r["no_os"]
        cell_[2] += r["osv_sum"]
    ours = {
        (r["year"], r["direction"]): r
        for r in table(lake, "groups", "x")
        if r["var"] == 0
    }
    assert set(ours) == set(theirs)
    for key, (events, no_os, osv_sum) in theirs.items():
        assert ours[key]["events"] == events and ours[key]["no_os"] == no_os
        assert ours[key]["osv_sum"] == pytest.approx(osv_sum, rel=1e-9)
    pairs = sum(f["chain_pairs"] for f in table(lake, "files", "x"))
    assert pairs == 79  # 39 + 39 pares internos + 1 de frontera
    assert sum(r["with_next"] for r in ours.values()) == pairs


def test_the_log_has_one_line_per_theta_and_a_last_line(lake, capsys):
    write_catalog(lake, (THETA, "0.02000000"))
    write_events(lake / "l2", "2021-03", hand_events())
    write_events(lake / "l2", "2021-03", hand_events(), theta="0.02000000")
    code, text = census(lake, capsys)
    lines = text.strip().splitlines()
    assert code == 0
    assert sum(line.startswith("θ=") for line in lines) == 2
    assert last_line(text) == {
        "thetas": "2",
        "archivos": "2",
        "faltantes": "0",
        "eventos": "8",
    }
    assert any(
        line.startswith("tabla en ") and "groups.parquet" in line for line in lines
    )
    assert lines[-2].startswith("ficha en ")


def test_the_meta_is_written_last_with_the_totals(lake, capsys, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proj-ops/results/exec-42/")
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9+abc")
    write_catalog(lake, (THETA, "0.02000000"))
    write_events(lake / "l2", "2021-03", hand_events())
    census(lake, capsys)
    names = sorted(p.name for p in out_dir(lake, "2021-03_2021-03").iterdir())
    assert names == ["files.parquet", "groups.parquet", "meta.json"]
    meta = json.loads((out_dir(lake, "2021-03_2021-03") / "meta.json").read_text())
    assert meta["script"] == "l2_exit_entry_census.py"
    assert meta["ops_tools_version"] == "9.9.9+abc"
    assert meta["execution"] == "exec-42"
    assert meta["date"].endswith("+00:00")
    assert meta["months"] == {"from": "2021-03", "to": "2021-03"}
    assert meta["thetas"] == [THETA, "0.02000000"]
    assert meta["thetas_read"] == [THETA]
    assert meta["ks"] == [0.5, 1.0, 2.0]
    assert meta["excess_edges"][0] == 0.001 and len(meta["excess_edges"]) == 8
    assert len(meta["c_span_edges_s"]) == 29 and len(meta["prev_osv_edges"]) == 24
    assert meta["vars"] == {"0": "total", "1": "excess", "2": "c_span", "3": "prev_osv"}
    assert meta["events"] == 4 and meta["files_read"] == 1
    groups, files = meta["tables"]["groups"], meta["tables"]["files"]
    assert (groups["events"], groups["no_os"], groups["with_next"]) == (4, 1, 3)
    assert (files["events"], files["no_os"], files["chain_pairs"]) == (4, 1, 3)
    assert groups["rows_by_var"]["total"] == 2
    assert groups["rows"] == sum(groups["rows_by_var"].values())
    assert meta["missing_files"] == [
        {"theta": "0.02000000", "month": "2021-03", "reason": "sin events.parquet"}
    ]


def test_an_existing_meta_is_not_overwritten_and_nothing_is_read(
    lake, capsys, monkeypatch
):
    write_events(lake / "l2", "2021-03", hand_events())
    dest = out_dir(lake, "2021-03_2021-03")
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text("{}")
    opened = []
    original = pq.ParquetFile.read_row_group
    monkeypatch.setattr(
        pq.ParquetFile,
        "read_row_group",
        lambda self, i, **kw: opened.append(i) or original(self, i, **kw),
    )
    code, text = census(lake, capsys)
    assert code == 2 and "ya existe" in text
    assert opened == [] and (dest / "meta.json").read_text() == "{}"
    assert not (dest / "groups.parquet").exists()


def test_a_range_and_a_sample_name_pick_the_files_and_the_folder(lake, capsys):
    chain = random_chain(6)
    write_events(lake / "l2", "2021-03", chain[:3])
    write_events(lake / "l2", "2021-04", chain[3:])
    code, text = census(
        lake, capsys, "--from", "2021-04", "--to", "2021-04", "--sample", "abril"
    )
    assert code == 0 and last_line(text)["archivos"] == "1"
    assert [f["month"] for f in table(lake, "files", "abril")] == [4]
    assert census(lake, capsys)[0] == 0
    assert out_dir(lake, "2021-03_2021-04").is_dir()


def test_min_theta_reads_only_the_thetas_strictly_above_it(lake, capsys):
    write_catalog(lake, ("0.00200000", "0.00209867"))
    write_events(lake / "l2", "2021-03", hand_events(), theta="0.00200000")
    write_events(lake / "l2", "2021-03", hand_events(), theta="0.00209867")
    code, text = census(lake, capsys, "--min-theta", "0.002")
    assert code == 0
    assert last_line(text)["thetas"] == "1" and last_line(text)["archivos"] == "1"
    assert {r["theta"] for r in table(lake, "groups", "2021-03_2021-03")} == {
        "0.00209867"
    }
    assert {r["theta"] for r in table(lake, "files", "2021-03_2021-03")} == {
        "0.00209867"
    }
    meta = json.loads((out_dir(lake, "2021-03_2021-03") / "meta.json").read_text())
    assert meta["min_theta"] == "0.002"
    assert meta["thetas"] == ["0.00209867"] and meta["thetas_read"] == ["0.00209867"]
    assert meta["missing_files"] == []
    census(lake, capsys, "--sample", "todos")
    meta = json.loads((out_dir(lake, "todos") / "meta.json").read_text())
    assert meta["min_theta"] is None
    assert meta["thetas"] == ["0.00200000", "0.00209867"]


def test_min_theta_above_every_theta_exits_1_and_writes_nothing(lake, capsys):
    write_events(lake / "l2", "2021-03", hand_events())
    code, text = census(lake, capsys, "--min-theta", "0.5")
    assert code == 1 and "ningún θ" in text
    assert not (lake / "analysis").exists()


@pytest.mark.parametrize(
    "extra", [["--from", "2021/03"], ["--from", "2021-05", "--to", "2021-03"],
              ["--sample", "../x"], ["--readers", "0"], ["--min-theta", "1"],
              ["--min-theta", "-0.1"], ["--min-theta", "abc"],
              ["--min-theta", "nan"], ["--min-theta", "inf"]],
)  # fmt: skip
def test_bad_arguments_are_a_usage_error(lake, capsys, extra):
    with pytest.raises(SystemExit) as stop:
        load().main(args(lake, *extra))
    assert stop.value.code == 2


def test_there_are_no_cost_or_fee_arguments(lake):
    for option in ("--cost", "--fee"):
        with pytest.raises(SystemExit) as stop:
            load().main(args(lake, option, "0.001"))
        assert stop.value.code == 2


def test_without_files_it_exits_1_and_writes_nothing(lake, capsys):
    code, text = census(lake, capsys)
    assert code == 1 and "FALLO" in text
    assert not (lake / "analysis").exists()


def test_all_files_missing_in_the_range_exits_1_without_a_meta(lake, capsys):
    write_events(lake / "l2", "2021-03", hand_events())
    code, text = census(lake, capsys, "--from", "2022-01", "--to", "2022-01")
    assert code == 1 and last_line(text)["archivos"] == "0"
    assert not (out_dir(lake, "2022-01_2022-01") / "meta.json").exists()


def test_groups_and_files_that_do_not_add_up_write_no_meta_and_exit_1(
    lake, capsys, monkeypatch
):
    write_events(lake / "l2", "2021-03", hand_events())
    module = load()
    original = module.table_totals

    def off_by_one(tables):
        totals = original(tables)
        totals["files"]["events"] += 1
        return totals

    monkeypatch.setattr(module, "table_totals", off_by_one)
    code, text = census(lake, capsys, module=module)
    assert code == 1 and "no suman lo mismo" in text
    assert not (out_dir(lake, "2021-03_2021-03") / "meta.json").exists()


def test_bins_that_do_not_add_up_to_the_total_write_no_meta(lake, capsys):
    write_events(lake / "l2", "2021-03", hand_events())
    module = load()
    original = module.score

    def lose_a_bin(cur, nxt, prev_bins, params):
        cells = original(cur, nxt, prev_bins, params)
        for key in [k for k in cells if k[2] == 2 and k[3] == 7]:
            cells[key][0] -= 1  # events
        return cells

    module.score = lose_a_bin
    code, text = census(lake, capsys, module=module)
    assert code == 1 and "c_span no suman el total" in text
    assert not (out_dir(lake, "2021-03_2021-03") / "meta.json").exists()


def test_the_theta_check_catches_with_next_that_is_not_the_pairs():
    module = load()
    ks = module.KS
    width = len(module.value_columns(ks))
    row = [0] * width
    row[:3] = [2, 0, 1]  # events, no_os, with_next
    cells = {(2021, 1, 0, 0): list(row), (2021, 1, 1, 0): list(row)}
    for var in (2, 3):
        cells[2021, 1, var, 0] = list(row)
    files = {"2021-03": module.FileCounts(events=2, no_os=0, chain_pairs=1)}
    assert module.theta_mismatch(cells, files, ks) is None
    files["2021-03"].chain_pairs = 2
    assert "chain_pairs" in module.theta_mismatch(cells, files, ks)


def test_only_the_eight_columns_are_read_one_row_group_at_a_time(
    lake, capsys, monkeypatch
):
    write_events(lake / "l2", "2021-03", hand_events())
    seen = []
    original = pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, **kwargs):
        seen.append((i, columns))
        return original(self, i, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    code, _ = census(lake, capsys)
    assert code == 0
    assert [i for i, _ in seen] == [0, 1]
    assert all(c == list(load().COLUMNS) for _, c in seen)
    assert sorted(load().COLUMNS) == sorted(n for n, _ in EVENT_TYPES)


def test_the_state_grows_with_the_output_rows_not_with_the_events(lake):
    # Mil eventos o cuatro: las mismas celdas posibles, y la cadena solo guarda una fila pendiente.
    module = load()
    path = lake / "l2"
    write_events(path, "2021-03", random_chain(2000, seed=5), row_group_size=500)
    chain = module.Chain(module.Params(Decimal(THETA)))
    fs, _ = module.open_fs(str(path))
    module.read_file(fs, str(partition(path, THETA, "2021-03")), chain)
    assert chain.pending.num_rows == 1
    assert len(chain.cells) < 150
