"""`l3_overshoot_census.py` contra un lago local de L2 hecho a mano (ITSC-443).

Cada número esperado se calculó antes, a mano, sin pasar por el script. Con θ = 0,01,
`cost` = 0,002002 y `fee` = 0,001, los siete casos de la card (referencia, confirmación, extremo):

  1. 99, 100, 100,6 (subida): osv = 0,6/0,99 = 0,606 → tramo 13 (bordes ≤ 0,606: hasta 0,6).
     ge_cost: 100,6 ≥ 100,2002 sí. ge_fee: 100,6 × 0,999 = 100,4994 ≥ 100,1 sí.
  2. 99, 100, 100,2 (subida): osv = 0,2/0,99 = 0,202 → tramo 8. ge_cost: 100,2 < 100,2002 no.
     ge_fee: 100,2 × 0,999 = 100,0998 < 100,1 no.
  3. 99, 100, 100 (subida), sin overshoot: sin tramo, ni ge_cost ni ge_fee.
  4. 101, 100, 99,8 (bajada): osv = 0,2/1,01 = 0,198 → tramo 7. ge_cost: 99,8 > 99,7998 no.
     ge_fee: 99,8 × 1,001 = 99,8998 ≤ 99,9 sí.
  5. 100, 101, 101,5 (subida): osv = 0,5 justo en el borde → tramo 12.
  6. 100, 101, 101,49999999 (subida): osv = 0,49999999, a 10⁻⁸ bajo el borde → tramo 11.
  7. 100, 101, 112 (subida): osv = 11 → tramo 24.
"""

import importlib.util
import json
import math
import re
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dc_views import load_derived

ROOT = Path(__file__).parents[3]
SCRIPTS = ROOT / "layers/ops_tools/scripts"
sys.path.insert(0, str(ROOT / "shared/dc_views/tests"))

from test_dc_views_derived import EVENTS_SCHEMA, ROWS, SUMMARIES_SCHEMA, _table

SERIES = "provider=binance/market=spot/asset=BTCUSDT"
CENSUS = "l3/provider=binance/market=spot/asset=BTCUSDT/overshoot-census"
THETA = "0.01000000"
COST, FEE = "0.002002", "0.001"
EVENT_TYPES = (
    ("reference_price", pa.decimal128(18, 8)),
    ("confirm_price", pa.decimal128(18, 8)),
    ("extreme_price", pa.decimal128(18, 8)),
    ("confirm_time", pa.int64()),
    ("confirm_agg_trade_id", pa.int64()),
    ("extreme_agg_trade_id", pa.int64()),
    ("direction", pa.int8()),
)
LAST_LINE = re.compile(
    r"overshoot census: thetas=(?P<thetas>\d+) archivos=(?P<archivos>\d+) "
    r"faltantes=(?P<faltantes>\d+) eventos=(?P<eventos>\d+) pared_s=\d+\.\d$"
)
S = 1_000_000
BINS = 25
B = [f"b{i:02d}" for i in range(BINS)]
# (referencia, confirmación, extremo, dirección, tramo o None, ge_cost, ge_fee)
CASES = [
    ("99", "100", "100.6", 1, 13, True, True),
    ("99", "100", "100.2", 1, 8, False, False),
    ("99", "100", "100", 1, None, False, False),
    ("101", "100", "99.8", -1, 7, False, True),
    ("100", "101", "101.5", 1, 12, True, True),
    ("100", "101", "101.49999999", 1, 11, True, True),
    ("100", "101", "112", 1, 24, True, True),
]


def load(name: str = "l3_overshoot_census"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def us(y, mo, d, h=0, mi=0, s=0) -> int:
    return int(datetime(y, mo, d, h, mi, s, tzinfo=UTC).timestamp()) * S


def event(ref, conf, ext, direction, key, confirm=None, extreme_key=None):
    """Un evento: `extreme_key` por defecto es `key + 1` (con overshoot)."""
    when = us(2021, 3, 3) if confirm is None else confirm
    return (
        Decimal(ref),
        Decimal(conf),
        Decimal(ext),
        when,
        key,
        key + 1 if extreme_key is None else extreme_key,
        direction,
    )


def partition(root: Path, theta: str, month: str) -> Path:
    year, number = month.split("-")
    path = root / SERIES / f"theta={theta}/year={year}/month={number}/events.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_events(root: Path, month: str, events: list[tuple], theta: str = THETA):
    columns = list(zip(*events, strict=True)) if events else [[]] * len(EVENT_TYPES)
    table = pa.table(
        {
            name: pa.array(list(values), kind)
            for (name, kind), values in zip(EVENT_TYPES, columns, strict=True)
        }
    )
    pq.write_table(table, partition(root, theta, month), row_group_size=2)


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
        "--cost",
        COST,
        "--fee",
        FEE,
        "--catalog",
        str(lake / "thetas.yaml"),
        "--events-root",
        str(lake / "l2"),
        "--analysis-root",
        str(lake / "analysis"),
        *extra,
    ]


def census(lake: Path, capsys, *extra: str) -> tuple[int, str]:
    code = load().main(args(lake, *extra))
    return code, capsys.readouterr().out


def out_dir(lake: Path, sample: str) -> Path:
    return lake / "analysis" / CENSUS / sample


def table(lake: Path, name: str, sample: str) -> list[dict]:
    return pq.read_table(out_dir(lake, sample) / f"{name}.parquet").to_pylist()


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def run_cases(lake, capsys, cases, month="2021-03") -> str:
    events = [
        event(
            ref,
            conf,
            ext,
            direction,
            100 * (i + 1),
            extreme_key=None if bin_ is not None else 100 * (i + 1),
        )
        for i, (ref, conf, ext, direction, bin_, _, _) in enumerate(cases)
    ]
    write_events(lake / "l2", month, events)
    code, _ = census(lake, capsys)
    assert code == 0
    return f"{month}_{month}"


@pytest.mark.parametrize("case", CASES, ids=[f"caso{i + 1}" for i in range(len(CASES))])
def test_each_hand_case_gets_its_bin_and_its_flags(lake, capsys, case):
    _, _, _, direction, bin_, ge_cost, ge_fee = case
    sample = run_cases(lake, capsys, [case])
    for name in ("weekly", "monthly"):
        (row,) = table(lake, name, sample)
        assert row["direction"] == direction
        assert (row["events"], row["no_os"]) == (1, 0 if bin_ is not None else 1)
        assert (row["ge_cost"], row["ge_fee"]) == (int(ge_cost), int(ge_fee))
        expected = [0] * BINS
        if bin_ is not None:
            expected[bin_] = 1
        assert [row[b] for b in B] == expected
    (files,) = table(lake, "files", sample)
    assert (files["events"], files["osv_mismatch"]) == (1, 0)


def test_the_seven_cases_together_add_up(lake, capsys):
    sample = run_cases(lake, capsys, CASES)
    weekly = table(lake, "weekly", sample)
    assert sorted(r["direction"] for r in weekly) == [-1, 1]
    assert sum(r["events"] for r in weekly) == 7
    assert sum(r["no_os"] for r in weekly) == 1
    assert sum(r["ge_cost"] for r in weekly) == 4
    assert sum(r["ge_fee"] for r in weekly) == 5
    for row in weekly:
        assert sum(row[b] for b in B) == row["events"] - row["no_os"]
    up = next(r for r in weekly if r["direction"] == 1)
    assert [up[b] for b in B if up[b]] == [1] * 5
    assert {i for i, b in enumerate(B) if up[b]} == {8, 11, 12, 13, 24}


def test_the_first_four_cases_give_the_hand_sums(lake, capsys):
    sample = run_cases(lake, capsys, CASES[:4])
    weekly = table(lake, "weekly", sample)
    osv = 0.6 / 0.99 + 0.2 / 0.99 + 0.2 / 1.01
    assert sum(r["events"] for r in weekly) == 4
    assert sum(r["no_os"] for r in weekly) == 1
    assert sum(r["osv_sum"] for r in weekly) == pytest.approx(osv, rel=1e-12)
    squares = (0.6 / 0.99) ** 2 + (0.2 / 0.99) ** 2 + (0.2 / 1.01) ** 2
    assert sum(r["osv_sq_sum"] for r in weekly) == pytest.approx(squares, rel=1e-12)
    net = osv - 0.2002 * (3 / 0.99 + 1 / 1.01)
    assert sum(r["net_osv_sum"] for r in weekly) == pytest.approx(net, rel=1e-12)


def test_the_week_and_the_month_come_from_confirm_time_in_utc(lake, capsys):
    sunday, monday = us(2021, 1, 31, 23, 59, 59), us(2021, 2, 1)
    write_events(
        lake / "l2",
        "2021-02",
        [
            event("99", "100", "100.6", 1, 10, sunday),
            event("101", "100", "99", -1, 20, monday),
        ],
    )
    code, _ = census(lake, capsys)
    assert code == 0
    sample = "2021-02_2021-02"
    got = {(r["week"], r["direction"]) for r in table(lake, "weekly", sample)}
    assert got == {(date(2021, 1, 25), 1), (date(2021, 2, 1), -1)}
    got = {(r["month"], r["direction"]) for r in table(lake, "monthly", sample)}
    assert got == {(date(2021, 1, 1), 1), (date(2021, 2, 1), -1)}


def test_an_event_saved_in_the_next_month_counts_in_its_own_month(lake, capsys):
    write_events(
        lake / "l2",
        "2021-01",
        [event("99", "100", "100.6", 1, 10, us(2021, 1, 10))],
    )
    write_events(
        lake / "l2",
        "2021-02",
        [
            event("101", "100", "99", -1, 20, us(2021, 1, 31, 23, 59, 59)),
            event("99", "100", "100.6", 1, 30, us(2021, 2, 3)),
        ],
    )
    census(lake, capsys)
    monthly = {
        (r["month"], r["direction"]): r["events"]
        for r in table(lake, "monthly", "2021-01_2021-02")
    }
    assert monthly == {
        (date(2021, 1, 1), 1): 1,
        (date(2021, 1, 1), -1): 1,
        (date(2021, 2, 1), 1): 1,
    }
    files = {(r["month"]): r["events"] for r in table(lake, "files", "2021-01_2021-02")}
    assert files == {1: 1, 2: 2}


def pairs(lake, sample):
    return [
        (r["month"], r["events"], r["chain_pairs"], r["same_dir_pairs"])
        for r in table(lake, "files", sample)
    ]


def alternating(directions, first_key):
    return [
        event("99", "100", "100.6", d, first_key + 10 * i)
        for i, d in enumerate(directions)
    ]


def test_pairs_inside_a_file_cross_row_groups(lake, capsys):
    # Row groups de 2 filas: subida, bajada | subida, subida.
    write_events(lake / "l2", "2021-03", alternating([1, -1, 1, 1], 10))
    census(lake, capsys)
    assert pairs(lake, "2021-03_2021-03") == [(3, 4, 3, 1)]


def test_the_pair_between_months_counts_in_the_second_file(lake, capsys):
    write_events(lake / "l2", "2021-01", alternating([1, -1], 10))
    write_events(lake / "l2", "2021-02", alternating([1, 1], 30))
    census(lake, capsys)
    # Enero: 1 par. Febrero: 1 par de adentro (subida, subida) y el de frontera (bajada, subida).
    assert pairs(lake, "2021-01_2021-02") == [(1, 2, 1, 0), (2, 2, 2, 1)]


def test_a_boundary_pair_of_equal_directions_is_counted(lake, capsys):
    write_events(lake / "l2", "2021-01", alternating([1], 10))
    write_events(lake / "l2", "2021-02", alternating([1], 30))
    census(lake, capsys)
    assert pairs(lake, "2021-01_2021-02") == [(1, 1, 0, 0), (2, 1, 1, 1)]


def test_a_missing_month_between_two_files_breaks_the_pair(lake, capsys):
    write_events(lake / "l2", "2021-01", alternating([1], 10))
    write_events(lake / "l2", "2021-03", alternating([-1], 30))
    census(lake, capsys)
    assert pairs(lake, "2021-01_2021-03") == [(1, 1, 0, 0), (3, 1, 0, 0)]


def test_an_empty_month_does_not_break_the_chain(lake, capsys):
    write_events(lake / "l2", "2021-01", alternating([1], 10))
    write_events(lake / "l2", "2021-02", [])
    write_events(lake / "l2", "2021-03", alternating([1], 30))
    code, text = census(lake, capsys)
    assert code == 0
    assert pairs(lake, "2021-01_2021-03") == [(1, 1, 0, 0), (2, 0, 0, 0), (3, 1, 1, 1)]
    assert last_line(text)["archivos"] == "3"


def test_same_dir_pairs_raise_an_alert(lake, capsys):
    write_events(lake / "l2", "2021-03", alternating([1, 1], 10))
    code, text = census(lake, capsys)
    assert code == 0
    assert "ALERTA same_dir_pairs=1" in text


def test_without_same_direction_pairs_there_is_no_alert(lake, capsys):
    write_events(lake / "l2", "2021-03", alternating([1, -1], 10))
    _, text = census(lake, capsys)
    assert "ALERTA" not in text


def test_a_flat_overshoot_and_a_priced_empty_one_are_mismatches(lake, capsys):
    write_events(
        lake / "l2",
        "2021-03",
        [
            # con overshoot (clave del extremo mayor) pero el extremo no se movió: osv = 0
            event("100", "101", "101", 1, 10),
            # sin overshoot pero con el extremo en otro precio: osv > 0, aporta 0 a osv_sum
            event("100", "101", "102", -1, 20, extreme_key=20),
        ],
    )
    census(lake, capsys)
    sample = "2021-03_2021-03"
    (files,) = table(lake, "files", sample)
    assert (files["events"], files["no_os"], files["osv_mismatch"]) == (2, 1, 2)
    weekly = table(lake, "weekly", sample)
    assert sum(r["osv_sum"] for r in weekly) == 0
    assert sum(r["b00"] for r in weekly) == 1  # el overshoot plano cae en el tramo 0


def test_a_file_with_zero_events_has_its_row(lake, capsys):
    write_events(lake / "l2", "2021-03", [])
    write_events(lake / "l2", "2021-04", alternating([1], 10))
    code, _ = census(lake, capsys)
    assert code == 0
    assert pairs(lake, "2021-03_2021-04") == [(3, 0, 0, 0), (4, 1, 0, 0)]


def test_the_meta_is_written_last_with_the_totals(lake, capsys, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proj-ops/results/exec-42/")
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9+abc")
    write_catalog(lake, (THETA, "0.02000000"))
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    census(lake, capsys)
    meta = json.loads((out_dir(lake, "2021-03_2021-03") / "meta.json").read_text())
    assert meta["script"] == "l3_overshoot_census.py"
    assert meta["ops_tools_version"] == "9.9.9+abc"
    assert meta["execution"] == "exec-42"
    assert meta["date"].endswith("+00:00")
    assert meta["months"] == {"from": "2021-03", "to": "2021-03"}
    assert meta["thetas"] == [THETA, "0.02000000"]
    assert meta["thetas_read"] == [THETA]
    assert (meta["cost"], meta["fee"]) == ("0.00200200", "0.00100000")
    assert meta["osv_bins"] == 25
    assert len(meta["osv_edges"]) == 24
    assert meta["osv_edges"][:3] == [0.01, 0.02, 0.03]
    assert meta["osv_edges"][-1] == 10.0
    assert meta["events"] == 7
    assert meta["files_read"] == 1
    weekly, monthly, files = (meta["tables"][n] for n in ("weekly", "monthly", "files"))
    assert weekly["rows"] == monthly["rows"] == 2 and files["rows"] == 1
    for part in (weekly, monthly):
        assert (part["events"], part["no_os"], part["bins"]) == (7, 1, 6)
        assert (part["ge_cost"], part["ge_fee"]) == (4, 5)
    assert (files["events"], files["no_os"], files["osv_mismatch"]) == (7, 1, 0)
    assert meta["missing_files"] == [
        {"theta": "0.02000000", "month": "2021-03", "reason": "sin events.parquet"}
    ]


def CASES_EVENTS():
    return [
        event(
            ref,
            conf,
            ext,
            direction,
            100 * (i + 1),
            extreme_key=None if bin_ is not None else 100 * (i + 1),
        )
        for i, (ref, conf, ext, direction, bin_, _, _) in enumerate(CASES)
    ]


def test_the_log_has_one_line_per_theta_and_a_last_line(lake, capsys):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    code, text = census(lake, capsys)
    assert code == 0
    (line,) = [ln for ln in text.splitlines() if ln.startswith("θ=")]
    assert (
        "archivos=1 faltantes=0 events=7 no_os=1 ge_cost=4 ge_fee=5 osv_mismatch=0 "
        "chain_pairs=6 same_dir_pairs=4"
    ) in line
    assert last_line(text) == {
        "thetas": "1",
        "archivos": "1",
        "faltantes": "0",
        "eventos": "7",
    }


def test_the_tables_only_hold_rows_with_events(lake, capsys):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    census(lake, capsys)
    for name in ("weekly", "monthly"):
        assert all(r["events"] > 0 for r in table(lake, name, "2021-03_2021-03"))


def test_an_existing_meta_is_not_overwritten(lake, capsys):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    dest = out_dir(lake, "2021-03_2021-03")
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text('{"previa": true}')
    code, text = census(lake, capsys)
    assert code == 2
    assert "ya existe" in text
    assert sorted(p.name for p in dest.iterdir()) == ["meta.json"]


def test_it_does_not_read_when_the_destination_is_taken(lake):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    dest = out_dir(lake, "2021-03_2021-03")
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text("{}")
    module = load()
    module.read_file = lambda *_: pytest.fail("no debía leer ningún archivo")
    assert module.main(args(lake)) == 2


def test_a_range_and_a_sample_name_pick_the_files_and_the_folder(lake, capsys):
    write_events(lake / "l2", "2021-03", alternating([1], 10))
    write_events(lake / "l2", "2021-04", alternating([-1], 30))
    code, text = census(
        lake, capsys, "--from", "2021-04", "--to", "2021-04", "--sample", "abril"
    )
    assert code == 0
    assert last_line(text)["eventos"] == "1"
    assert [r["month"] for r in table(lake, "files", "abril")] == [4]


def test_two_runs_by_month_range_add_up_to_the_full_run(lake, capsys):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    write_events(lake / "l2", "2021-04", alternating([-1, 1, -1], 1_000))
    census(lake, capsys)
    census(lake, capsys, "--from", "2021-03", "--to", "2021-03", "--sample", "a")
    census(lake, capsys, "--from", "2021-04", "--to", "2021-04", "--sample", "b")
    columns = ("events", "no_os", "ge_cost", "ge_fee", *B)

    def merged(name, period, samples):
        total: dict = {}
        for sample in samples:
            for r in table(lake, name, sample):
                cell = total.setdefault((r[period], r["direction"]), [0] * len(columns))
                for i, column in enumerate(columns):
                    cell[i] += r[column]
        return total

    for name, period in (("weekly", "week"), ("monthly", "month")):
        assert merged(name, period, ["a", "b"]) == merged(
            name, period, ["2021-03_2021-04"]
        )


@pytest.mark.parametrize(
    "extra",
    [
        ["--cost", "0"],
        ["--cost", "1"],
        ["--cost", "1.5"],
        ["--cost", "-0.1"],
        ["--cost", "0.123456789"],
        ["--cost", "1e-3"],
        ["--cost", "abc"],
        ["--cost", ""],
        ["--fee", "0"],
        ["--fee", "0.0010000001"],
    ],
)
def test_a_bad_cost_or_fee_is_a_usage_error(lake, extra, capsys):
    base = args(lake)
    for option in extra[::2]:
        index = base.index(option)
        del base[index : index + 2]
    with pytest.raises(SystemExit) as exit_info:
        load().main(base + extra)
    assert exit_info.value.code == 2
    assert "usage" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("missing", ["--cost", "--fee"])
def test_cost_and_fee_have_no_default(lake, missing):
    base = args(lake)
    index = base.index(missing)
    del base[index : index + 2]
    with pytest.raises(SystemExit) as exit_info:
        load().main(base)
    assert exit_info.value.code == 2


@pytest.mark.parametrize("cost", ["0.002002", "0.00200200", "0.99999999", "0.00000001"])
def test_a_cost_exact_to_eight_decimals_is_valid(cost):
    assert load().parse_fraction(cost) == Decimal(cost)


def test_a_direction_that_is_not_one_makes_the_month_missing(lake, capsys):
    write_events(lake / "l2", "2021-03", [event("99", "100", "100.6", 0, 10)])
    write_events(lake / "l2", "2021-04", alternating([1], 30))
    code, text = census(lake, capsys)
    assert code == 0
    assert "direction" in text
    assert last_line(text)["faltantes"] == "1"
    assert [r["month"] for r in table(lake, "files", "2021-03_2021-04")] == [4]


def test_keys_that_do_not_grow_make_the_file_missing(lake, capsys):
    events = [
        event("99", "100", "100.6", 1, k, extreme_key=k) for k in (10, 20, 30, 15)
    ]
    write_events(lake / "l2", "2021-03", events)
    write_events(lake / "l2", "2021-04", alternating([1], 1_000))
    code, text = census(lake, capsys)
    assert code == 0
    assert "no crece" in text
    assert [r["month"] for r in table(lake, "files", "2021-03_2021-04")] == [4]


def test_keys_that_go_back_between_months_make_the_second_missing(lake, capsys):
    write_events(lake / "l2", "2021-03", alternating([1], 100))
    write_events(lake / "l2", "2021-04", alternating([-1], 50))
    code, text = census(lake, capsys)
    assert code == 0
    assert "no crece" in text
    assert [r["month"] for r in table(lake, "files", "2021-03_2021-04")] == [3]


def test_an_extreme_before_the_confirmation_makes_the_file_missing(lake, capsys):
    bad = (Decimal(99), Decimal(100), Decimal("100.6"), us(2021, 3, 3), 10, 9, 1)
    write_events(lake / "l2", "2021-03", [bad])
    write_events(lake / "l2", "2021-04", alternating([1], 30))
    code, text = census(lake, capsys)
    assert code == 0
    assert "extremo antes" in text
    assert last_line(text)["faltantes"] == "1"


def test_a_non_positive_price_makes_the_file_missing(lake, capsys):
    write_events(lake / "l2", "2021-03", [event("0", "100", "100.6", 1, 10)])
    write_events(lake / "l2", "2021-04", alternating([1], 30))
    code, text = census(lake, capsys)
    assert code == 0
    assert "precio no positivo" in text


def test_an_unreadable_file_is_missing_and_the_rest_is_kept(lake, capsys):
    write_events(lake / "l2", "2021-03", alternating([1], 10))
    partition(lake / "l2", THETA, "2021-04").write_bytes(b"no es parquet")
    code, text = census(lake, capsys)
    assert code == 0
    assert "FALLO" in text
    assert last_line(text)["faltantes"] == "1"
    assert sum(r["events"] for r in table(lake, "files", "2021-03_2021-04")) == 1


def test_without_files_it_exits_1_and_writes_nothing(lake, capsys):
    (lake / "l2").mkdir()
    code, text = census(lake, capsys)
    assert code == 1
    assert "FALLO" in text
    assert not (lake / "analysis").exists()


def test_all_files_missing_in_the_range_exits_1_without_a_meta(lake, capsys):
    write_events(lake / "l2", "2021-03", alternating([1], 10))
    code, text = census(lake, capsys, "--from", "2022-01", "--to", "2022-01")
    assert code == 1
    assert last_line(text)["archivos"] == "0"
    assert not (out_dir(lake, "2022-01_2022-01") / "meta.json").exists()


def test_tables_that_do_not_add_up_write_no_meta_and_exit_1(lake, capsys, monkeypatch):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    module = load()
    original = module.table_totals

    def off_by_one(tables):
        totals = original(tables)
        totals["weekly"]["events"] += 1
        return totals

    monkeypatch.setattr(module, "table_totals", off_by_one)
    code = module.main(args(lake))
    assert code == 1
    assert "no suman lo mismo" in capsys.readouterr().out
    assert not (out_dir(lake, "2021-03_2021-03") / "meta.json").exists()


def test_bins_that_do_not_add_up_to_events_minus_no_os_write_no_meta(lake, capsys):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    module = load()
    original = module.count_group

    def lose_a_bin(events, params):
        counts = original(events, params)
        for cell in counts.weekly.values():
            cell[7 + 13] = 0
        return counts

    module.count_group = lose_a_bin
    code = module.main(args(lake))
    text = capsys.readouterr().out
    assert code == 1
    assert "no suman events − no_os" in text
    assert not (out_dir(lake, "2021-03_2021-03") / "meta.json").exists()


def test_the_theta_check_catches_weekly_and_monthly_that_disagree():
    module = load()
    counts = module.Counts(events=1)
    cell = module.new_cell()
    cell[module.EVENTS] = 1
    cell[module.B_START] = 1
    counts.weekly[(0, 1)] = list(cell)
    counts.monthly[(0, 1)] = list(cell)
    assert module.theta_mismatch(counts) is None
    # Un `ge_cost` con sus tramos n y p al día: solo falla el cruce entre weekly y monthly.
    monthly = counts.monthly[(0, 1)]
    monthly[module.GE_COST] = 1
    monthly[module.N_START] = 1
    monthly[module.P_START] = 1
    assert "weekly y monthly no suman lo mismo en ge_cost" in module.theta_mismatch(
        counts
    )


def test_only_the_seven_columns_are_read_one_row_group_at_a_time(
    lake, capsys, monkeypatch
):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    seen = []
    original = pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, **kwargs):
        seen.append((i, columns))
        return original(self, i, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    code, _ = census(lake, capsys)
    assert code == 0
    columns = list(load().EVENT_COLUMNS)
    assert [i for i, _ in seen] == [0, 1, 2, 3]
    assert all(c == columns for _, c in seen)
    assert sorted(columns) == sorted(
        [
            "reference_price",
            "confirm_price",
            "extreme_price",
            "confirm_time",
            "confirm_agg_trade_id",
            "extreme_agg_trade_id",
            "direction",
        ]
    )


def test_the_osv_bins_match_the_card_and_the_week_matches_the_l2_census():
    ours, theirs = load(), load("l2_event_census")
    assert ours.EDGES == [
        "0.01", "0.02", "0.03", "0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3",
        "0.4", "0.5", "0.6", "0.75", "1", "1.25", "1.5", "2", "2.5", "3", "4", "5",
        "7.5", "10",
    ]  # fmt: skip
    assert (
        ours.BINS == 25
        and ours.BIN_COLUMNS[0] == "b00"
        and ours.BIN_COLUMNS[-1] == "b24"
    )
    times = pa.chunked_array([[0, us(2021, 1, 31, 23, 59, 59), us(2021, 2, 1)]])
    assert ours.week_start(times).to_pylist() == theirs.week_start(times).to_pylist()


def test_osv_matches_the_derived_view_on_the_dc_views_fixture():
    module = load()
    keys = sorted(ROWS)
    summaries = _table(SUMMARIES_SCHEMA, [ROWS[k][0] for k in keys])
    events = _table(EVENTS_SCHEMA, [ROWS[k][1] for k in keys])
    con = duckdb.connect()
    load_derived(con, summaries, events)
    # La vista une por (θ, clave): la fixture repite claves entre θ.
    derived = {
        (theta, key): osv
        for theta, key, osv in con.execute(
            "SELECT theta, confirm_agg_trade_id, osv FROM derived"
        ).fetchall()
    }
    con.close()
    assert derived
    for row in events.to_pylist():
        params = module.Params(row["theta"], Decimal("0.002"), Decimal("0.001"))
        one = pa.Table.from_pylist([row], schema=EVENTS_SCHEMA)
        ours = module.osv_float(
            *(
                one[n].cast(module.PRICE_TYPE)
                for n in ("reference_price", "confirm_price", "extreme_price")
            ),
            params,
        ).to_pylist()[0]
        assert ours == pytest.approx(
            derived[row["theta"], row["confirm_agg_trade_id"]], rel=1e-12, abs=1e-15
        )
        assert math.isfinite(ours)


# ITSC-446: el neto tras el costo en tramos n (veces umbral) y p (fracción del precio).
# Con θ = 0,01 y referencia 20000, un umbral vale 200. El costo sobre 20200 es 20200 × 0,002002 =
# 40,4404. (referencia, confirmación, extremo, dirección, ge_cost, tramo n o None, tramo p o None)
NET_CASES = [
    ("20000", "20200", "20200", 1, False, None, None),
    ("20000", "20200", "20240.44039999", 1, False, None, None),
    ("20000", "20200", "20240.4404", 1, True, 0, 0),
    ("20000", "20200", "20242.4404", 1, True, 1, 0),
    ("20000", "20200", "20250", 1, True, 3, 0),
    ("20000", "20200", "20260.6404", 1, True, 6, 2),
    ("20000", "20200", "20260.64039999", 1, True, 6, 1),
    ("20000", "20200", "20280.8808", 1, True, 8, 3),
    ("20000", "20200", "20290.4404", 1, True, 9, 3),
    ("20000", "20200", "20290.44039999", 1, True, 8, 3),
    ("20000", "19800", "19660.3604", -1, True, 12, 5),
    ("20000", "19800", "19760.36040001", -1, False, None, None),
]
NET = [f"n{i:02d}" for i in range(BINS)]
PRICE = [f"p{i:02d}" for i in range(8)]


def run_net_cases(lake, capsys, cases, month="2021-03") -> str:
    events = [
        event(ref, conf, ext, direction, 100 * (i + 1), extreme_key=None)
        if ext != conf
        else event(ref, conf, ext, direction, 100 * (i + 1), extreme_key=100 * (i + 1))
        for i, (ref, conf, ext, direction, *_) in enumerate(cases)
    ]
    write_events(lake / "l2", month, events)
    code, _ = census(lake, capsys)
    assert code == 0
    return f"{month}_{month}"


def one_hot(size, position):
    return [int(i == position) for i in range(size)]


@pytest.mark.parametrize(
    "case", NET_CASES, ids=[f"neto{i + 1}" for i in range(len(NET_CASES))]
)
def test_each_net_case_gets_its_n_and_p_bins(lake, capsys, case):
    _, _, _, direction, ge_cost, n_bin, p_bin = case
    sample = run_net_cases(lake, capsys, [case])
    for name in ("weekly", "monthly"):
        (row,) = table(lake, name, sample)
        assert row["direction"] == direction and row["ge_cost"] == int(ge_cost)
        assert [row[c] for c in NET] == one_hot(BINS, n_bin)
        assert [row[c] for c in PRICE] == one_hot(8, p_bin)


def test_the_twelve_net_cases_together_add_up(lake, capsys):
    sample = run_net_cases(lake, capsys, NET_CASES)
    for name in ("weekly", "monthly"):
        rows = table(lake, name, sample)
        assert sum(r["events"] for r in rows) == 12
        assert sum(r["ge_cost"] for r in rows) == 9
        n_total = [sum(r[c] for r in rows) for c in NET]
        p_total = [sum(r[c] for r in rows) for c in PRICE]
        assert {i: v for i, v in enumerate(n_total) if v} == {
            0: 1, 1: 1, 3: 1, 6: 2, 8: 2, 9: 1, 12: 1,
        }  # fmt: skip
        assert {i: v for i, v in enumerate(p_total) if v} == {
            0: 3, 1: 1, 2: 1, 3: 3, 5: 1,
        }  # fmt: skip
        for row in rows:
            assert sum(row[c] for c in NET) == row["ge_cost"]
            assert sum(row[c] for c in PRICE) == row["ge_cost"]
            # Cruce de orden: con neto ≥ k nunca hay más que con ge_cost ni que con osv ≥ k.
            for k in range(BINS):
                net_ge = sum(row[c] for c in NET[k:])
                assert net_ge <= row["ge_cost"]
                assert net_ge <= sum(row[c] for c in B[k:])


def test_the_new_columns_come_after_b24_and_the_old_ones_do_not_move(lake, capsys):
    sample = run_net_cases(lake, capsys, NET_CASES[:3])
    names = pq.read_table(out_dir(lake, sample) / "weekly.parquet").schema.names
    assert names[:10] == [
        "theta", "week", "direction", "events", "no_os", "ge_cost", "ge_fee",
        "osv_sum", "osv_sq_sum", "net_osv_sum",
    ]  # fmt: skip
    assert names[10:] == B + NET + PRICE
    schema = pq.read_table(out_dir(lake, sample) / "weekly.parquet").schema
    assert all(schema.field(c).type == pa.int64() for c in NET + PRICE)
    files = pq.read_table(out_dir(lake, sample) / "files.parquet").schema.names
    assert files == [
        "theta", "year", "month", "events", "no_os", "osv_mismatch", "chain_pairs",
        "same_dir_pairs",
    ]  # fmt: skip


def test_the_meta_has_the_net_and_price_edges(lake, capsys):
    sample = run_net_cases(lake, capsys, NET_CASES)
    meta = json.loads((out_dir(lake, sample) / "meta.json").read_text())
    assert meta["net_bins"] == 25 and meta["net_edges"] == meta["osv_edges"]
    assert len(meta["net_edges"]) == 24
    assert meta["price_bins"] == 8
    assert meta["price_edges"] == [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02]
    assert meta["min_theta"] is None
    for name in ("weekly", "monthly"):
        part = meta["tables"][name]
        assert part["net_bins"] == part["price_bins"] == part["ge_cost"] == 9


def test_net_types_fit_decimal128_with_prices_up_to_126000():
    module = load()
    params = module.Params(Decimal("0.01"), Decimal(COST), Decimal(FEE))
    price = pa.decimal128(18, 8)
    top = Decimal("126000.00000001")
    conf = pa.chunked_array([pa.array([top, top], price)])
    ext = pa.chunked_array([pa.array([Decimal("126000.00000002"), Decimal(1)], price)])
    up = pa.chunked_array([pa.array([True, False])])
    net = module.net_after_cost(conf, ext, up, params)
    assert net.type == pa.decimal128(30, 16)
    ref = pa.chunked_array([pa.array([Decimal(126000), Decimal(126000)], price)])
    unit = module.pc.multiply(ref, params.theta_scalar)
    assert unit.type.precision + 3 <= 38  # borde (5, 3) × unit no pasa de 38 dígitos
    # Subida: sin cubrir el costo, el neto es negativo (tramo 0 sin desborde). Bajada hasta 1: neto grande.
    assert module.net_bin(net, unit).to_pylist() == [0, 24]
    assert module.price_bin(net, conf).to_pylist() == [0, 7]


def test_net_edges_are_inclusive_exactly_at_the_edge():
    module = load()
    params = module.Params(Decimal("0.01"), Decimal(COST), Decimal(FEE))
    price = pa.decimal128(18, 8)
    conf = pa.chunked_array([pa.array([Decimal(20200)] * 2, price)])
    up = pa.chunked_array([pa.array([True, True])])
    # neto = 2 es 0,01 umbrales justo; 0,00000001 menos queda en el tramo 0.
    ext = pa.chunked_array(
        [pa.array([Decimal("20242.4404"), Decimal("20242.44039999")], price)]
    )
    unit = module.pc.multiply(
        pa.chunked_array([pa.array([Decimal(20000)] * 2, price)]), params.theta_scalar
    )
    net = module.net_after_cost(conf, ext, up, params)
    assert module.net_bin(net, unit).to_pylist() == [1, 0]


def test_net_bins_that_do_not_add_up_to_ge_cost_write_no_meta(
    lake, capsys, monkeypatch
):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    module = load()
    original = module.count_group

    def lose_a_net_bin(events, params):
        counts = original(events, params)
        for cell in counts.weekly.values():
            for i in range(module.N_START, module.P_START):
                if cell[i]:
                    cell[i] -= 1
                    break
        return counts

    monkeypatch.setattr(module, "count_group", lose_a_net_bin)
    code = module.main(args(lake))
    assert code == 1
    assert "no suman ge_cost" in capsys.readouterr().out
    assert not (out_dir(lake, "2021-03_2021-03") / "meta.json").exists()


def test_price_bins_that_do_not_add_up_to_ge_cost_write_no_meta(
    lake, capsys, monkeypatch
):
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    module = load()
    original = module.count_group

    def lose_a_price_bin(events, params):
        counts = original(events, params)
        for cell in counts.monthly.values():
            for i in range(module.P_START, module.CELL):
                if cell[i]:
                    cell[i] -= 1
                    break
        return counts

    monkeypatch.setattr(module, "count_group", lose_a_price_bin)
    code = module.main(args(lake))
    assert code == 1
    assert "los tramos p de monthly" in capsys.readouterr().out
    assert not (out_dir(lake, "2021-03_2021-03") / "meta.json").exists()


def test_min_theta_reads_only_the_thetas_strictly_above_it(lake, capsys):
    write_catalog(lake, ("0.00200000", "0.00209867"))
    for theta in ("0.00200000", "0.00209867"):
        write_events(lake / "l2", "2021-03", CASES_EVENTS(), theta=theta)
    code, text = census(lake, capsys, "--min-theta", "0.002")
    assert code == 0
    assert last_line(text)["thetas"] == "1" and last_line(text)["archivos"] == "1"
    for name in ("weekly", "monthly", "files"):
        assert {r["theta"] for r in table(lake, name, "2021-03_2021-03")} == {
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
    write_events(lake / "l2", "2021-03", CASES_EVENTS())
    code, text = census(lake, capsys, "--min-theta", "0.5")
    assert code == 1 and "ningún θ" in text
    assert not (lake / "analysis").exists()


@pytest.mark.parametrize("value", ["1", "-0.1", "abc", "nan", "inf"])
def test_a_bad_min_theta_is_a_usage_error(lake, value):
    with pytest.raises(SystemExit) as stop:
        load().main(args(lake, "--min-theta", value))
    assert stop.value.code == 2
