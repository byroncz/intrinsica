"""`l2_window_daily.py` contra un lago local de L2 hecho a mano (ITSC-438).

Es el lago de `test_l2_threshold_window.py` con `confirm_time` en cada evento. Un evento se escribe
como `(R, C, E, d, ref_id, conf_id, ext_id, confirm_time)`; los row groups se fijan con una lista
de tamaños. Cada número esperado se calculó a mano, sin pasar por el script.

θ A = 0,1 (enero, febrero, abril y mayo; marzo falta). Rθ es el décimo de R.

    mes 2023-01, row groups de 2 y 2 (RG0 = e1, e2; RG1 = e3, e4)
      evento  R    C    E    d   ids       tmv      excess      confirm_time (UTC)
      e1     100  110  110   +1  1,5,5     1        0           01-10 12:00:00  sin overshoot
      e2     110   80   70   -1  5,8,9     40/11    30/11 - 1   01-10 23:59:59
      e3      70   79   84   +1  9,12,14   2        2/7         01-11 00:00:01
      e4      84  75.6 75.6  -1  14,20,20  1        0           01-30 08:00:00  sin overshoot
    Pares: e1→e2 -30/11; e2→e3 +1/8 (cruza row groups y la medianoche: se cuenta el 01-10);
    e3→e4 -3,4/7,9; e4→f1 -1 (cruza meses, se cuenta el 01-30).

    mes 2023-02, un row group
      f1      75,6   83,16   83,16   +1  20,25,25   confirm_time 01-31 23:59:59: es de enero
      f2      83,16  74,844  74,844  -1  25,30,30   confirm_time 02-02 10:00:00
    f1 está en el archivo de febrero y confirma el 31 de enero: su día es el 01-31. El par f1→f2
    vale -1 y se cuenta el 01-31. f2 no tiene par con abril: marzo falta, aunque los ids encadenan.

    mes 2023-04: g1 (90, 99, 99, +1, ids 30,40,40; 04-05 10:00). Su par con h1 rompe la cadena
      (41 ≠ 40) y se cuenta el 04-05.
    mes 2023-05, un row group por evento: h1 (99, 108,9, 108,9, +1, 41,50,50; 05-03 09:00) y
      h2 (108,9, 98,01, 98,01, -1, 55,60,60; 05-03 09:30): 55 ≠ 50, otra cadena rota, dentro del mes.

θ B = 0,5 (enero y marzo). Rθ es la mitad de R.

    mes 2023-01: serie que alterna con follow = -1 en todos sus pares (reversión). Row groups 3 y 2.
      s1 (100, 150, 150, +1) 01-02 10:00   s2 (150, 75, 75, -1) 01-02 11:00
      s3 (75, 112,5, 112,5, +1) 01-03 00:30   s4 (112,5, 56,25, 56,25, -1) 01-03 01:30
      s5 (56,25, 84,375, 84,375, +1) 01-04 02:00; sin overshoot, tmv = 1.
    mes 2023-03: serie que alterna con follow positivo (continuación), todo el 03-15. Row groups 2 y 2.
      t1 (100, 150, 400, +1) t2 (400, 200, 100, -1) t3 (100, 150, 400, +1) t4 (400, 200, 100, -1)
      tmv = 6, 1,5, 6, 1,5; follow = 50/75, 50/100, 50/75.
"""

import csv
import importlib.util
import json
import math
import re
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
SERIES = "provider=binance/market=spot/asset=BTCUSDT"
OUT = "l2/provider=binance/market=spot/asset=BTCUSDT/threshold-window-daily"
THETAS = ("0.10000000", "0.50000000")
A, B = THETAS
DEC = pa.decimal128(18, 8)
SCHEMA = pa.schema(
    [
        ("reference_price", DEC),
        ("confirm_price", DEC),
        ("extreme_price", DEC),
        ("reference_agg_trade_id", pa.int64()),
        ("confirm_agg_trade_id", pa.int64()),
        ("extreme_agg_trade_id", pa.int64()),
        ("direction", pa.int8()),
        ("confirm_time", pa.int64()),
    ]
)
LAST_LINE = re.compile(
    r"window daily: thetas=(?P<thetas>\d+) archivos=(?P<archivos>\d+) "
    r"faltantes=(?P<faltantes>\d+) eventos=(?P<eventos>\d+) pared_s=\d+\.\d$"
)
THETA_LINE = re.compile(
    r"θ=(?P<theta>\S+) archivos=(?P<archivos>\d+) faltantes=(?P<faltantes>\d+) "
    r"events=(?P<events>[\d,]+) no_os=(?P<no_os>[\d,]+) pairs=(?P<pairs>[\d,]+) "
    r"chain_breaks=(?P<chain_breaks>[\d,]+) dias=(?P<dias>[\d,]+)$"
)
COUNTS = (
    "events",
    "no_os",
    "excess_gt_10",
    "excess_gt_25",
    "excess_gt_50",
    "excess_gt_100",
    "pairs",
    "follow_neg",
    "chain_breaks",
)
FLOATS = ("tmv_sum", "excess_sum", "follow_sum", "follow_sq_sum")


def t(month: int, day: int, h=0, mi=0, s=0, year=2023) -> int:
    """`confirm_time` en µs UTC."""
    return int(datetime(year, month, day, h, mi, s, tzinfo=UTC).timestamp()) * 1_000_000


A_2023_01 = [
    (100, 110, 110, 1, 1, 5, 5, t(1, 10, 12)),
    (110, 80, 70, -1, 5, 8, 9, t(1, 10, 23, 59, 59)),
    (70, 79, 84, 1, 9, 12, 14, t(1, 11, 0, 0, 1)),
    ("84", "75.6", "75.6", -1, 14, 20, 20, t(1, 30, 8)),
]
A_2023_02 = [
    ("75.6", "83.16", "83.16", 1, 20, 25, 25, t(1, 31, 23, 59, 59)),
    ("83.16", "74.844", "74.844", -1, 25, 30, 30, t(2, 2, 10)),
]
A_2023_04 = [(90, 99, 99, 1, 30, 40, 40, t(4, 5, 10))]
A_2023_05 = [
    (99, "108.9", "108.9", 1, 41, 50, 50, t(5, 3, 9)),
    ("108.9", "98.01", "98.01", -1, 55, 60, 60, t(5, 3, 9, 30)),
]
B_2023_01 = [
    (100, 150, 150, 1, 1, 2, 2, t(1, 2, 10)),
    (150, 75, 75, -1, 2, 3, 3, t(1, 2, 11)),
    (75, "112.5", "112.5", 1, 3, 4, 4, t(1, 3, 0, 30)),
    ("112.5", "56.25", "56.25", -1, 4, 5, 5, t(1, 3, 1, 30)),
    ("56.25", "84.375", "84.375", 1, 5, 6, 6, t(1, 4, 2)),
]
B_2023_03 = [
    (100, 150, 400, 1, 1, 2, 6, t(3, 15, 10)),
    (400, 200, 100, -1, 6, 7, 10, t(3, 15, 10, 10)),
    (100, 150, 400, 1, 10, 11, 15, t(3, 15, 10, 20)),
    (400, 200, 100, -1, 15, 16, 20, t(3, 15, 10, 30)),
]


def load(name: str = "l2_window_daily"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def events_path(root: Path, theta: str, month: str) -> Path:
    year, number = month.split("-")
    base = root / SERIES / f"theta={theta}/year={year}/month={number}"
    return base / "events.parquet"


def write_events(root: Path, theta: str, month: str, events: list, groups: list[int]):
    """Un `events.parquet` con un row group por tamaño de `groups`."""
    path = events_path(root, theta, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert sum(groups) == len(events)
    position = 0
    with pq.ParquetWriter(path, SCHEMA) as writer:
        for size in groups:
            chunk = events[position : position + size]
            position += size
            columns = list(zip(*chunk, strict=True)) if chunk else [()] * 8
            writer.write_table(
                pa.table(
                    {
                        "reference_price": pa.array(
                            [Decimal(str(v)) for v in columns[0]], DEC
                        ),
                        "confirm_price": pa.array(
                            [Decimal(str(v)) for v in columns[1]], DEC
                        ),
                        "extreme_price": pa.array(
                            [Decimal(str(v)) for v in columns[2]], DEC
                        ),
                        "reference_agg_trade_id": pa.array(columns[4], pa.int64()),
                        "confirm_agg_trade_id": pa.array(columns[5], pa.int64()),
                        "extreme_agg_trade_id": pa.array(columns[6], pa.int64()),
                        "direction": pa.array(columns[3], pa.int8()),
                        "confirm_time": pa.array(columns[7], pa.int64()),
                    },
                    schema=SCHEMA,
                )
            )
    return path


def write_catalog(root: Path, thetas=THETAS) -> None:
    numbers = [int(float(x) * 10**8 + 0.5) for x in thetas]
    (root / "thetas.yaml").write_text(
        "scale: 100000000\nthetas:\n" + "".join(f"  - {n}\n" for n in numbers)
    )


@pytest.fixture(autouse=True)
def no_ops_env(monkeypatch):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    monkeypatch.delenv("IMAGE_VERSION", raising=False)


@pytest.fixture
def lake(tmp_path):
    root = tmp_path / "l2"
    write_events(root, A, "2023-01", A_2023_01, [2, 2])
    write_events(root, A, "2023-02", A_2023_02, [2])
    write_events(root, A, "2023-04", A_2023_04, [1])
    write_events(root, A, "2023-05", A_2023_05, [1, 1])
    write_events(root, B, "2023-01", B_2023_01, [3, 2])
    write_events(root, B, "2023-03", B_2023_03, [2, 2])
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


def window(lake: Path, capsys, *extra: str) -> tuple[int, str]:
    code = load().main(args(lake, *extra))
    return code, capsys.readouterr().out


def out_dir(lake: Path, sample: str = "2023-01_2023-05") -> Path:
    return lake / "analysis" / OUT / sample


def table(lake: Path, name: str, sample: str = "2023-01_2023-05") -> list[dict]:
    return pq.read_table(out_dir(lake, sample) / f"{name}.parquet").to_pylist()


def daily(lake: Path, sample: str = "2023-01_2023-05") -> dict[tuple[str, date], dict]:
    return {(r["theta"], r["day"]): r for r in table(lake, "daily", sample)}


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def check(row: dict, **expected) -> None:
    """Los conteos iguales y los flotantes aproximados."""
    for name, value in expected.items():
        if isinstance(value, float):
            assert row[name] == pytest.approx(value, abs=1e-12), name
        else:
            assert row[name] == value, name


def test_a_day_with_a_pair_across_row_groups_and_midnight_counts_it_on_the_first_day(
    lake, capsys
):
    code, _ = window(lake, capsys)
    assert code == 0
    rows = daily(lake)
    # e1 y e2: el par e1→e2 (-30/11) y el par e2→e3 (+1/8), que cruza row groups y la medianoche.
    follows = [-30 / 11, 0.125]
    check(
        rows[A, date(2023, 1, 10)],
        events=2,
        no_os=1,
        tmv_min=1.0,
        tmv_sum=1 + 40 / 11,
        excess_sum=30 / 11 - 1,
        excess_gt_10=1,
        excess_gt_25=1,
        excess_gt_50=1,
        excess_gt_100=1,
        pairs=2,
        follow_sum=sum(follows),
        follow_sq_sum=sum(f * f for f in follows),
        follow_neg=1,
        chain_breaks=0,
    )
    # e3 es del día siguiente y trae su propio par (e3→e4), no el de e2.
    check(
        rows[A, date(2023, 1, 11)],
        events=1,
        no_os=0,
        tmv_min=2.0,
        tmv_sum=2.0,
        excess_sum=2 / 7,
        excess_gt_10=1,
        excess_gt_25=1,
        excess_gt_50=0,
        excess_gt_100=0,
        pairs=1,
        follow_sum=-3.4 / 7.9,
        follow_sq_sum=(3.4 / 7.9) ** 2,
        follow_neg=1,
        chain_breaks=0,
    )


def test_an_event_without_overshoot_has_zero_excess_and_tmv_one(lake, capsys):
    window(lake, capsys)
    row = daily(lake)[A, date(2023, 1, 30)]  # e4
    check(row, events=1, no_os=1, tmv_min=1.0, tmv_sum=1.0, excess_sum=0.0)
    check(row, excess_gt_10=0, excess_gt_25=0, excess_gt_50=0, excess_gt_100=0)


def test_a_pair_that_crosses_months_counts_on_the_day_of_the_first_event(lake, capsys):
    window(lake, capsys)
    rows = daily(lake)
    # e4→f1 (-1) cierra el par de e4, el 01-30, aunque f1 esté en el archivo de febrero.
    check(rows[A, date(2023, 1, 30)], pairs=1, follow_sum=-1.0, follow_neg=1)
    check(rows[A, date(2023, 1, 30)], follow_sq_sum=1.0, chain_breaks=0)


def test_an_event_whose_confirm_time_is_in_another_month_than_its_file_goes_to_its_day(
    lake, capsys
):
    window(lake, capsys)
    rows = daily(lake)
    # f1 está en el archivo de 2023-02 y confirma el 2023-01-31; el par f1→f2 (-1) es de ese día.
    check(
        rows[A, date(2023, 1, 31)],
        events=1,
        no_os=1,
        pairs=1,
        follow_sum=-1.0,
        follow_neg=1,
    )
    # El 02-02 solo está f2, de modo que el archivo de febrero aporta dos días y ninguno el 02-01.
    check(rows[A, date(2023, 2, 2)], events=1, no_os=1, pairs=0, chain_breaks=0)
    assert (A, date(2023, 2, 1)) not in rows
    files = {(r["theta"], r["year"], r["month"]): r for r in table(lake, "files")}
    check(files[A, 2023, 2], events=2, no_os=2)  # el archivo de febrero tiene f1 y f2


def test_a_missing_month_in_the_middle_leaves_no_pair_even_if_the_ids_chain(
    lake, capsys
):
    code, text = window(lake, capsys)
    assert code == 0
    rows = daily(lake)
    # f2 termina en el id 30 y g1 arranca en el 30: la cadena es buena, pero falta marzo.
    check(rows[A, date(2023, 2, 2)], pairs=0, chain_breaks=0, follow_sum=0.0)
    assert not any(theta == A and day.month == 3 for (theta, day) in rows)
    assert (
        last_line(text)["faltantes"] == "4"
    )  # A sin marzo; B sin febrero, abril ni mayo


def test_a_broken_chain_adds_to_chain_breaks_on_the_day_of_the_first_and_stays_out(
    lake, capsys
):
    window(lake, capsys)
    rows = daily(lake)
    # abril: el par g1→h1 rompe la cadena (41 ≠ 40) y se cuenta el 04-05.
    check(rows[A, date(2023, 4, 5)], events=1, pairs=0, follow_neg=0, chain_breaks=1)
    # mayo: h1→h2 rompe la cadena dentro del mes, entre dos row groups (55 ≠ 50).
    check(
        rows[A, date(2023, 5, 3)],
        events=2,
        no_os=2,
        pairs=0,
        follow_sum=0.0,
        follow_neg=0,
        chain_breaks=1,
    )


def test_a_reversal_series_sums_to_minus_one_per_pair_across_two_days(lake, capsys):
    window(lake, capsys)
    rows = daily(lake)
    for day, events in ((date(2023, 1, 2), 2), (date(2023, 1, 3), 2)):
        check(
            rows[B, day],
            events=events,
            no_os=events,
            pairs=2,
            follow_sum=-2.0,
            follow_sq_sum=2.0,
            follow_neg=2,
            tmv_min=1.0,
            tmv_sum=float(events),
        )
    # s5 es el último del mes y B no tiene febrero: sin par.
    check(rows[B, date(2023, 1, 4)], events=1, pairs=0, chain_breaks=0)


def test_a_continuation_series_has_positive_follow_and_a_squared_sum(lake, capsys):
    window(lake, capsys)
    row = daily(lake)[B, date(2023, 3, 15)]
    follows = [50 / 75, 50 / 100, 50 / 75]
    check(
        row,
        events=4,
        no_os=0,
        tmv_min=1.5,
        tmv_sum=6 + 1.5 + 6 + 1.5,
        excess_sum=0.0,
        pairs=3,
        follow_sum=sum(follows),
        follow_sq_sum=sum(f * f for f in follows),
        follow_neg=0,
        chain_breaks=0,
    )


def test_the_daily_table_has_one_row_per_theta_and_day_with_events_in_order(
    lake, capsys
):
    window(lake, capsys)
    rows = table(lake, "daily")
    keys = [(r["theta"], r["day"]) for r in rows]
    assert keys == [
        (A, date(2023, 1, 10)),
        (A, date(2023, 1, 11)),
        (A, date(2023, 1, 30)),
        (A, date(2023, 1, 31)),
        (A, date(2023, 2, 2)),
        (A, date(2023, 4, 5)),
        (A, date(2023, 5, 3)),
        (B, date(2023, 1, 2)),
        (B, date(2023, 1, 3)),
        (B, date(2023, 1, 4)),
        (B, date(2023, 3, 15)),
    ]
    assert all(r["events"] > 0 for r in rows)
    assert list(pq.read_table(out_dir(lake) / "daily.parquet").column_names) == [
        "theta",
        "day",
        "events",
        "no_os",
        "tmv_min",
        "tmv_sum",
        "excess_sum",
        "excess_gt_10",
        "excess_gt_25",
        "excess_gt_50",
        "excess_gt_100",
        "pairs",
        "follow_sum",
        "follow_sq_sum",
        "follow_neg",
        "chain_breaks",
    ]


def test_the_files_table_has_one_row_per_file_read_including_empty_ones(lake, capsys):
    write_events(lake / "l2", A, "2023-04", [], [0])
    window(lake, capsys)
    rows = [
        (r["theta"], r["year"], r["month"], r["events"], r["no_os"])
        for r in table(lake, "files")
    ]
    assert rows == [
        (A, 2023, 1, 4, 2),
        (A, 2023, 2, 2, 2),
        (A, 2023, 4, 0, 0),
        (A, 2023, 5, 2, 2),
        (B, 2023, 1, 5, 5),
        (B, 2023, 3, 4, 0),
    ]


def test_the_two_tables_add_up_and_the_meta_is_written_last(lake, capsys, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proj-ops/results/exec-42/")
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9+abc")
    code, text = window(lake, capsys)
    assert code == 0
    meta = json.loads((out_dir(lake) / "meta.json").read_text())
    assert meta["script"] == "l2_window_daily.py"
    assert meta["ops_tools_version"] == "9.9.9+abc"
    assert meta["execution"] == "exec-42"
    assert meta["date"].endswith("+00:00")
    assert meta["months"] == {"from": "2023-01", "to": "2023-05"}
    assert meta["thetas"] == list(THETAS)
    assert meta["thetas_read"] == list(THETAS)
    assert meta["files_read"] == 6
    assert meta["events"] == 18
    assert meta["tables"] == {
        "daily": {
            "rows": 11,
            "events": 18,
            "no_os": 12,
            "pairs": 12,
            "chain_breaks": 2,
        },
        "files": {"rows": 6, "events": 18, "no_os": 12},
    }
    assert meta["missing_files"] == [
        {"theta": A, "month": "2023-03"},
        {"theta": B, "month": "2023-02"},
        {"theta": B, "month": "2023-04"},
        {"theta": B, "month": "2023-05"},
    ]
    assert text.index("ficha en") > text.index("daily.parquet")
    assert sorted(p.name for p in out_dir(lake).iterdir()) == [
        "daily.parquet",
        "files.parquet",
        "meta.json",
    ]


def test_the_last_line_and_one_line_per_theta(lake, capsys):
    code, text = window(lake, capsys)
    assert code == 0
    assert {k: v for k, v in last_line(text).items()} == {
        "thetas": "2",
        "archivos": "6",
        "faltantes": "4",
        "eventos": "18",
    }
    lines = [THETA_LINE.fullmatch(x) for x in text.splitlines() if x.startswith("θ=")]
    assert [m and m.groupdict() for m in lines] == [
        {
            "theta": A,
            "archivos": "4",
            "faltantes": "1",
            "events": "9",
            "no_os": "7",
            "pairs": "5",
            "chain_breaks": "2",
            "dias": "7",
        },
        {
            "theta": B,
            "archivos": "2",
            "faltantes": "3",
            "events": "9",
            "no_os": "5",
            "pairs": "7",
            "chain_breaks": "0",
            "dias": "4",
        },
    ]


def test_the_daily_rows_add_up_to_the_threshold_window_row_of_each_file_month(
    lake, capsys
):
    """Sobre el mismo lago, Σ de los días de un (θ, mes de archivo) = la fila de ITSC-435."""
    code, _ = window(lake, capsys)
    assert code == 0
    csv_path = lake / "salida" / "window.csv"
    assert (
        load("l2_threshold_window").main(
            [
                "--catalog",
                str(lake / "thetas.yaml"),
                "--events-root",
                str(lake / "l2"),
                "--out",
                str(csv_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    monthly = {(r["theta"], r["month"]): r for r in csv.DictReader(csv_path.open())}
    # El día 01-31 de A solo trae a f1, que está en el archivo de 2023-02.
    moved = {(A, date(2023, 1, 31)): "2023-02"}
    sums: dict[tuple[str, str], dict] = {}
    for (theta, day), row in daily(lake).items():
        month = moved.get((theta, day), f"{day.year}-{day.month:02d}")
        acc = sums.setdefault(
            (theta, month),
            {name: 0 for name in (*COUNTS, *FLOATS)} | {"tmv_min": math.inf},
        )
        for name in (*COUNTS, *FLOATS):
            acc[name] += row[name]
        acc["tmv_min"] = min(acc["tmv_min"], row["tmv_min"])
    assert sums.keys() == monthly.keys()
    for key, row in monthly.items():
        acc = sums[key]
        for name in COUNTS:
            assert str(acc[name]) == row[name], (key, name)
        events, pairs = acc["events"], acc["pairs"]
        assert acc["tmv_min"] == pytest.approx(float(row["tmv_min"]), abs=1e-9)
        assert acc["tmv_sum"] / events == pytest.approx(
            float(row["tmv_mean"]), abs=1e-9
        )
        assert acc["excess_sum"] / events == pytest.approx(
            float(row["excess_mean"]), abs=1e-9
        )
        if pairs:
            assert acc["follow_sum"] / pairs == pytest.approx(
                float(row["follow_mean"]), abs=1e-9
            )
        else:
            assert row["follow_mean"] == ""
        if pairs > 1:
            variance = (acc["follow_sq_sum"] - acc["follow_sum"] ** 2 / pairs) / (
                pairs - 1
            )
            assert math.sqrt(max(variance, 0.0) / pairs) == pytest.approx(
                float(row["follow_se"]), abs=1e-9
            )
        else:
            assert row["follow_se"] == ""


def test_the_same_result_with_1_reader_and_with_8(lake, capsys):
    results = {}
    for readers in ("1", "8"):
        code, text = window(
            lake, capsys, "--readers", readers, "--sample", f"r{readers}"
        )
        assert code == 0
        lines = [x for x in text.splitlines() if x.startswith("θ=")]
        results[readers] = (lines, table(lake, "daily", f"r{readers}"))
    assert results["1"] == results["8"]


def test_to_still_closes_the_last_pair_with_the_first_event_of_the_next_month(
    lake, capsys
):
    code, _ = window(lake, capsys, "--to", "2023-01", "--sample", "corto")
    assert code == 0
    short = daily(lake, "corto")
    window(lake, capsys)
    full = daily(lake)
    # Las filas de enero, incluido el par e4→f1 con f1 fuera del rango, son las de la corrida entera.
    assert short[A, date(2023, 1, 30)] == full[A, date(2023, 1, 30)]
    assert short[A, date(2023, 1, 30)]["pairs"] == 1
    assert (A, date(2023, 2, 2)) not in short
    # B no tiene febrero: su último día del rango sigue sin par.
    assert short[B, date(2023, 1, 4)]["pairs"] == 0


def test_from_starts_at_the_given_month_and_names_the_sample_after_the_range(
    lake, capsys
):
    code, text = window(lake, capsys, "--from", "2023-02")
    assert code == 0
    assert (out_dir(lake, "2023-02_2023-05") / "meta.json").exists()
    assert last_line(text)["archivos"] == "4"
    assert not any(
        day.month == 1 and day.day < 31 for (_, day) in daily(lake, "2023-02_2023-05")
    )


def test_an_unreadable_file_is_missing_and_leaves_the_month_before_without_a_pair(
    lake, capsys
):
    events_path(lake / "l2", A, "2023-02").write_bytes(b"no es parquet")
    code, text = window(lake, capsys)
    assert code == 0
    assert "FALLO" in text and "2023-02" in text
    rows = daily(lake)
    check(rows[A, date(2023, 1, 30)], pairs=0, chain_breaks=0)  # sin el par e4→f1
    assert last_line(text)["archivos"] == "5"
    assert last_line(text)["faltantes"] == "5"
    meta = json.loads((out_dir(lake) / "meta.json").read_text())
    assert {"theta": A, "month": "2023-02"} in meta["missing_files"]


def test_a_null_in_a_column_makes_the_file_missing(lake, capsys):
    path = events_path(lake / "l2", A, "2023-04")
    pq.write_table(
        pa.table(
            {
                "reference_price": pa.array([Decimal(90), None], DEC),
                "confirm_price": pa.array([Decimal(99)] * 2, DEC),
                "extreme_price": pa.array([Decimal(99)] * 2, DEC),
                "reference_agg_trade_id": pa.array([30, 40], pa.int64()),
                "confirm_agg_trade_id": pa.array([40, 50], pa.int64()),
                "extreme_agg_trade_id": pa.array([40, 50], pa.int64()),
                "direction": pa.array([1, -1], pa.int8()),
                "confirm_time": pa.array([t(4, 5), t(4, 6)], pa.int64()),
            }
        ),
        path,
    )
    code, text = window(lake, capsys)
    assert code == 0
    assert "FALLO" in text and "nulos" in text
    assert not any(day.month == 4 for (_, day) in daily(lake))


def test_excess_counts_are_exact_at_the_cut(tmp_path, capsys):
    """R=100, θ=0,1: C=111 está justo en el corte 0,10 y no cuenta; en float sí contaba."""
    root = tmp_path / "l2"
    events = [
        (100, 111, 111, 1, 1, 2, 2, t(1, 5, 1)),  # excess 0,10 exacto
        (
            100,
            "111.00000001",
            "111.00000001",
            1,
            3,
            4,
            4,
            t(1, 5, 2),
        ),  # apenas sobre 0,10
        (100, "112.5", "112.5", 1, 5, 6, 6, t(1, 5, 3)),  # excess 0,25 exacto
        (100, 120, 120, 1, 7, 8, 8, t(1, 5, 4)),  # excess 1 exacto
        (100, 130, 130, 1, 9, 10, 10, t(1, 5, 5)),  # excess 2: sobre todos los cortes
    ]
    write_events(root, A, "2023-01", events, [5])
    write_catalog(tmp_path, (A,))
    code, _ = window(tmp_path, capsys)
    assert code == 0
    row = daily(tmp_path, "2023-01_2023-01")[A, date(2023, 1, 5)]
    check(
        row, events=5, excess_gt_10=4, excess_gt_25=2, excess_gt_50=2, excess_gt_100=1
    )


def test_an_event_at_the_utc_midnight_goes_to_the_new_day(tmp_path, capsys):
    root = tmp_path / "l2"
    events = [
        (100, 110, 110, 1, 1, 2, 2, t(1, 5, 23, 59, 59) + 999_999),
        (110, 99, 99, -1, 2, 3, 3, t(1, 6)),
    ]
    write_events(root, A, "2023-01", events, [2])
    write_catalog(tmp_path, (A,))
    code, _ = window(tmp_path, capsys)
    assert code == 0
    rows = daily(tmp_path, "2023-01_2023-01")
    check(rows[A, date(2023, 1, 5)], events=1, pairs=1)
    check(rows[A, date(2023, 1, 6)], events=1, pairs=0)


def test_an_existing_meta_is_not_overwritten_and_nothing_is_read(
    lake, capsys, monkeypatch
):
    dest = out_dir(lake)
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text('{"previa": true}')
    module = load()
    monkeypatch.setattr(
        module, "read_file", lambda *_: pytest.fail("no debía leer ningún archivo")
    )
    code = module.main(args(lake))
    assert code == 2
    assert "ya existe" in capsys.readouterr().out
    assert sorted(p.name for p in dest.iterdir()) == ["meta.json"]
    assert json.loads((dest / "meta.json").read_text()) == {"previa": True}


def test_tables_that_do_not_add_up_leave_no_meta_and_exit_1(lake, capsys, monkeypatch):
    module = load()
    original = module.theta_tables

    def lossy(theta, days, per_file):
        tables = original(theta, days, per_file)
        tables["daily"] = tables["daily"].slice(1)  # pierde el primer día
        return tables

    monkeypatch.setattr(module, "theta_tables", lossy)
    code = module.main(args(lake))
    text = capsys.readouterr().out
    assert code == 1
    assert "las tablas no suman lo mismo" in text
    assert last_line(text)["eventos"] == "18"
    assert not (out_dir(lake) / "meta.json").exists()


def test_a_failed_write_exits_1_without_meta_and_still_prints_the_last_line(
    lake, capsys, monkeypatch
):
    module = load()

    def broken(*_):
        raise OSError("sin permiso")

    monkeypatch.setattr(module, "write_tables", broken)
    code = module.main(args(lake))
    text = capsys.readouterr().out
    assert code == 1
    assert "FALLO no se pudo escribir" in text
    assert last_line(text)["eventos"] == "18"
    assert not (out_dir(lake) / "meta.json").exists()


def test_without_files_it_exits_1_and_writes_nothing(tmp_path, capsys):
    (tmp_path / "l2").mkdir()
    write_catalog(tmp_path)
    code, text = window(tmp_path, capsys)
    assert code == 1
    assert "FALLO" in text
    assert not (tmp_path / "analysis").exists()


def test_all_files_unreadable_exits_1_without_meta(lake, capsys):
    for theta, month in (
        (A, "2023-01"),
        (A, "2023-02"),
        (A, "2023-04"),
        (A, "2023-05"),
        (B, "2023-01"),
        (B, "2023-03"),
    ):
        events_path(lake / "l2", theta, month).write_bytes(b"no es parquet")
    code, text = window(lake, capsys)
    assert code == 1
    assert last_line(text)["archivos"] == "0"
    assert not (out_dir(lake) / "meta.json").exists()


def test_a_missing_catalog_fails_with_1(lake, capsys):
    (lake / "thetas.yaml").unlink()
    code, text = window(lake, capsys)
    assert code == 1
    assert "FALLO" in text


def test_the_tail_between_row_groups_is_one_row_that_does_not_share_buffers():
    module = load()
    size = 10_000
    cols = {
        "confirm_price": pa.array([Decimal(i + 1) for i in range(size)], DEC),
        "extreme_agg_trade_id": pa.array(range(size), pa.int64()),
        "direction": pa.array([1] * size, pa.int8()),
        "day": pa.array([19_000] * size, pa.int64()),
    }
    tail = module.last_row(cols, size)
    assert set(tail) == {"confirm_price", "direction", "extreme_agg_trade_id", "day"}
    assert [len(tail[k]) for k in tail] == [1, 1, 1, 1]
    assert tail["confirm_price"][0].as_py() == Decimal(size)
    held = sum(b.size for array in tail.values() for b in array.buffers() if b)
    assert held < 200, held


@pytest.mark.parametrize(
    "extra",
    [
        ("--from", "2023-13"),
        ("--to", "2023-1"),
        ("--from", "2023-04", "--to", "2023-03"),
        ("--readers", "0"),
        ("--sample", "../fuera"),
        ("--sample", "."),
        ("--sample", ".."),
    ],
)
def test_bad_usage_exits_2(lake, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        window(lake, capsys, *extra)
    assert exc.value.code == 2


def test_without_roots_or_project_it_exits_2():
    with pytest.raises(SystemExit) as exc:
        load().main([])
    assert exc.value.code == 2
