"""`l2_threshold_window.py` contra un lago local de L2 hecho a mano (ITSC-435).

Cada `events.parquet` solo trae las siete columnas que lee la sonda. Un evento se escribe como
`(R, C, E, d, ref_id, conf_id, ext_id)` y los row groups se fijan con una lista de tamaños.

θ A = 0,1 (enero, febrero, abril y mayo; marzo falta). Rθ es el décimo de R.

    mes 2023-01, row groups de 2 y 2 (RG0 = e1, e2; RG1 = e3, e4)
      evento  R    C    E    d   ids          tmv      excess
      e1     100  110  110   +1  1,5,5        1        0          sin overshoot
      e2     110   80   70   -1  5,8,9        40/11    30/11 - 1
      e3      70   79   84   +1  9,12,14      2        9/7 - 1
      e4      84  75.6 75.6  -1  14,20,20     1        0          sin overshoot
    tmv_min = 1; tmv_mean = (1 + 40/11 + 2 + 1) / 4; excess_mean = (19/11 + 2/7) / 4; no_os = 2.
    `excess` mayor que 0,10, 0,25, 0,50 y 1: e2 y e3 pasan 0,10 y 0,25; solo e2 pasa 0,50 y 1.
    Pares: e1→e2 -30/11; e2→e3 +0,125 (cruza row groups); e3→e4 -3,4/7,9; e4→f1 -1 (cruza meses).

    mes 2023-02, un row group
      f1      75,6   83,16   83,16   +1  20,25,25
      f2      83,16  74,844  74,844  -1  25,30,30
    El par f1→f2 vale -1. f2 no tiene par con abril: marzo falta, aunque los ids encadenan.

    mes 2023-04: g1 (90, 99, 99, +1, ids 30,40,40). Su par con h1 rompe la cadena (41 ≠ 40).
    mes 2023-05, un row group por evento: h1 (99, 108,9, 108,9, +1, 41,50,50) y
      h2 (108,9, 98,01, 98,01, -1, 55,60,60): 55 ≠ 50, otra cadena rota, esta dentro del mes.

θ B = 0,5 (enero y marzo). Rθ es la mitad de R.

    mes 2023-01: serie que alterna con follow = -1 en todos sus pares (reversión). Row groups 3 y 2.
      s1 (100, 150, 150, +1) s2 (150, 75, 75, -1) s3 (75, 112,5, 112,5, +1)
      s4 (112,5, 56,25, 56,25, -1) s5 (56,25, 84,375, 84,375, +1); sin overshoot, tmv = 1.
    mes 2023-03: serie que alterna con follow positivo (continuación). Row groups de 2 y 2.
      t1 (100, 150, 400, +1) t2 (400, 200, 100, -1) t3 (100, 150, 400, +1) t4 (400, 200, 100, -1)
      tmv = 6, 1,5, 6, 1,5; follow = 50/75, 50/100, 50/75.
"""

import csv
import importlib.util
import math
import re
import statistics
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
SERIES = "provider=binance/market=spot/asset=BTCUSDT"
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
    ]
)
LAST_LINE = re.compile(
    r"threshold window: thetas=(?P<thetas>\d+) archivos=(?P<archivos>\d+) "
    r"faltantes=(?P<faltantes>\d+) eventos=(?P<eventos>\d+) pared_s=(?P<pared>\S+)$"
)

A_2023_01 = [
    (100, 110, 110, 1, 1, 5, 5),
    (110, 80, 70, -1, 5, 8, 9),
    (70, 79, 84, 1, 9, 12, 14),
    ("84", "75.6", "75.6", -1, 14, 20, 20),
]
A_2023_02 = [
    ("75.6", "83.16", "83.16", 1, 20, 25, 25),
    ("83.16", "74.844", "74.844", -1, 25, 30, 30),
]
A_2023_04 = [(90, 99, 99, 1, 30, 40, 40)]
A_2023_05 = [
    (99, "108.9", "108.9", 1, 41, 50, 50),
    ("108.9", "98.01", "98.01", -1, 55, 60, 60),
]
B_2023_01 = [
    (100, 150, 150, 1, 1, 2, 2),
    (150, 75, 75, -1, 2, 3, 3),
    (75, "112.5", "112.5", 1, 3, 4, 4),
    ("112.5", "56.25", "56.25", -1, 4, 5, 5),
    ("56.25", "84.375", "84.375", 1, 5, 6, 6),
]
B_2023_03 = [
    (100, 150, 400, 1, 1, 2, 6),
    (400, 200, 100, -1, 6, 7, 10),
    (100, 150, 400, 1, 10, 11, 15),
    (400, 200, 100, -1, 15, 16, 20),
]


def load():
    spec = importlib.util.spec_from_file_location(
        "l2_threshold_window", SCRIPTS / "l2_threshold_window.py"
    )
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
            columns = list(zip(*chunk, strict=True)) if chunk else [()] * 7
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
                    },
                    schema=SCHEMA,
                )
            )
    return path


def write_catalog(root: Path, thetas=THETAS) -> None:
    numbers = [int(float(t) * 10**8 + 0.5) for t in thetas]
    (root / "thetas.yaml").write_text(
        "scale: 100000000\nthetas:\n" + "".join(f"  - {n}\n" for n in numbers)
    )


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


def window(lake: Path, capsys, *extra: str) -> tuple[int, str, dict]:
    out = lake / "salida" / "l2_threshold_window.csv"
    code = load().main(
        [
            "--catalog",
            str(lake / "thetas.yaml"),
            "--events-root",
            str(lake / "l2"),
            "--out",
            str(out),
            *extra,
        ]
    )
    text = capsys.readouterr().out
    rows = list(csv.DictReader(out.open())) if out.exists() else []
    return code, text, {(r["theta"], r["month"]): r for r in rows}


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def num(row: dict, name: str) -> float:
    return float(row[name])


def check_counts(row: dict, **expected: int) -> None:
    for name, value in expected.items():
        assert row[name] == str(value), name


def test_month_a_january_matches_the_hand_computed_values(lake, capsys):
    code, _, rows = window(lake, capsys)
    assert code == 0
    row = rows[A, "2023-01"]
    check_counts(
        row,
        events=4,
        no_os=2,
        excess_gt_10=2,
        excess_gt_25=2,
        excess_gt_50=1,
        excess_gt_100=1,
        pairs=4,
        follow_neg=3,
        chain_breaks=0,
    )
    assert num(row, "tmv_min") == pytest.approx(1.0)
    assert num(row, "tmv_mean") == pytest.approx((1 + 40 / 11 + 2 + 1) / 4)
    assert num(row, "excess_mean") == pytest.approx((19 / 11 + 2 / 7) / 4)
    # El par e2→e3 cruza row groups; el e4→f1 cruza meses y se cuenta en enero.
    follows = [-30 / 11, 0.125, -3.4 / 7.9, -1.0]
    assert num(row, "follow_mean") == pytest.approx(statistics.mean(follows))
    assert num(row, "follow_se") == pytest.approx(
        statistics.stdev(follows) / math.sqrt(4)
    )


def test_a_pair_that_crosses_months_counts_in_the_month_of_the_first_event(
    lake, capsys
):
    _, _, rows = window(lake, capsys)
    # febrero trae el par f1→f2 y nada más: el par e4→f1 se quedó en enero.
    row = rows[A, "2023-02"]
    check_counts(row, events=2, no_os=2, pairs=1, follow_neg=1, chain_breaks=0)
    assert num(row, "follow_mean") == pytest.approx(-1.0)
    assert row["follow_se"] == ""  # un solo par: sin desviación


def test_an_event_without_overshoot_has_zero_excess_and_tmv_one(lake, capsys):
    _, _, rows = window(lake, capsys)
    row = rows[A, "2023-02"]
    assert num(row, "tmv_min") == pytest.approx(1.0)
    assert num(row, "tmv_mean") == pytest.approx(1.0)
    assert num(row, "excess_mean") == pytest.approx(0.0, abs=1e-12)
    check_counts(row, excess_gt_10=0, excess_gt_25=0, excess_gt_50=0, excess_gt_100=0)


def test_a_missing_month_in_the_middle_leaves_no_pair_even_if_the_ids_chain(
    lake, capsys
):
    code, text, rows = window(lake, capsys)
    assert code == 0
    assert (A, "2023-03") not in rows
    # febrero termina en el id 30 y abril arranca en el 30: la cadena es buena, pero falta marzo.
    check_counts(rows[A, "2023-02"], pairs=1, chain_breaks=0)
    check_counts(rows[A, "2023-04"], events=1, pairs=0)
    assert rows[A, "2023-04"]["follow_mean"] == ""
    assert (
        last_line(text)["faltantes"] == "4"
    )  # A sin marzo; B sin febrero, abril ni mayo


def test_a_broken_chain_adds_to_chain_breaks_and_stays_out_of_follow(lake, capsys):
    _, _, rows = window(lake, capsys)
    # abril: su par con mayo rompe la cadena (41 ≠ 40) y se cuenta en abril.
    check_counts(rows[A, "2023-04"], pairs=0, follow_neg=0, chain_breaks=1)
    # mayo: h1→h2 rompe la cadena dentro del mes, entre dos row groups (55 ≠ 50).
    check_counts(rows[A, "2023-05"], events=2, pairs=0, follow_neg=0, chain_breaks=1)
    assert rows[A, "2023-05"]["follow_mean"] == ""


def test_an_alternating_series_with_reversion_has_follow_minus_one(lake, capsys):
    _, _, rows = window(lake, capsys)
    row = rows[B, "2023-01"]
    check_counts(row, events=5, no_os=5, pairs=4, follow_neg=4, chain_breaks=0)
    assert num(row, "follow_mean") == pytest.approx(-1.0)
    assert num(row, "follow_se") == pytest.approx(0.0, abs=1e-12)
    assert num(row, "tmv_mean") == pytest.approx(1.0)


def test_an_alternating_series_with_continuation_has_positive_follow(lake, capsys):
    _, _, rows = window(lake, capsys)
    row = rows[B, "2023-03"]
    check_counts(row, events=4, no_os=0, pairs=3, follow_neg=0, chain_breaks=0)
    follows = [50 / 75, 50 / 100, 50 / 75]
    assert num(row, "follow_mean") == pytest.approx(statistics.mean(follows))
    assert num(row, "follow_se") == pytest.approx(
        statistics.stdev(follows) / math.sqrt(3)
    )
    assert num(row, "tmv_min") == pytest.approx(1.5)
    assert num(row, "tmv_mean") == pytest.approx((6 + 1.5 + 6 + 1.5) / 4)


def test_the_last_line_and_the_per_month_lines(lake, capsys):
    code, text, rows = window(lake, capsys)
    assert code == 0
    assert last_line(text) | {"pared": ""} == {
        "thetas": "2",
        "archivos": "6",
        "faltantes": "4",
        "eventos": "18",
        "pared": "",
    }
    assert len(rows) == 6
    lines = [x for x in text.splitlines() if x.startswith("θ=")]
    assert [x.split()[:2] for x in lines] == [
        [f"θ={t}", m]
        for t, m in (
            (A, "2023-01"),
            (A, "2023-02"),
            (A, "2023-04"),
            (A, "2023-05"),
            (B, "2023-01"),
            (B, "2023-03"),
        )
    ]
    assert all(
        f"{name}=" in lines[0]
        for name in [
            "events",
            "no_os",
            "tmv_min",
            "tmv_mean",
            "excess_mean",
            "excess_gt_10",
            "excess_gt_25",
            "excess_gt_50",
            "excess_gt_100",
            "pairs",
            "follow_mean",
            "follow_se",
            "follow_neg",
            "chain_breaks",
        ]
    )


def test_to_still_closes_the_last_pair_with_the_first_event_of_the_next_month(
    lake, capsys
):
    """H3: con `--to` el mes siguiente se lee solo por su primer evento y no emite fila."""
    code, _, rows = window(lake, capsys, "--to", "2023-01")
    assert code == 0
    _, _, full = window(lake, capsys)
    assert rows[A, "2023-01"] == full[A, "2023-01"]
    check_counts(rows[A, "2023-01"], events=4, pairs=4, follow_neg=3)
    assert (A, "2023-02") not in rows
    # B no tiene febrero: su último mes del rango sigue sin par, con o sin `--to`.
    check_counts(rows[B, "2023-01"], pairs=4)


def test_the_first_event_of_the_next_month_is_queued_right_after_the_files_of_its_theta(
    lake, capsys
):
    """H4: el pool es FIFO; el `read_first` de θ1 va antes del primer `read_file` de θ2."""
    module = load()
    calls = []
    read_file, read_first = module.read_file, module.read_first

    def recording_read_file(fs, path, theta):
        calls.append(("file", theta, path.split("month=")[1].split("/")[0]))
        return read_file(fs, path, theta)

    def recording_read_first(fs, path):
        calls.append(("first", path.split("theta=")[1].split("/")[0], "02"))
        return read_first(fs, path)

    module.read_file = recording_read_file
    module.read_first = recording_read_first
    out = lake / "salida" / "orden.csv"
    code = module.main(
        [
            "--catalog",
            str(lake / "thetas.yaml"),
            "--events-root",
            str(lake / "l2"),
            "--out",
            str(out),
            "--to",
            "2023-01",
            "--readers",
            "1",
        ]
    )
    capsys.readouterr()
    assert code == 0
    assert calls == [
        ("file", Decimal(A), "01"),
        ("first", A, "02"),
        ("file", Decimal(B), "01"),
    ]


def test_to_at_a_missing_next_month_leaves_the_last_month_without_pair(lake, capsys):
    code, _, rows = window(lake, capsys, "--to", "2023-02")
    assert code == 0
    # Marzo de A falta: febrero no tiene par, aunque los ids encadenen con abril.
    check_counts(rows[A, "2023-02"], pairs=1)


def test_from_starts_at_the_given_month(lake, capsys):
    code, text, rows = window(lake, capsys, "--from", "2023-02")
    assert code == 0
    assert (A, "2023-01") not in rows and (B, "2023-01") not in rows
    check_counts(rows[A, "2023-02"], pairs=1)
    assert last_line(text)["archivos"] == "4"


def test_an_unreadable_file_is_missing_and_closes_the_month_before_it_without_a_pair(
    lake, capsys
):
    events_path(lake / "l2", A, "2023-02").write_bytes(b"no es parquet")
    code, text, rows = window(lake, capsys)
    assert code == 0
    assert "FALLO" in text and "2023-02" in text
    assert (A, "2023-02") not in rows
    check_counts(rows[A, "2023-01"], pairs=3, follow_neg=2)  # sin el par e4→f1
    assert last_line(text)["archivos"] == "5"
    assert last_line(text)["faltantes"] == "5"


def test_a_file_without_events_has_a_zero_row_and_gives_no_pair(lake, capsys):
    write_events(lake / "l2", A, "2023-02", [], [0])
    code, _, rows = window(lake, capsys)
    assert code == 0
    row = rows[A, "2023-02"]
    check_counts(row, events=0, no_os=0, pairs=0, chain_breaks=0)
    assert row["tmv_min"] == row["tmv_mean"] == row["follow_mean"] == ""
    check_counts(rows[A, "2023-01"], pairs=3)


def test_the_same_result_with_1_reader_and_with_8(lake, capsys):
    results = {}
    for readers in ("1", "8"):
        code, text, rows = window(lake, capsys, "--readers", readers)
        assert code == 0
        deterministic = [
            x for x in text.splitlines() if "pared_s" not in x and "readers=" not in x
        ]
        results[readers] = (deterministic, rows)
    assert results["1"] == results["8"]


def test_a_theta_outside_the_catalog_is_ignored_and_one_without_files_is_all_missing(
    lake, capsys
):
    write_events(
        lake / "l2", "0.30000000", "2023-02", A_2023_04, [1]
    )  # fuera del catálogo
    write_catalog(lake, (*THETAS, "0.20000000"))  # en el catálogo, sin archivos
    code, text, rows = window(lake, capsys)
    assert code == 0
    assert not any(theta in ("0.30000000", "0.20000000") for theta, _ in rows)
    assert last_line(text)["thetas"] == "2"
    assert last_line(text)["faltantes"] == "9"  # los 4 de antes y los 5 meses de θ=0,2


def test_without_files_it_exits_with_1_and_still_ends_with_the_last_line(
    tmp_path, capsys
):
    (tmp_path / "l2").mkdir()
    write_catalog(tmp_path)
    code, text, _ = window(tmp_path, capsys)
    assert code == 1
    assert {k: v for k, v in last_line(text).items() if k != "pared"} == {
        "thetas": "0",
        "archivos": "0",
        "faltantes": "0",
        "eventos": "0",
    }


def test_a_missing_catalog_fails_with_1(lake, capsys):
    (lake / "thetas.yaml").unlink()
    code, text, rows = window(lake, capsys)
    assert code == 1
    assert "FALLO" in text and not rows


def test_a_null_in_a_column_makes_the_file_missing(lake, capsys):
    path = events_path(lake / "l2", A, "2023-04")
    table = pa.table(
        {
            "reference_price": pa.array([Decimal(90), None], DEC),
            "confirm_price": pa.array([Decimal(99)] * 2, DEC),
            "extreme_price": pa.array([Decimal(99)] * 2, DEC),
            "reference_agg_trade_id": pa.array([30, 40], pa.int64()),
            "confirm_agg_trade_id": pa.array([40, 50], pa.int64()),
            "extreme_agg_trade_id": pa.array([40, 50], pa.int64()),
            "direction": pa.array([1, -1], pa.int8()),
        }
    )
    pq.write_table(table, path)
    code, text, rows = window(lake, capsys)
    assert code == 0
    assert "FALLO" in text and "nulos" in text
    assert (A, "2023-04") not in rows


@pytest.mark.parametrize(
    "extra",
    [
        ("--from", "2023-1"),
        ("--to", "2023-13"),
        ("--from", "2023-03", "--to", "2023-01"),
        ("--readers", "0"),
    ],
)
def test_bad_arguments_are_usage_errors(lake, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        window(lake, capsys, *extra)
    assert exc.value.code == 2


def test_without_arguments_and_without_project_it_is_a_usage_error(monkeypatch, capsys):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    with pytest.raises(SystemExit) as exc:
        load().main([])
    assert exc.value.code == 2


def test_the_tail_between_row_groups_is_one_row_that_does_not_share_buffers():
    """H1: la cola no retiene el row group entero, solo una fila de tres columnas."""
    module = load()
    size = 10_000
    cols = {
        "reference_price": pa.array([Decimal(1)] * size, DEC),
        "confirm_price": pa.array([Decimal(i + 1) for i in range(size)], DEC),
        "extreme_price": pa.array([Decimal(1)] * size, DEC),
        "reference_agg_trade_id": pa.array(range(size), pa.int64()),
        "confirm_agg_trade_id": pa.array(range(size), pa.int64()),
        "extreme_agg_trade_id": pa.array(range(size), pa.int64()),
        "direction": pa.array([1] * size, pa.int8()),
    }
    tail = module.last_row(cols, size)
    assert set(tail) == {"confirm_price", "direction", "extreme_agg_trade_id"}
    assert [len(tail[k]) for k in tail] == [1, 1, 1]
    assert tail["confirm_price"][0].as_py() == Decimal(size)
    held = sum(b.size for array in tail.values() for b in array.buffers() if b)
    assert held < 100, held


def test_excess_counts_are_exact_at_the_cut(tmp_path, capsys):
    """H2: R=100, θ=0,1: C=111 está justo en el corte 0,10 y no cuenta; en float sí contaba."""
    root = tmp_path / "l2"
    events = [
        (100, 111, 111, 1, 1, 2, 2),  # excess 0,10 exacto
        (100, "111.00000001", "111.00000001", 1, 3, 4, 4),  # apenas sobre 0,10
        (100, "112.5", "112.5", 1, 5, 6, 6),  # excess 0,25 exacto
        (100, 120, 120, 1, 7, 8, 8),  # excess 1 exacto
        (100, 130, 130, 1, 9, 10, 10),  # excess 2: sobre todos los cortes
    ]
    write_events(root, A, "2023-01", events, [5])
    write_catalog(tmp_path, (A,))
    code, _, rows = window(tmp_path, capsys)
    assert code == 0
    row = rows[A, "2023-01"]
    check_counts(
        row, events=5, excess_gt_10=4, excess_gt_25=2, excess_gt_50=2, excess_gt_100=1
    )
