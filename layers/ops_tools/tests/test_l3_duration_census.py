"""`l3_duration_census.py` contra un lago local de L2 y L3 hecho a mano (ITSC-439).

Cada evento del lago está elegido para probar un borde y cada número esperado se calculó antes, a
mano, sin pasar por el script. Los `events.parquet` y `summaries.parquet` se escriben con row groups
de 2 filas y los `path.parquet` con row groups de 3, para que los archivos de un mismo mes no
coincidan en row groups (el script une por clave, no por posición).

Tiempos en µs UTC. El 2023-03-01 fue miércoles: el lunes de esa semana es el 2023-02-27; el 6 de
marzo fue lunes, el 13 también y el 27 también.

Los eventos de θ0 en el archivo de 2023-03 (ref → confirmación → extremo; `cs` = `c_duration`,
`os` = `os_duration`, `ci` y `oi` = las fracciones ociosas):
  E1 (clave 100): 30 s + 30 s, sin silencios: cs=30 s, os=30 s. net = duration = 60 s.
  E2 (200): sin overshoot, confirmación de 28 800 s con un hueco de 6 h dentro: cs=28 800 s,
     ci=0,75 → descuenta 21 600 s. net = 7 200 s, justo el borde de un tramo.
  E3 (300): hueco pegado a la referencia de 10 s EXACTOS: no descuenta. 15 s + 5 s.
  E4 (400): hueco pegado a la referencia de 10 s + 1 µs: descuenta 10 000 001 µs. Sin overshoot.
  E5 (500): hueco pegado a la confirmación de 3 000 s y un overshoot con oi=0,5: descuenta 3 300 s.
  E7 (700): sin fila en `path.parquet`: `net_duration` nula.
  E10 (900): confirmación atómica (cs=0, ci nula), sin overshoot (os y oi nulos).
"""

import importlib.util
import json
import re
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
SERIES = "provider=binance/market=spot/asset=BTCUSDT"
CENSUS = "l3/provider=binance/market=spot/asset=BTCUSDT/duration-census"
THETAS = ("0.00010000", "0.00031313")
EVENT_COLUMNS = (
    "reference_time",
    "confirm_time",
    "extreme_time",
    "confirm_agg_trade_id",
    "extreme_agg_trade_id",
)
LAST_LINE = re.compile(
    r"duration census: thetas=(?P<thetas>\d+) archivos=(?P<archivos>\d+) "
    r"faltantes=(?P<faltantes>\d+) eventos=(?P<eventos>\d+) pared_s=\d+\.\d$"
)
S = 1_000_000
SAMPLE = "2023-03_2023-04"
FEB27, MAR6, MAR13, MAR27 = (
    date(2023, 2, 27),
    date(2023, 3, 6),
    date(2023, 3, 13),
    date(2023, 3, 27),
)


def load(name: str = "l3_duration_census"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def us(y, mo, d, h=0, mi=0, s=0, micro=0) -> int:
    moment = datetime(y, mo, d, h, mi, s, micro, tzinfo=UTC)
    return int(moment.timestamp()) * S + micro


def partition(root: Path, theta: str, month: str, name: str) -> Path:
    year, number = month.split("-")
    path = root / SERIES / f"theta={theta}/year={year}/month={number}/{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_events(root: Path, theta: str, month: str, events: list[tuple]) -> None:
    columns = list(zip(*events, strict=True)) if events else [[]] * len(EVENT_COLUMNS)
    table = pa.table(
        {
            n: pa.array(list(c), pa.int64())
            for n, c in zip(EVENT_COLUMNS, columns, strict=True)
        }
    )
    pq.write_table(table, partition(root, theta, month, "events"), row_group_size=2)


def write_summaries(root: Path, theta: str, month: str, rows: list[tuple]) -> None:
    """`(clave, c_duration, os_duration)` por fila."""
    keys, c, o = zip(*rows, strict=True)
    table = pa.table(
        {
            "confirm_agg_trade_id": pa.array(keys, pa.int64()),
            "c_duration": pa.array(c, pa.int64()),
            "os_duration": pa.array(o, pa.int64()),
        }
    )
    pq.write_table(table, partition(root, theta, month, "summaries"), row_group_size=2)


def write_path(
    root: Path, theta: str, month: str, rows: list[tuple], silence_us: str | None = None
) -> None:
    """`(clave, c_idle_fraction, os_idle_fraction)` por fila."""
    keys, c, o = zip(*rows, strict=True)
    table = pa.table(
        {
            "confirm_agg_trade_id": pa.array(keys, pa.int64()),
            "c_idle_fraction": pa.array(c, pa.float64()),
            "os_idle_fraction": pa.array(o, pa.float64()),
        }
    )
    if silence_us is not None:
        table = table.replace_schema_metadata({"silence_us": silence_us})
    pq.write_table(table, partition(root, theta, month, "path"), row_group_size=3)


def write_catalog(root: Path) -> None:
    numbers = [int(float(t) * 10**8 + 0.5) for t in THETAS]
    (root / "thetas.yaml").write_text(
        "scale: 100000000\nthetas:\n" + "".join(f"  - {n}\n" for n in numbers)
    )


# θ0, archivo 2023-03: (referencia, confirmación, extremo, clave de confirmación, clave del extremo).
MARCH_THETA0 = [
    # E1
    (us(2023, 3, 1, 10), us(2023, 3, 1, 10, 0, 30), us(2023, 3, 1, 10, 1), 100, 101),
    # E2
    (us(2023, 3, 2), us(2023, 3, 2, 8), us(2023, 3, 2, 8), 200, 200),
    # E3
    (
        us(2023, 3, 3, 12),
        us(2023, 3, 3, 12, 0, 15),
        us(2023, 3, 3, 12, 0, 20),
        300,
        301,
    ),
    # E4
    (
        us(2023, 3, 3, 13),
        us(2023, 3, 3, 13, 0, 15, 1),
        us(2023, 3, 3, 13, 0, 15, 1),
        400,
        400,
    ),
    # E5
    (us(2023, 3, 6), us(2023, 3, 6, 0, 0, 40), us(2023, 3, 6, 1, 0, 40), 500, 501),
    # E7
    (
        us(2023, 3, 6, 10),
        us(2023, 3, 6, 10, 0, 20),
        us(2023, 3, 6, 10, 0, 50),
        700,
        701,
    ),
    # E10
    (
        us(2023, 3, 7),
        us(2023, 3, 7, 0, 0, 0, 500_000),
        us(2023, 3, 7, 0, 0, 0, 500_000),
        900,
        900,
    ),
]
MARCH_THETA0_SUMMARIES = [
    (100, 30 * S, 30 * S),
    (200, 28_800 * S, None),
    (300, 5 * S, 5 * S),
    (400, 5 * S, None),
    (500, 40 * S, 600 * S),
    (700, 20 * S, 30 * S),
    (900, 0, None),
]
# Sin la fila 700: E7 no tiene fila en `path`.
MARCH_THETA0_PATH = [
    (100, 0.0, 0.0),
    (200, 0.75, None),
    (300, 0.0, 0.0),
    (400, 0.0, None),
    (500, 0.0, 0.5),
    (900, None, None),
]
# θ0, archivo 2023-04: E9 (5 s, sin overshoot, semana del 27 de marzo). Con `summaries` y sin `path`.
APRIL_THETA0 = [
    (us(2023, 4, 2, 7, 59, 55), us(2023, 4, 2, 8), us(2023, 4, 2, 8), 800, 800)
]
APRIL_THETA0_SUMMARIES = [(800, 5 * S, None)]
# θ1, archivo 2023-03: sin `summaries` ni `path`. F1 (90 s, con overshoot) y F2 (2 s, sin overshoot).
MARCH_THETA1 = [
    (us(2023, 3, 13), us(2023, 3, 13, 0, 0, 30), us(2023, 3, 13, 0, 1, 30), 10, 11),
    (us(2023, 3, 13, 1), us(2023, 3, 13, 1, 0, 2), us(2023, 3, 13, 1, 0, 2), 20, 20),
]


@pytest.fixture(autouse=True)
def no_ops_env(monkeypatch):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    monkeypatch.delenv("IMAGE_VERSION", raising=False)


@pytest.fixture
def lake(tmp_path):
    """θ0 con marzo y abril; θ1 con marzo solo en L2. Falta abril de θ1."""
    l2, l3 = tmp_path / "l2", tmp_path / "l3"
    write_events(l2, THETAS[0], "2023-03", MARCH_THETA0)
    write_summaries(l3, THETAS[0], "2023-03", MARCH_THETA0_SUMMARIES)
    write_path(l3, THETAS[0], "2023-03", MARCH_THETA0_PATH)
    write_events(l2, THETAS[0], "2023-04", APRIL_THETA0)
    write_summaries(l3, THETAS[0], "2023-04", APRIL_THETA0_SUMMARIES)
    write_events(l2, THETAS[1], "2023-03", MARCH_THETA1)
    write_catalog(tmp_path)
    return tmp_path


def args(lake: Path, *extra: str) -> list[str]:
    return [
        "--catalog",
        str(lake / "thetas.yaml"),
        "--events-root",
        str(lake / "l2"),
        "--l3-root",
        str(lake / "l3"),
        "--analysis-root",
        str(lake / "analysis"),
        *extra,
    ]


def census(lake: Path, capsys, *extra: str) -> tuple[int, str]:
    code = load().main(args(lake, *extra))
    return code, capsys.readouterr().out


def out_dir(lake: Path, sample: str = SAMPLE) -> Path:
    return lake / "analysis" / CENSUS / sample


def table(lake: Path, name: str, sample: str = SAMPLE) -> list[dict]:
    return pq.read_table(out_dir(lake, sample) / f"{name}.parquet").to_pylist()


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def test_the_weekly_net_table_is_exact(lake, capsys):
    code, _ = census(lake, capsys)
    assert code == 0
    rows = table(lake, "weekly_net")
    got = [
        (
            r["theta"],
            r["week"],
            r["duration_bin"],
            r["net_bin"],
            r["events"],
            r["duration_sum_us"],
            r["net_duration_sum_us"],
        )
        for r in rows
    ]
    t0, t1 = THETAS
    assert got == [
        (t0, FEB27, 7, 6, 1, 15 * S + 1, 5 * S),  # E4: 10 s + 1 µs descuentan
        (t0, FEB27, 8, 8, 1, 20 * S, 20 * S),  # E3: 10 s exactos no descuentan
        (t0, FEB27, 10, 10, 1, 60 * S, 60 * S),  # E1: sin silencios
        (
            t0,
            FEB27,
            20,
            18,
            1,
            28_800 * S,
            7_200 * S,
        ),  # E2: net en el borde del tramo 18
        (t0, MAR6, 3, 3, 1, 500_000, 500_000),  # E10: ci nula cuenta 0
        (t0, MAR6, 9, -1, 1, 50 * S, 0),  # E7: sin fila de path
        (t0, MAR6, 17, 13, 1, 3_640 * S, 340 * S),  # E5: hueco pegado a la confirmación
        (t0, MAR27, 6, -1, 1, 5 * S, 0),  # E9: sin archivo de path
        (t1, MAR13, 5, -1, 1, 2 * S, 0),  # F2: sin summaries ni path
        (t1, MAR13, 10, -1, 1, 90 * S, 0),  # F1
    ]
    assert all(isinstance(r["week"], date) for r in rows)


def test_the_weekly_phase_table_is_exact(lake, capsys):
    census(lake, capsys)
    got = [
        (
            r["theta"],
            r["week"],
            r["phase"],
            r["span_bin"],
            r["events"],
            r["span_sum_us"],
        )
        for r in table(lake, "weekly_phase")
    ]
    t0, t1 = THETAS
    assert got == [
        (t0, FEB27, "c", 7, 2, 30 * S + 1),  # E3 y E4: 15 s y 15 s + 1 µs
        (t0, FEB27, "c", 9, 1, 30 * S),  # E1
        (t0, FEB27, "c", 20, 1, 28_800 * S),  # E2
        (t0, FEB27, "os", 6, 1, 5 * S),  # E3
        (t0, FEB27, "os", 9, 1, 30 * S),  # E1
        (t0, MAR6, "c", 3, 1, 500_000),  # E10
        (t0, MAR6, "c", 8, 1, 20 * S),  # E7
        (t0, MAR6, "c", 9, 1, 40 * S),  # E5
        (t0, MAR6, "os", 9, 1, 30 * S),  # E7
        (t0, MAR6, "os", 17, 1, 3_600 * S),  # E5
        (t0, MAR27, "c", 6, 1, 5 * S),  # E9
        (t1, MAR13, "c", 5, 1, 2 * S),  # F2
        (t1, MAR13, "c", 9, 1, 30 * S),  # F1
        (t1, MAR13, "os", 10, 1, 60 * S),  # F1
    ]


def test_the_files_table_has_one_row_per_l2_file(lake, capsys):
    census(lake, capsys)
    got = [
        (
            r["theta"],
            r["year"],
            r["month"],
            r["events"],
            r["no_os"],
            r["net_null"],
            r["touched"],
            r["discount_sum_us"],
        )
        for r in table(lake, "files")
    ]
    t0, t1 = THETAS
    assert got == [
        # E2, E4 y E5 descuentan: 21 600 s + (10 s + 1 µs) + 3 300 s; E7 es nula
        (t0, 2023, 3, 7, 3, 1, 3, 21_600 * S + 10 * S + 1 + 3_300 * S),
        (t0, 2023, 4, 1, 1, 1, 0, 0),
        (t1, 2023, 3, 2, 1, 2, 0, 0),
    ]


def test_the_three_tables_add_up_to_the_same_totals(lake, capsys):
    code, text = census(lake, capsys)
    net, phase, files = (
        table(lake, n) for n in ("weekly_net", "weekly_phase", "files")
    )
    c_events = sum(r["events"] for r in phase if r["phase"] == "c")
    assert (
        sum(r["events"] for r in net)
        == sum(r["events"] for r in files)
        == c_events
        == 10
    )
    assert sum(r["events"] for r in phase if r["phase"] == "os") == 10 - 5
    assert sum(r["no_os"] for r in files) == 5
    assert sum(r["events"] for r in net if r["net_bin"] == -1) == 4
    assert sum(r["net_null"] for r in files) == 4
    assert sum(r["span_sum_us"] for r in phase) == sum(
        r["duration_sum_us"] for r in net
    )
    assert all(r["net_duration_sum_us"] == 0 for r in net if r["net_bin"] == -1)
    assert all(r["events"] > 0 for r in net + phase)
    assert code == 0
    assert last_line(text) == {
        "thetas": "2",
        "archivos": "3",
        "faltantes": "1",
        "eventos": "10",
    }


def test_the_discount_is_the_duration_minus_the_net_over_non_null_events(lake, capsys):
    census(lake, capsys)
    net = table(lake, "weekly_net")
    files = table(lake, "files")
    non_null = [r for r in net if r["net_bin"] != -1]
    assert sum(
        r["duration_sum_us"] - r["net_duration_sum_us"] for r in non_null
    ) == sum(r["discount_sum_us"] for r in files)


def test_weekly_net_summed_over_net_bin_equals_the_l2_census(lake, capsys, tmp_path):
    census(lake, capsys)
    l2 = load("l2_event_census")
    code = l2.main(
        [
            "--catalog",
            str(lake / "thetas.yaml"),
            "--events-root",
            str(lake / "l2"),
            "--analysis-root",
            str(tmp_path / "l2_analysis"),
            "--sample",
            "l2",
        ]
    )
    assert code == 0
    base = (
        tmp_path
        / "l2_analysis/l2/provider=binance/market=spot/asset=BTCUSDT/event-census/l2"
    )

    def summed(rows, key, values):
        total: dict = {}
        for r in rows:
            cell = total.setdefault(tuple(r[k] for k in key), [0] * len(values))
            for i, value in enumerate(values):
                cell[i] += r[value]
        return total

    l2_weekly = pq.read_table(base / "weekly_duration.parquet").to_pylist()
    ours = summed(
        table(lake, "weekly_net"),
        ("theta", "week", "duration_bin"),
        ("events", "duration_sum_us"),
    )
    theirs = summed(
        l2_weekly,
        ("theta", "week", "duration_bin"),
        ("events", "duration_sum_us"),
    )
    assert ours == theirs
    l2_files = pq.read_table(base / "files.parquet").to_pylist()
    assert [
        (r["theta"], r["year"], r["month"], r["events"], r["no_os"])
        for r in table(lake, "files")
    ] == [
        (r["theta"], r["year"], r["month"], r["events"], r["no_os"]) for r in l2_files
    ]


def test_the_duration_bins_are_the_same_as_the_l2_census():
    ours, theirs = load(), load("l2_event_census")
    assert ours.EDGES_S == theirs.EDGES_S
    assert ours.EDGES_US == theirs.EDGES_US
    assert ours.BINS == theirs.BINS == 30
    durations = pa.chunked_array([[0, 999, 1_000, 60 * S, 60 * S - 1, 7_776_000 * S]])
    assert ours.duration_bin(durations).to_pylist() == [0, 0, 1, 10, 9, 29]
    assert (
        ours.duration_bin(durations).to_pylist()
        == theirs.duration_bin(durations).to_pylist()
    )
    assert (
        ours.week_start(durations).to_pylist()
        == theirs.week_start(durations).to_pylist()
    )


def test_the_meta_is_written_last_with_the_totals(lake, capsys, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proj-ops/results/exec-42/")
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9+abc")
    census(lake, capsys)
    meta = json.loads((out_dir(lake) / "meta.json").read_text())
    assert meta["script"] == "l3_duration_census.py"
    assert meta["ops_tools_version"] == "9.9.9+abc"
    assert meta["execution"] == "exec-42"
    assert meta["date"].endswith("+00:00")
    assert meta["months"] == {"from": "2023-03", "to": "2023-04"}
    assert meta["thetas"] == list(THETAS)
    assert meta["thetas_read"] == list(THETAS)
    assert meta["duration_bins"] == 30
    assert len(meta["duration_edges_s"]) == 29
    assert meta["duration_edges_s"][:4] == [0.001, 0.01, 0.1, 1.0]
    assert meta["duration_edges_s"][-1] == 7_776_000.0
    assert meta["silence_us"] == 10_000_000
    assert meta["events"] == 10
    assert meta["files_read"] == 3
    duration = (60 + 28_800 + 20 + 50 + 3_640 + 5 + 2 + 90) * S + 15 * S + 1 + 500_000
    assert meta["tables"] == {
        "weekly_net": {
            "rows": 10,
            "events": 10,
            "net_null": 4,
            "duration_sum_us": duration,
            "duration_sum_us_net_null": (50 + 5 + 2 + 90) * S,
            "net_duration_sum_us": (60 + 7_200 + 20 + 340) * S + 5 * S + 500_000,
        },
        "weekly_phase": {
            "rows": 14,
            "events_c": 10,
            "events_os": 5,
            "span_sum_us_c": duration - (30 + 5 + 3_600 + 30 + 60) * S,
            "span_sum_us_os": (30 + 5 + 3_600 + 30 + 60) * S,
        },
        "files": {
            "rows": 3,
            "events": 10,
            "no_os": 5,
            "net_null": 4,
            "touched": 3,
            "discount_sum_us": 21_600 * S + 10 * S + 1 + 3_300 * S,
        },
    }
    assert meta["missing_files"] == [
        {"theta": THETAS[1], "month": "2023-04", "reason": "sin events.parquet"}
    ]
    assert meta["net_missing_inputs"] == [
        {"theta": THETAS[0], "month": "2023-04", "missing": ["path"]},
        {"theta": THETAS[1], "month": "2023-03", "missing": ["summaries", "path"]},
    ]


def test_the_log_has_one_line_per_theta(lake, capsys):
    _, text = census(lake, capsys)
    lines = [ln for ln in text.splitlines() if ln.startswith("θ=")]
    assert len(lines) == 2
    assert (
        "archivos=2 faltantes=0 events=8 no_os=4 net_null=2 touched=3 "
        f"duration_sum_us={(60 + 28_800 + 20 + 50 + 3_640 + 5) * S + 15 * S + 1 + 500_000:,} "
        f"discount_sum_us={21_600 * S + 10 * S + 1 + 3_300 * S:,}"
    ) in lines[0]
    assert (
        "archivos=1 faltantes=1 events=2 no_os=1 net_null=2 touched=0 "
        f"duration_sum_us={92 * S:,} discount_sum_us=0"
    ) in lines[1]


def test_an_existing_meta_is_not_overwritten(lake, capsys):
    dest = out_dir(lake)
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text('{"previa": true}')
    code, text = census(lake, capsys)
    assert code == 2
    assert "ya existe" in text
    assert sorted(p.name for p in dest.iterdir()) == ["meta.json"]
    assert json.loads((dest / "meta.json").read_text()) == {"previa": True}


def test_it_does_not_read_when_the_destination_is_taken(lake, monkeypatch):
    dest = out_dir(lake)
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text("{}")
    module = load()
    monkeypatch.setattr(
        module, "read_file", lambda *_: pytest.fail("no debía leer ningún archivo")
    )
    assert module.main(args(lake)) == 2


def test_a_range_and_a_sample_name_pick_the_files_and_the_folder(lake, capsys):
    code, text = census(
        lake, capsys, "--from", "2023-03", "--to", "2023-03", "--sample", "marzo"
    )
    assert code == 0
    assert last_line(text) == {
        "thetas": "2",
        "archivos": "2",
        "faltantes": "0",
        "eventos": "9",
    }
    assert sum(r["events"] for r in table(lake, "files", "marzo")) == 9
    meta = json.loads((out_dir(lake, "marzo") / "meta.json").read_text())
    assert meta["months"] == {"from": "2023-03", "to": "2023-03"}
    assert meta["missing_files"] == []


def test_two_runs_by_month_range_add_up_to_the_full_run(lake, capsys):
    census(lake, capsys)
    census(lake, capsys, "--from", "2023-03", "--to", "2023-03", "--sample", "a")
    census(lake, capsys, "--from", "2023-04", "--to", "2023-04", "--sample", "b")

    def merged(name: str, key: tuple[str, ...], values: tuple[str, ...]) -> dict:
        total: dict = {}
        for sample in ("a", "b"):
            for r in table(lake, name, sample):
                cell = total.setdefault(tuple(r[k] for k in key), [0] * len(values))
                for i, v in enumerate(values):
                    cell[i] += r[v]
        return total

    for name, key, values in (
        (
            "weekly_net",
            ("theta", "week", "duration_bin", "net_bin"),
            ("events", "duration_sum_us", "net_duration_sum_us"),
        ),
        (
            "weekly_phase",
            ("theta", "week", "phase", "span_bin"),
            ("events", "span_sum_us"),
        ),
    ):
        whole = {
            tuple(r[k] for k in key): [r[v] for v in values] for r in table(lake, name)
        }
        assert merged(name, key, values) == whole


def test_a_path_with_another_silence_makes_the_month_missing(lake, capsys):
    write_path(
        lake / "l3", THETAS[0], "2023-03", MARCH_THETA0_PATH, silence_us="5000000"
    )
    code, text = census(lake, capsys)
    assert code == 0
    assert "silence_us=5000000" in text
    assert last_line(text)["faltantes"] == "2"
    assert sum(r["events"] for r in table(lake, "files")) == 3


def test_a_path_with_the_same_silence_is_read(lake, capsys):
    write_path(
        lake / "l3", THETAS[0], "2023-03", MARCH_THETA0_PATH, silence_us="10000000"
    )
    code, _ = census(lake, capsys)
    assert code == 0
    assert sum(r["events"] for r in table(lake, "files")) == 10


def test_a_summaries_row_missing_for_an_event_makes_its_net_null(lake, capsys):
    rows = [r for r in MARCH_THETA0_SUMMARIES if r[0] != 500]
    write_summaries(lake / "l3", THETAS[0], "2023-03", rows)
    census(lake, capsys)
    files = table(lake, "files")
    assert files[0]["net_null"] == 2  # E7 (sin path) y E5 (sin summaries)
    assert files[0]["touched"] == 2  # E2 y E4


def test_an_unreadable_l2_file_is_missing_and_the_rest_is_kept(lake, capsys):
    partition(lake / "l2", THETAS[0], "2023-04", "events").write_bytes(b"no es parquet")
    code, text = census(lake, capsys)
    assert code == 0
    assert "FALLO" in text
    assert last_line(text)["faltantes"] == "2"
    assert sum(r["events"] for r in table(lake, "files")) == 9


def test_an_unreadable_l3_file_makes_the_month_missing(lake, capsys):
    partition(lake / "l3", THETAS[0], "2023-03", "summaries").write_bytes(b"roto")
    code, text = census(lake, capsys)
    assert code == 0
    assert "FALLO" in text
    assert last_line(text)["faltantes"] == "2"
    assert sum(r["events"] for r in table(lake, "files")) == 3


def test_an_inverted_event_makes_the_file_missing(lake, capsys):
    # el extremo es anterior a la confirmación
    write_events(
        lake / "l2",
        THETAS[0],
        "2023-04",
        [(us(2023, 4, 1), us(2023, 4, 1, 1), us(2023, 4, 1, 0, 30), 800, 801)],
    )
    code, text = census(lake, capsys)
    assert code == 0
    assert "FALLO" in text
    assert sum(r["events"] for r in table(lake, "files")) == 9


def test_keys_that_do_not_grow_make_the_file_missing(lake, capsys):
    events = [
        (us(2023, 4, 1), us(2023, 4, 1, 0, 0, 5), us(2023, 4, 1, 0, 0, 5), k, k)
        for k in (10, 20, 30, 15)
    ]
    write_events(lake / "l2", THETAS[0], "2023-04", events)
    code, text = census(lake, capsys)
    assert code == 0
    assert "no crece" in text
    assert sum(r["events"] for r in table(lake, "files")) == 9


def test_without_files_it_exits_1_and_writes_nothing(tmp_path, capsys):
    (tmp_path / "l2").mkdir()
    (tmp_path / "l3").mkdir()
    write_catalog(tmp_path)
    code, text = census(tmp_path, capsys)
    assert code == 1
    assert "FALLO" in text
    assert not (tmp_path / "analysis").exists()


def test_all_files_missing_in_the_range_exits_1_without_a_meta(lake, capsys):
    code, text = census(lake, capsys, "--from", "2024-01", "--to", "2024-01")
    assert code == 1
    assert last_line(text) == {
        "thetas": "0",
        "archivos": "0",
        "faltantes": "2",
        "eventos": "0",
    }
    assert not (out_dir(lake, "2024-01_2024-01") / "meta.json").exists()


def test_tables_that_do_not_add_up_write_no_meta_and_exit_1(lake, capsys, monkeypatch):
    module = load()
    original = module.table_totals

    def off_by_one(tables):
        totals = original(tables)
        totals["weekly_net"]["events"] += 1
        return totals

    monkeypatch.setattr(module, "table_totals", off_by_one)
    code = module.main(args(lake))
    text = capsys.readouterr().out
    assert code == 1
    assert "no suman lo mismo" in text
    assert last_line(text)["eventos"] == "10"
    assert not (out_dir(lake) / "meta.json").exists()


def test_a_failed_write_exits_1_and_still_prints_the_final_line(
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
    assert last_line(text)["eventos"] == "10"
    assert not (out_dir(lake) / "meta.json").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ("--from", "2023-13"),
        ("--from", "2023-04", "--to", "2023-03"),
        ("--readers", "0"),
        ("--sample", "../fuera"),
        ("--sample", "."),
        ("--sample", ".."),
    ],
)
def test_bad_usage_exits_2(lake, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        census(lake, capsys, *extra)
    assert exc.value.code == 2


def test_without_roots_or_project_it_exits_2():
    with pytest.raises(SystemExit) as exc:
        load().main([])
    assert exc.value.code == 2


def test_the_l3_root_is_required_without_a_project(lake):
    argv = args(lake)
    at = argv.index("--l3-root")
    del argv[at : at + 2]
    with pytest.raises(SystemExit) as exc:
        load().main(argv)
    assert exc.value.code == 2
