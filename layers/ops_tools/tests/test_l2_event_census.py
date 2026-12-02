"""`l2_event_census.py` contra un lago local de `events.parquet` hecho a mano (ITSC-436).

Cada evento del lago está elegido para probar un borde y cada número esperado se calculó antes, a
mano, sin pasar por el script. Los `events.parquet` se escriben con row groups de 2 filas para que
cada archivo tenga varios. Solo traen las cinco columnas que lee el censo.

Tiempos en µs UTC. El 2023-03-01 fue miércoles: el lunes de esa semana es el 2023-02-27; el 5 de
marzo fue domingo y el 6, lunes.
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
CENSUS = "l2/provider=binance/market=spot/asset=BTCUSDT/event-census"
THETAS = ("0.00010000", "0.00031313")
COLUMNS = (
    "reference_time",
    "confirm_time",
    "extreme_time",
    "confirm_agg_trade_id",
    "extreme_agg_trade_id",
)
LAST_LINE = re.compile(
    r"event census: thetas=(?P<thetas>\d+) archivos=(?P<archivos>\d+) "
    r"faltantes=(?P<faltantes>\d+) eventos=(?P<eventos>\d+) pared_s=\d+\.\d$"
)
S = 1_000_000


def load():
    spec = importlib.util.spec_from_file_location(
        "l2_event_census", SCRIPTS / "l2_event_census.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def us(y, mo, d, h=0, mi=0, s=0, micro=0) -> int:
    moment = datetime(y, mo, d, h, mi, s, micro, tzinfo=UTC)
    return int(moment.timestamp()) * S + micro


def epoch_day(y, mo, d) -> int:
    """Días desde la época de una fecha: lo que calcula `week_start` antes de pasar a date32."""
    return us(y, mo, d) // 86_400_000_000


def day(y, mo, d) -> date:
    """La fecha que guarda `week` (date32)."""
    return date(y, mo, d)


def write_events(root: Path, theta: str, month: str, events: list[tuple]) -> None:
    """Un `events.parquet` con `(reference, confirm, extreme, confirm_id, extreme_id)` por evento."""
    year, number = month.split("-")
    path = root / SERIES / f"theta={theta}/year={year}/month={number}/events.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(zip(*events, strict=True)) if events else [[]] * len(COLUMNS)
    table = pa.table(
        {
            n: pa.array(list(c), pa.int64())
            for n, c in zip(COLUMNS, columns, strict=True)
        }
    )
    pq.write_table(table, path, row_group_size=2)


def write_catalog(root: Path) -> None:
    numbers = [int(float(t) * 10**8 + 0.5) for t in THETAS]
    (root / "thetas.yaml").write_text(
        "scale: 100000000\nthetas:\n" + "".join(f"  - {n}\n" for n in numbers)
    )


# θ0, archivo 2023-03. Cada evento: (referencia, confirmación, extremo, id de confirmación,
# id del extremo). Es sin overshoot si los dos ids son iguales (y entonces extremo = confirmación).
MARCH_THETA0 = [
    # A: confirma el 2023-02-28 (mes anterior al del archivo). Dura 2.700 s: tramo 16 [1.800, 3.600).
    (
        us(2023, 2, 28, 22, 45),
        us(2023, 2, 28, 23, 30),
        us(2023, 2, 28, 23, 30),
        100,
        105,
    ),
    # B: sin overshoot, 60 s exactos: el tramo 10 [60, 120), no el 9.
    (us(2023, 3, 1, 10), us(2023, 3, 1, 10, 1), us(2023, 3, 1, 10, 1), 300, 300),
    # C: domingo 23:59:59,999999 (semana del 27 de febrero); 59,999999 s: el tramo 9 [30, 60).
    (
        us(2023, 3, 5, 23, 59),
        us(2023, 3, 5, 23, 59, 59, 999_999),
        us(2023, 3, 5, 23, 59, 59, 999_999),
        400,
        401,
    ),
    # D: lunes 00:00 (semana del 6 de marzo); 86.401 s: el tramo 22 [86.400, 172.800).
    (us(2023, 3, 5), us(2023, 3, 6), us(2023, 3, 6, 0, 0, 1), 500, 501),
    # E: sin overshoot, 500 µs: el tramo 0, menos de 1 ms. Misma hora que D.
    (
        us(2023, 3, 6, 0, 30),
        us(2023, 3, 6, 0, 30, 0, 500),
        us(2023, 3, 6, 0, 30, 0, 500),
        600,
        600,
    ),
    # F: 90 días exactos (7.776.000 s): el borde del tramo 29, que lo incluye.
    (us(2022, 12, 6, 12), us(2023, 3, 6, 12), us(2023, 3, 6, 12), 700, 701),
    # H: jueves 31 de marzo (semana del 27); 5 s: el tramo 6 [5, 10).
    (us(2023, 3, 31, 7, 59, 55), us(2023, 3, 31, 8), us(2023, 3, 31, 8), 1000, 1001),
]
# θ0, archivo 2023-04: G cae en la misma semana (27 de marzo), tramo y overshoot que H.
APRIL_THETA0 = [
    (us(2023, 4, 2, 7, 59, 55), us(2023, 4, 2, 8), us(2023, 4, 2, 8), 800, 801),
]
# θ1, archivo 2023-03: I (1 s, tramo 4) y J (lunes 13, sin overshoot, 2 s: el tramo 5, borde incluido).
MARCH_THETA1 = [
    (us(2023, 3, 6, 0, 14, 59), us(2023, 3, 6, 0, 15), us(2023, 3, 6, 0, 15), 900, 901),
    (us(2023, 3, 12, 23, 59, 58), us(2023, 3, 13), us(2023, 3, 13), 950, 950),
]


@pytest.fixture(autouse=True)
def no_ops_env(monkeypatch):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    monkeypatch.delenv("IMAGE_VERSION", raising=False)


@pytest.fixture
def lake(tmp_path):
    """θ0 con marzo y abril; θ1 con un febrero vacío y marzo. Falta febrero de θ0 y abril de θ1."""
    events = tmp_path / "l2"
    write_events(events, THETAS[0], "2023-03", MARCH_THETA0)
    write_events(events, THETAS[0], "2023-04", APRIL_THETA0)
    write_events(events, THETAS[1], "2023-02", [])
    write_events(events, THETAS[1], "2023-03", MARCH_THETA1)
    write_catalog(tmp_path)
    return tmp_path


def census(lake: Path, capsys, *extra: str) -> tuple[int, str]:
    code = load().main(
        [
            "--catalog",
            str(lake / "thetas.yaml"),
            "--events-root",
            str(lake / "l2"),
            "--analysis-root",
            str(lake / "analysis"),
            *extra,
        ]
    )
    return code, capsys.readouterr().out


def out_dir(lake: Path, sample: str = "2023-02_2023-04") -> Path:
    return lake / "analysis" / CENSUS / sample


def table(lake: Path, name: str, sample: str = "2023-02_2023-04") -> list[dict]:
    return pq.read_table(out_dir(lake, sample) / f"{name}.parquet").to_pylist()


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def test_the_hourly_table_is_exact(lake, capsys):
    code, _ = census(lake, capsys)
    assert code == 0
    rows = table(lake, "hourly")
    got = [(r["theta"], r["hour"], r["events"], r["no_os"]) for r in rows]
    t0, t1 = THETAS
    assert got == [
        (
            t0,
            datetime(2023, 2, 28, 23, tzinfo=UTC),
            1,
            0,
        ),  # A, en el mes anterior al archivo
        (t0, datetime(2023, 3, 1, 10, tzinfo=UTC), 1, 1),  # B
        (t0, datetime(2023, 3, 5, 23, tzinfo=UTC), 1, 0),  # C, domingo 23:59:59,999999
        (t0, datetime(2023, 3, 6, 0, tzinfo=UTC), 2, 1),  # D y E, lunes 00:00
        (t0, datetime(2023, 3, 6, 12, tzinfo=UTC), 1, 0),  # F
        (t0, datetime(2023, 3, 31, 8, tzinfo=UTC), 1, 0),  # H
        (t0, datetime(2023, 4, 2, 8, tzinfo=UTC), 1, 0),  # G, del archivo de abril
        (t1, datetime(2023, 3, 6, 0, tzinfo=UTC), 1, 0),  # I
        (t1, datetime(2023, 3, 13, 0, tzinfo=UTC), 1, 1),  # J
    ]


def test_the_weekly_duration_table_is_exact(lake, capsys):
    census(lake, capsys)
    rows = table(lake, "weekly_duration")
    got = [
        (
            r["theta"],
            r["week"],
            r["duration_bin"],
            r["has_os"],
            r["events"],
            r["duration_sum_us"],
        )
        for r in rows
    ]
    t0, t1 = THETAS
    feb27, mar6, mar13, mar27 = (
        day(2023, 2, 27),
        day(2023, 3, 6),
        day(2023, 3, 13),
        day(2023, 3, 27),
    )
    assert got == [
        (
            t0,
            feb27,
            9,
            True,
            1,
            59_999_999,
        ),  # C: el domingo todavía es la semana del 27
        (t0, feb27, 10, False, 1, 60 * S),  # B: 60 s exactos al tramo que empieza en 60
        (t0, feb27, 16, True, 1, 2_700 * S),  # A
        (t0, mar6, 0, False, 1, 500),  # E
        (t0, mar6, 22, True, 1, 86_401 * S),  # D: el lunes 00:00 abre la semana del 6
        (t0, mar6, 29, True, 1, 7_776_000 * S),  # F: 90 días exactos al tramo 29
        (t0, mar27, 6, True, 2, 10 * S),  # H y G suman aunque son de archivos distintos
        (t1, mar6, 4, True, 1, 1 * S),
        (t1, mar13, 5, False, 1, 2 * S),
    ]
    assert all(isinstance(r["week"], date) for r in rows)
    assert all(r["week"].weekday() == 0 for r in rows)


def test_the_files_table_uses_the_file_month_and_keeps_empty_files(lake, capsys):
    census(lake, capsys)
    rows = table(lake, "files")
    t0, t1 = THETAS
    assert [
        (r["theta"], r["year"], r["month"], r["events"], r["no_os"]) for r in rows
    ] == [
        (t0, 2023, 3, 7, 2),  # A confirma en febrero, pero su archivo es el de marzo
        (t0, 2023, 4, 1, 0),
        (t1, 2023, 2, 0, 0),
        (t1, 2023, 3, 2, 1),
    ]


def test_the_three_tables_add_up_to_the_same_totals(lake, capsys):
    code, text = census(lake, capsys)
    hourly, weekly, files = (
        table(lake, n) for n in ("hourly", "weekly_duration", "files")
    )
    assert (
        sum(r["events"] for r in hourly)
        == sum(r["events"] for r in weekly)
        == sum(r["events"] for r in files)
        == 10
    )
    assert sum(r["no_os"] for r in hourly) == sum(r["no_os"] for r in files) == 3
    assert sum(r["events"] for r in weekly if not r["has_os"]) == 3
    assert all(r["events"] > 0 for r in hourly + weekly)
    assert code == 0
    assert last_line(text) == {
        "thetas": "2",
        "archivos": "4",
        "faltantes": "2",
        "eventos": "10",
    }


def test_the_meta_is_written_last_with_the_totals(lake, capsys, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proj-ops/results/exec-42/")
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9+abc")
    census(lake, capsys)
    meta = json.loads((out_dir(lake) / "meta.json").read_text())
    assert meta["script"] == "l2_event_census.py"
    assert meta["ops_tools_version"] == "9.9.9+abc"
    assert meta["execution"] == "exec-42"
    assert meta["date"].endswith("+00:00")
    assert meta["months"] == {"from": "2023-02", "to": "2023-04"}
    assert meta["thetas"] == list(THETAS)
    assert meta["duration_bins"] == 30
    assert len(meta["duration_edges_s"]) == 29
    assert meta["duration_edges_s"][:4] == [0.001, 0.01, 0.1, 1.0]
    assert meta["duration_edges_s"][-1] == 7_776_000.0
    assert meta["events"] == 10
    assert meta["tables"] == {
        "hourly": {"rows": 9, "events": 10, "no_os": 3},
        "weekly_duration": {
            "rows": 9,
            "events": 10,
            "duration_sum_us": 59_999_999
            + 60 * S
            + 2_700 * S
            + 500
            + 86_401 * S
            + 7_776_000 * S
            + 10 * S
            + 1 * S
            + 2 * S,
        },
        "files": {"rows": 4, "events": 10, "no_os": 3},
    }
    assert meta["missing_files"] == [
        {"theta": THETAS[0], "month": "2023-02"},
        {"theta": THETAS[1], "month": "2023-04"},
    ]


def test_the_log_has_one_line_per_theta(lake, capsys):
    _, text = census(lake, capsys)
    lines = [ln for ln in text.splitlines() if ln.startswith("θ=")]
    assert len(lines) == 2
    assert "events=8 no_os=2" in lines[0]
    assert "archivos=2 faltantes=1" in lines[0]
    assert "events=2 no_os=1 duration_sum_us=3,000,000" in lines[1]


def test_an_existing_meta_is_not_overwritten(lake, capsys):
    dest = out_dir(lake)
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text('{"previa": true}')
    code, text = census(lake, capsys)
    assert code == 2
    assert "ya existe" in text
    assert sorted(p.name for p in dest.iterdir()) == ["meta.json"]
    assert json.loads((dest / "meta.json").read_text()) == {"previa": True}


def test_it_does_not_read_when_the_destination_is_taken(lake, capsys, monkeypatch):
    dest = out_dir(lake)
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text("{}")
    module = load()
    monkeypatch.setattr(
        module, "read_file", lambda *_: pytest.fail("no debía leer ningún archivo")
    )
    code = module.main(
        [
            "--catalog",
            str(lake / "thetas.yaml"),
            "--events-root",
            str(lake / "l2"),
            "--analysis-root",
            str(lake / "analysis"),
        ]
    )
    assert code == 2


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
    census(lake, capsys, "--from", "2023-02", "--to", "2023-03", "--sample", "a")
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
        ("hourly", ("theta", "hour"), ("events", "no_os")),
        (
            "weekly_duration",
            ("theta", "week", "duration_bin", "has_os"),
            ("events", "duration_sum_us"),
        ),
    ):
        whole = {
            tuple(r[k] for k in key): [r[v] for v in values] for r in table(lake, name)
        }
        assert merged(name, key, values) == whole


def test_the_duration_bins_include_their_lower_edge():
    module = load()
    edges = module.EDGES_US
    assert len(edges) == 29
    assert edges[0] == 1_000 and edges[-1] == 7_776_000 * S
    durations = pa.chunked_array(
        [[0, edges[0] - 1, edges[0], *edges[1:], edges[-1] + 1]]
    )
    expected = [0, 0, 1, *range(2, 30), 29]
    assert module.duration_bin(durations).to_pylist() == expected
    just_below = pa.chunked_array([[e - 1 for e in edges]])
    assert module.duration_bin(just_below).to_pylist() == list(range(29))


def test_the_week_starts_on_monday_at_midnight_utc():
    module = load()
    times = [
        us(2023, 3, 5, 23, 59, 59, 999_999),  # domingo
        us(2023, 3, 6),  # lunes 00:00
        us(2023, 3, 12, 23, 59, 59, 999_999),
        us(1970, 1, 1),  # jueves: la semana empieza el 1969-12-29
    ]
    got = module.week_start(pa.chunked_array([times])).to_pylist()
    assert got == [
        epoch_day(2023, 2, 27),
        epoch_day(2023, 3, 6),
        epoch_day(2023, 3, 6),
        -3,
    ]


def test_an_unreadable_file_is_missing_and_the_rest_is_kept(lake, capsys):
    path = lake / "l2" / SERIES / f"theta={THETAS[0]}/year=2023/month=04/events.parquet"
    path.write_bytes(b"no es parquet")
    code, text = census(lake, capsys)
    assert code == 0
    assert "FALLO" in text
    assert last_line(text)["faltantes"] == "3"
    assert sum(r["events"] for r in table(lake, "files")) == 9


def test_a_null_or_inverted_event_makes_the_file_missing(lake, capsys):
    # extremo antes de la referencia
    write_events(
        lake / "l2",
        THETAS[0],
        "2023-04",
        [(us(2023, 4, 1, 1), us(2023, 4, 1), us(2023, 4, 1), 1, 1)],
    )
    code, text = census(lake, capsys)
    assert code == 0
    assert "FALLO" in text
    assert sum(r["events"] for r in table(lake, "files")) == 9


def test_without_files_it_exits_1_and_writes_nothing(tmp_path, capsys):
    (tmp_path / "l2").mkdir()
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


def test_a_failed_write_exits_1_and_still_prints_the_final_line(
    lake, capsys, monkeypatch
):
    module = load()

    def broken(*_):
        raise OSError("sin permiso")

    monkeypatch.setattr(module, "write_tables", broken)
    code = module.main(
        [
            "--catalog",
            str(lake / "thetas.yaml"),
            "--events-root",
            str(lake / "l2"),
            "--analysis-root",
            str(lake / "analysis"),
        ]
    )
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


def test_without_roots_or_project_it_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        load().main([])
    assert exc.value.code == 2
