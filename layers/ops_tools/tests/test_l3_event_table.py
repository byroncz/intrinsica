"""`l3_event_table.py` contra un lago local de L2 y L3 hecho a mano (ITSC-454).

El lago es chico y cada fila está contada a mano. Todos los archivos se escriben con row groups de
2 filas, con el esquema del contrato de datos. Con `--min-theta 0.01 --from 2024-12 --to 2025-01`:

  θ bajo  0.00509931: 2024-12 con 1 evento (clave 10). No entra: no supera 0.01.
  θ A     0.01091435: 2024-12 con 3 eventos (claves 100, 200, 300; row groups de 2 y 1) y 2025-01 con
                      2 eventos (400 y 500; un row group). El evento 200 no tiene overshoot (su
                      `extreme_agg_trade_id` es 200 y sus `os_*` nulos); el 300 tiene nulas
                      `c_idle_fraction` (path) y `c_slope` (fit).
  θ B     0.02057799: 2024-12 con 0 eventos (los cinco archivos vacíos) y 2025-01 con 1 (clave 150).

Debe dejar: tablas A/2024 (3 filas, row groups 2 y 1), A/2025 (2) y B/2025 (1); ninguna para B/2024
(cero filas) ni para el θ bajo; `files.parquet` con 4 filas (events 3, 2, 0 y 1; no_os 1, 0, 0 y 0) y
la ficha con 6 filas y 2 θ leídos.
"""

import importlib.util
import json
import re
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
CONTRACT = Path(__file__).parents[3] / "docs" / "data-contracts.md"
SERIES = "provider=binance/market=spot/asset=BTCUSDT"
TABLES = "l3/provider=binance/market=spot/asset=BTCUSDT/event-table"
LOW, A, B = "0.00509931", "0.01091435", "0.02057799"
SAMPLE = "2024-12_2025-01"
LAST_LINE = re.compile(
    r"event table: thetas=(?P<thetas>\d+) particiones=(?P<particiones>\d+) "
    r"faltantes=(?P<faltantes>\d+) filas=(?P<filas>\d+) pared_s=\d+\.\d$"
)


def load(name: str = "l3_event_table"):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load()
FILE_COLUMNS = MODULE.FILE_COLUMNS
FAMILIES = MODULE.FAMILIES


def value(theta: str, key: int, index: int, name: str, type_, nullable: bool):
    """El valor de la columna `index` del archivo, para el evento `key`; nulo donde el contrato lo permite."""
    if name == "theta":
        return Decimal(theta)
    if name == "confirm_agg_trade_id":
        return key
    if name == "extreme_agg_trade_id":
        return key if key in NO_OVERSHOOT else key + 1
    if nullable and name.startswith("os_") and key in NO_OVERSHOOT:
        return None
    if key == NULL_C_KEY and name in ("c_idle_fraction", "c_slope"):
        return None
    if name == "direction":
        return 1 if key % 200 else -1
    if pa.types.is_decimal(type_):
        return Decimal(f"{key}.{index:08d}")
    if pa.types.is_floating(type_):
        return key + index / 100
    return key * 10 + index


NO_OVERSHOOT = {200}
NULL_C_KEY = 300


def rows_of(family: str, theta: str, keys: list[int]) -> list[dict]:
    return [
        {
            name: value(theta, key, index, name, type_, nullable)
            for index, (name, type_, nullable) in enumerate(FILE_COLUMNS[family])
        }
        for key in keys
    ]


def schema_of(family: str) -> pa.Schema:
    return pa.schema(
        [pa.field(n, t, nullable=nullable) for n, t, nullable in FILE_COLUMNS[family]]
    )


def partition(root: Path, theta: str, month: str, name: str) -> Path:
    year, number = month.split("-")
    path = root / SERIES / f"theta={theta}/year={year}/month={number}/{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_file(
    root: Path, theta: str, month: str, family: str, keys: list[int], schema=None
) -> None:
    schema = schema or schema_of(family)
    table = pa.Table.from_pylist(rows_of(family, theta, keys), schema=schema)
    pq.write_table(table, partition(root, theta, month, family), row_group_size=2)


def write_partition(l2: Path, l3: Path, theta: str, month: str, keys: list[int]):
    for family in FAMILIES:
        write_file(l2 if family == "events" else l3, theta, month, family, keys)


def write_catalog(root: Path) -> None:
    numbers = [int(float(t) * 10**8 + 0.5) for t in (LOW, A, B)]
    (root / "thetas.yaml").write_text(
        "scale: 100000000\nthetas:\n" + "".join(f"  - {n}\n" for n in numbers)
    )


@pytest.fixture(autouse=True)
def no_ops_env(monkeypatch):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    monkeypatch.delenv("IMAGE_VERSION", raising=False)


@pytest.fixture
def lake(tmp_path):
    l2, l3 = tmp_path / "l2", tmp_path / "l3"
    write_partition(l2, l3, LOW, "2024-12", [10])
    write_partition(l2, l3, A, "2024-12", [100, 200, 300])
    write_partition(l2, l3, A, "2025-01", [400, 500])
    write_partition(l2, l3, B, "2024-12", [])
    write_partition(l2, l3, B, "2025-01", [150])
    write_catalog(tmp_path)
    return tmp_path


ARGS = ("--min-theta", "0.01", "--from", "2024-12", "--to", "2025-01")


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


def run(lake: Path, capsys, *extra: str) -> tuple[int, str]:
    code = MODULE.main(args(lake, *(extra or ARGS)))
    return code, capsys.readouterr().out


def out_dir(lake: Path, sample: str = SAMPLE) -> Path:
    return lake / "analysis" / TABLES / sample


def table_path(lake: Path, theta: str, year: int) -> Path:
    return out_dir(lake) / f"theta={theta}/year={year}/table.parquet"


def expected_row(theta: str, month: str, key: int) -> dict:
    """La fila de salida de un evento: la de events, los datos de cada familia y la partición."""
    row = rows_of("events", theta, [key])[0]
    for family in MODULE.L3_FAMILIES:
        data = rows_of(family, theta, [key])[0]
        row |= {
            n: v for n, v in data.items() if n not in ("theta", "confirm_agg_trade_id")
        }
    return row | {"file_year": int(month[:4]), "file_month": int(month[5:])}


def last_line(text: str) -> dict[str, str]:
    match = LAST_LINE.fullmatch(text.strip().splitlines()[-1])
    assert match, text
    return match.groupdict()


def read_meta(lake: Path) -> dict:
    return json.loads((out_dir(lake) / "meta.json").read_text())


def tables_on_disk(lake: Path) -> list[str]:
    return sorted(
        str(p.relative_to(out_dir(lake))) for p in out_dir(lake).rglob("table.parquet")
    )


def test_the_tables_have_the_hand_counted_rows(lake, capsys):
    code, text = run(lake, capsys)
    assert code == 0
    assert tables_on_disk(lake) == [
        f"theta={A}/year=2024/table.parquet",
        f"theta={A}/year=2025/table.parquet",
        f"theta={B}/year=2025/table.parquet",
    ]
    groups = {
        (A, 2024): [2, 1],
        (A, 2025): [2],
        (B, 2025): [1],
    }
    for (theta, year), shape in groups.items():
        file = pq.ParquetFile(table_path(lake, theta, year))
        assert [
            file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)
        ] == shape
        assert file.metadata.row_group(0).column(0).compression == "ZSTD"
    assert last_line(text) == {
        "thetas": "2",
        "particiones": "4",
        "faltantes": "0",
        "filas": "6",
    }


def test_every_output_row_equals_its_five_input_rows(lake, capsys):
    run(lake, capsys)
    expected = {
        (A, 2024): [expected_row(A, "2024-12", k) for k in (100, 200, 300)],
        (A, 2025): [expected_row(A, "2025-01", k) for k in (400, 500)],
        (B, 2025): [expected_row(B, "2025-01", 150)],
    }
    for (theta, year), rows in expected.items():
        got = pq.read_table(table_path(lake, theta, year))
        assert got.to_pylist() == rows
        assert got.schema.names == [c[0] for c in MODULE.OUTPUT_COLUMNS]
        assert [str(t) for t in got.schema.types] == [
            str(c[1]) for c in MODULE.OUTPUT_COLUMNS
        ]


def test_each_row_equals_the_input_files_read_directly(lake, capsys):
    """Contra los archivos de entrada leídos tal cual, por clave, sin pasar por el generador del lago."""
    run(lake, capsys)
    got = pq.read_table(table_path(lake, A, 2024)).to_pylist()
    inputs = {}
    for family in FAMILIES:
        root = lake / ("l2" if family == "events" else "l3")
        for row in pq.read_table(partition(root, A, "2024-12", family)).to_pylist():
            inputs.setdefault(row["confirm_agg_trade_id"], {}).update(row)
    assert [r["confirm_agg_trade_id"] for r in got] == [100, 200, 300]
    for row in got:
        merged = inputs[row["confirm_agg_trade_id"]]
        assert {k: row[k] for k in merged} == merged
        assert (row["file_year"], row["file_month"]) == (2024, 12)


def test_the_empty_overshoot_and_the_null_c_column_keep_their_nulls(lake, capsys):
    run(lake, capsys)
    rows = {
        r["confirm_agg_trade_id"]: r
        for r in pq.read_table(table_path(lake, A, 2024)).to_pylist()
    }
    no_os_nulls = [
        name
        for name, _, nullable in MODULE.OUTPUT_COLUMNS
        if nullable and name.startswith("os_")
    ]
    assert {"os_vwap", "os_realized_var", "os_slope", "os_energy_loc"} <= set(
        no_os_nulls
    )
    assert all(rows[200][n] is None for n in no_os_nulls)
    assert rows[200]["extreme_agg_trade_id"] == rows[200]["confirm_agg_trade_id"] == 200
    assert rows[100]["os_vwap"] is not None
    assert rows[300]["c_idle_fraction"] is None and rows[300]["c_slope"] is None
    assert rows[300]["c_t25"] is not None
    assert rows[100]["c_idle_fraction"] is not None


def test_the_columns_are_the_82_of_the_contract_in_order(lake, capsys):
    run(lake, capsys)
    names = [c[0] for c in MODULE.OUTPUT_COLUMNS]
    assert len(names) == 82
    assert names[:11] == [c[0] for c in FILE_COLUMNS["events"]]
    assert names[11:28] == [c[0] for c in FILE_COLUMNS["summaries"][2:]]
    assert names[28:41] == [c[0] for c in FILE_COLUMNS["path"][2:]]
    assert names[41:50] == [c[0] for c in FILE_COLUMNS["fit"][2:]]
    assert names[50:80] == [c[0] for c in FILE_COLUMNS["spectrum"][2:]]
    assert names[80:] == ["file_year", "file_month"]
    assert names.count("theta") == names.count("confirm_agg_trade_id") == 1
    schema = pq.read_schema(table_path(lake, A, 2024))
    assert schema.field("file_year").type == pa.int16()
    assert schema.field("file_month").type == pa.int8()
    assert schema.field("c_slope").type == pa.float64()
    assert schema.field("theta").type == pa.decimal128(9, 8)


def contract_columns(heading: str) -> list[tuple[str, str, bool]]:
    """Las filas de la tabla bajo `### <heading>` de `docs/data-contracts.md`: nombre, tipo y si admite nulos."""
    text = CONTRACT.read_text()
    start = text.index(f"### {heading}")
    section = text[start:].split("\n### ", 1)[0]
    rows = re.findall(r"^\| `(\w+)` \| ([^|]+?) \| (sí|no) \|", section, re.MULTILINE)
    return [(n, t, nullable == "sí") for n, t, nullable in rows]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_declared_columns_are_the_ones_of_the_data_contract(family):
    declared = [(n, str(t), nullable) for n, t, nullable in FILE_COLUMNS[family]]
    assert declared == contract_columns(f"Esquema de `{family}.parquet`")


def test_the_files_table_has_one_row_per_partition_read_also_empty(lake, capsys):
    run(lake, capsys)
    files = pq.read_table(out_dir(lake) / "files.parquet")
    assert files.schema.names == ["theta", "year", "month", "events", "no_os"]
    assert [
        (r["theta"], r["year"], r["month"], r["events"], r["no_os"])
        for r in files.to_pylist()
    ] == [
        (A, 2024, 12, 3, 1),
        (A, 2025, 1, 2, 0),
        (B, 2024, 12, 0, 0),
        (B, 2025, 1, 1, 0),
    ]
    assert isinstance(files.to_pylist()[0]["theta"], str)


def test_the_meta_is_written_last_with_the_totals(lake, capsys, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proj-ops/results/exec-42/")
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9+abc")
    run(lake, capsys)
    meta = read_meta(lake)
    assert meta["script"] == "l3_event_table.py"
    assert meta["ops_tools_version"] == "9.9.9+abc"
    assert meta["execution"] == "exec-42"
    assert meta["date"].endswith("+00:00")
    assert meta["months"] == {"from": "2024-12", "to": "2025-01"}
    assert meta["thetas"] == [A, B]
    assert meta["thetas_read"] == [A, B]
    assert meta["min_theta"] == "0.01"
    assert len(meta["columns"]) == 82
    assert meta["columns"][0] == {
        "name": "reference_price",
        "type": "decimal128(18, 8)",
    }
    assert meta["columns"][-2:] == [
        {"name": "file_year", "type": "int16"},
        {"name": "file_month", "type": "int8"},
    ]
    assert meta["partitions_read"] == 4
    assert meta["rows"] == 6
    assert meta["rows_by_theta"] == {A: 5, B: 1}
    assert meta["tables"] == [
        {"theta": A, "year": 2024, "rows": 3},
        {"theta": A, "year": 2025, "rows": 2},
        {"theta": B, "year": 2025, "rows": 1},
    ]
    assert meta["missing_files"] == []
    assert isinstance(meta["wall_s"], float)


def test_keys_grow_strictly_within_a_theta_across_months_and_years(lake, capsys):
    run(lake, capsys)
    keys = [
        r["confirm_agg_trade_id"]
        for year in (2024, 2025)
        for r in pq.read_table(table_path(lake, A, year)).to_pylist()
    ]
    assert keys == [100, 200, 300, 400, 500]


def test_the_log_has_one_line_per_theta(lake, capsys):
    _, text = run(lake, capsys)
    lines = [line for line in text.splitlines() if line.startswith("θ=")]
    assert [line.split()[0] for line in lines] == [f"θ={A}", f"θ={B}"]
    assert "particiones=2 faltantes=0 filas=5 no_os=1 tablas=2" in lines[0]


def test_min_theta_leaves_only_the_thetas_above_it(lake, capsys):
    run(lake, capsys)
    assert not list(out_dir(lake).glob(f"theta={LOW}*"))
    code, text = run(
        lake, capsys, "--from", "2024-12", "--to", "2025-01", "--sample", "todo"
    )
    assert code == 0
    assert last_line(text)["thetas"] == "3"
    assert (out_dir(lake, "todo") / f"theta={LOW}/year=2024/table.parquet").exists()


def test_a_range_and_a_sample_name_pick_the_files_and_the_folder(lake, capsys):
    code, text = run(
        lake,
        capsys,
        "--min-theta",
        "0.01",
        "--from",
        "2025-01",
        "--to",
        "2025-01",
        "--sample",
        "enero",
    )
    assert code == 0
    assert last_line(text) == {
        "thetas": "2",
        "particiones": "2",
        "faltantes": "0",
        "filas": "3",
    }
    files = pq.read_table(out_dir(lake, "enero") / "files.parquet")
    assert sorted(set(files["year"].to_pylist())) == [2025]
    assert not (out_dir(lake, "enero") / f"theta={A}/year=2024").exists()


def test_it_reads_one_row_group_at_a_time_and_never_a_dataset(
    lake, capsys, monkeypatch
):
    def forbidden(*_a, **_k):
        pytest.fail("no debía leer una tabla entera ni un dataset")

    monkeypatch.setattr(pq, "read_table", forbidden)
    monkeypatch.setattr(pq.ParquetFile, "read", forbidden)
    monkeypatch.setattr(pq, "ParquetDataset", forbidden)
    code, _ = run(lake, capsys)
    assert code == 0


def test_several_readers_give_the_same_tables(lake, capsys):
    run(lake, capsys, "--readers", "1", *ARGS, "--sample", "uno")
    run(lake, capsys, "--readers", "8", *ARGS, "--sample", "ocho")
    for theta, year in ((A, 2024), (A, 2025), (B, 2025)):
        rel = f"theta={theta}/year={year}/table.parquet"
        one = pq.read_table(out_dir(lake, "uno") / rel)
        eight = pq.read_table(out_dir(lake, "ocho") / rel)
        assert one.equals(eight)


# ---- Fallos: la partición queda como faltante y las demás salen bien. ----------------------------


def assert_only_this_partition_is_missing(
    lake, text, theta: str, month: str, reason: str
):
    meta = read_meta(lake)
    assert len(meta["missing_files"]) == 1
    missing = meta["missing_files"][0]
    assert (missing["theta"], missing["month"]) == (theta, month)
    assert reason in missing["reason"]
    if (
        reason != "sin events.parquet"
    ):  # sin events no se anuncia: es lo normal fuera de la serie
        assert f"FALLO θ={theta} {month}" in text
    # Ninguna fila de la partición fallida: las tablas y files.parquet solo traen las demás.
    files = {
        (r["theta"], r["year"], r["month"]): r["events"]
        for r in pq.read_table(out_dir(lake) / "files.parquet").to_pylist()
    }
    year, number = int(month[:4]), int(month[5:])
    assert (theta, year, number) not in files
    assert len(files) == 3
    rows_in_tables = sum(
        pq.read_metadata(p).num_rows for p in out_dir(lake).rglob("table.parquet")
    )
    assert rows_in_tables == sum(files.values()) == meta["rows"]
    assert last_line(text)["faltantes"] == "1"


def test_a_missing_family_makes_the_partition_missing(lake, capsys):
    partition(lake / "l3", A, "2025-01", "fit").unlink()
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(lake, text, A, "2025-01", "falta fit.parquet")
    assert tables_on_disk(lake) == [
        f"theta={A}/year=2024/table.parquet",
        f"theta={B}/year=2025/table.parquet",
    ]
    assert pq.read_metadata(table_path(lake, A, 2024)).num_rows == 3


def test_a_missing_events_file_makes_the_partition_missing(lake, capsys):
    partition(lake / "l2", A, "2025-01", "events").unlink()
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake, text, A, "2025-01", "sin events.parquet"
    )


def test_a_family_with_one_row_less_makes_the_partition_missing(lake, capsys):
    write_file(lake / "l3", A, "2025-01", "path", [400])
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake, text, A, "2025-01", "path.parquet no tiene los row groups"
    )
    assert not table_path(lake, A, 2025).exists()


def test_a_family_with_a_different_key_in_one_row_makes_the_partition_missing(
    lake, capsys
):
    write_file(lake / "l3", A, "2025-01", "spectrum", [400, 501])
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake,
        text,
        A,
        "2025-01",
        "spectrum.parquet: theta o confirm_agg_trade_id distintas",
    )


def test_a_family_with_a_different_theta_makes_the_partition_missing(lake, capsys):
    write_file(lake / "l3", A, "2025-01", "summaries", [400, 500])
    # Mismas claves, otro θ en la segunda fila.
    rows = rows_of("summaries", A, [400, 500])
    rows[1]["theta"] = Decimal(B)
    table = pa.Table.from_pylist(rows, schema=schema_of("summaries"))
    pq.write_table(
        table, partition(lake / "l3", A, "2025-01", "summaries"), row_group_size=2
    )
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake, text, A, "2025-01", "summaries.parquet: theta o"
    )


def test_a_key_that_does_not_grow_between_two_months_makes_the_later_one_missing(
    lake, capsys
):
    write_partition(lake / "l2", lake / "l3", A, "2025-01", [250, 260])
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(lake, text, A, "2025-01", "no crece: 250")
    assert pq.read_metadata(table_path(lake, A, 2024)).num_rows == 3


def test_keys_that_repeat_inside_a_month_make_it_missing(lake, capsys):
    write_partition(lake / "l2", lake / "l3", A, "2025-01", [400, 400])
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake, text, A, "2025-01", "no crece dentro del row group"
    )


def test_a_file_with_another_schema_makes_the_partition_missing(lake, capsys):
    other = pa.schema(
        [
            pa.field(n, pa.float32() if n == "c_energy_loc" else t, nullable=nullable)
            for n, t, nullable in FILE_COLUMNS["spectrum"]
        ]
    )
    write_file(lake / "l3", A, "2025-01", "spectrum", [400, 500], schema=other)
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake, text, A, "2025-01", "spectrum.parquet con otro esquema"
    )


def test_a_file_that_allows_nulls_where_the_contract_does_not_makes_the_partition_missing(
    lake, capsys
):
    # Mismos nombres y tipos que el contrato, pero todos los campos anulables.
    lax = pa.schema([pa.field(n, t, nullable=True) for n, t, _ in FILE_COLUMNS["fit"]])
    write_file(lake / "l3", A, "2025-01", "fit", [400, 500], schema=lax)
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(
        lake, text, A, "2025-01", "fit.parquet con otro esquema"
    )


def test_a_read_that_fails_while_copying_after_writing_rows_is_not_a_missing_partition(
    lake, capsys, monkeypatch
):
    # A/2024-12 tiene dos row groups (2 y 1 filas). La primera pasada solo lee theta y la clave; la
    # segunda falla al leer las columnas de datos del row group 1, con 2 filas ya escritas.
    original = pq.ParquetFile.read_row_group

    def flaky(self, i, columns=None, *rest, **kwargs):
        if i == 1 and columns is not None and "c_ticks" in columns:
            raise OSError("página corrupta")
        return original(self, i, columns, *rest, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", flaky)
    code, text = run(lake, capsys, *ARGS, "--readers", "1")
    assert code == 1
    assert f"FALLO θ={A} 2024-12: falló a medias tras escribir 2 filas" in text
    assert "OSError: página corrupta" in text
    assert "relanza con otro --sample" in text
    assert "no suman lo mismo" not in text
    assert not (out_dir(lake) / "meta.json").exists()
    assert not (out_dir(lake) / "files.parquet").exists()


def test_a_unreadable_file_makes_the_partition_missing(lake, capsys):
    partition(lake / "l3", A, "2025-01", "path").write_bytes(b"no es parquet")
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(lake, text, A, "2025-01", "ArrowInvalid")


def test_a_missing_partition_does_not_stop_the_next_months_of_the_theta(lake, capsys):
    partition(lake / "l3", A, "2024-12", "fit").unlink()
    code, text = run(lake, capsys)
    assert code == 0
    assert_only_this_partition_is_missing(lake, text, A, "2024-12", "falta fit.parquet")
    assert pq.read_metadata(table_path(lake, A, 2025)).num_rows == 2


# ---- Salida, usos y cruce interno. ---------------------------------------------------------------


def test_an_existing_meta_is_not_overwritten_and_nothing_is_read(
    lake, capsys, monkeypatch
):
    dest = out_dir(lake)
    dest.mkdir(parents=True)
    (dest / "meta.json").write_text('{"previa": true}')
    monkeypatch.setattr(MODULE, "build_theta", lambda *_: pytest.fail("no debía leer"))
    code, text = run(lake, capsys)
    assert code == 2
    assert "ya existe" in text
    assert sorted(p.name for p in dest.iterdir()) == ["meta.json"]
    assert json.loads((dest / "meta.json").read_text()) == {"previa": True}


def test_tables_files_and_meta_that_do_not_add_up_write_no_meta_and_exit_1(
    lake, capsys, monkeypatch
):
    monkeypatch.setattr(
        MODULE.ThetaResult, "events", lambda self: sum(f[2] for f in self.files) + 1
    )
    code, text = run(lake, capsys)
    assert code == 1
    assert "no suman lo mismo" in text
    assert not (out_dir(lake) / "meta.json").exists()
    assert not (out_dir(lake) / "files.parquet").exists()
    assert last_line(text)["particiones"] == "4"


def test_a_failed_write_exits_1_without_a_meta(lake, capsys, monkeypatch):
    def broken(*_):
        raise OSError("sin permiso")

    monkeypatch.setattr(MODULE.YearWriter, "write", broken)
    code, text = run(lake, capsys)
    # Un fallo de escritura no es un faltante: es un fallo de la corrida.
    assert code == 1
    assert not (out_dir(lake) / "meta.json").exists()
    assert "FALLO no se pudo escribir" in text
    assert "sin permiso" in text


def test_without_files_it_exits_1_and_writes_nothing(tmp_path, capsys):
    (tmp_path / "l2").mkdir()
    (tmp_path / "l3").mkdir()
    write_catalog(tmp_path)
    code, text = run(tmp_path, capsys, "--readers", "2")
    assert code == 1
    assert "FALLO sin events.parquet" in text
    assert not (tmp_path / "analysis").exists()


def test_all_partitions_missing_in_the_range_exits_1_without_a_meta(lake, capsys):
    code, text = run(lake, capsys, "--from", "2024-01", "--to", "2024-01")
    assert code == 1
    assert last_line(text) == {
        "thetas": "0",
        "particiones": "0",
        "faltantes": "3",
        "filas": "0",
    }
    assert not (out_dir(lake, "2024-01_2024-01") / "meta.json").exists()


def test_a_min_theta_above_the_catalog_exits_1(lake, capsys):
    code, text = run(lake, capsys, "--min-theta", "0.5")
    assert code == 1
    assert "ningún θ" in text


@pytest.mark.parametrize(
    "extra",
    [
        ("--from", "2024-13"),
        ("--from", "2025-01", "--to", "2024-12"),
        ("--readers", "0"),
        ("--sample", "../fuera"),
        ("--sample", ".."),
        ("--min-theta", "1"),
        ("--min-theta", "-0.1"),
        ("--min-theta", "abc"),
    ],
)
def test_bad_usage_exits_2(lake, capsys, extra):
    with pytest.raises(SystemExit) as exc:
        run(lake, capsys, *extra)
    assert exc.value.code == 2


def test_without_roots_or_project_it_exits_2():
    with pytest.raises(SystemExit) as exc:
        MODULE.main([])
    assert exc.value.code == 2
