"""La familia L2e (`breakeven.parquet`) en la capa: CLI, ruta con `cost=`, frontera, esqueleto,
verificación contra L2, linaje y memoria (ITSC-441).

El motor y la regla del cruce son de ITSC-440 (`test_l3_breakeven.py`); aquí se prueba la conexión.
"""

import threading
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cli_support import emitted, env_for, l3_files, write_catalog
from l3_dc_descriptors import cli, native
from l3_dc_descriptors.cli import main
from l3_dc_descriptors.errors import BreakevenMismatch
from l3_dc_descriptors.extended import breakeven_path
from l3_dc_descriptors.frontier import invalid_reason, list_breakeven, scan_frontiers
from l3_dc_descriptors.schema import (
    BREAKEVEN_SCHEMA,
    BREAKEVEN_STATE_VERSION,
    cost_scaled,
    cost_text,
)
from l3_dc_descriptors.summarize import DEFAULT_KEY
from l3_lake import M1, M2, M3, build_lake, fixture_ticks, month_cuts

TICKS = fixture_ticks()
SMALL = 100_000
SERIES = ["--series-start", "2017-08"]
BACKFILL = ["--mode", "backfill", *SERIES]
PARTITION = "provider=binance/market=spot/asset=BTCUSDT"
COST, OTHER = "0.002", "0.0005"


@pytest.fixture
def lake(tmp_path):
    return build_lake(tmp_path, TICKS, month_cuts(TICKS, 1500, 3000))


@pytest.fixture
def catalog(tmp_path, lake):
    return write_catalog(tmp_path / "thetas.yaml", lake.thetas)


@pytest.fixture
def root(tmp_path):
    return tmp_path / "l2e"


def theta_text(theta: int) -> str:
    return f"{Decimal(theta).scaleb(-8):.8f}"


def run(lake, tmp_path, catalog, *argv, **extra) -> int:
    return main(list(argv), env_for(lake, tmp_path, catalog, **extra))


def with_summaries(lake, tmp_path, catalog) -> None:
    assert run(lake, tmp_path, catalog, *BACKFILL) == 0


def be_args(root, cost=COST) -> list[str]:
    return ["--family", "breakeven", "--cost", cost, "--extended-root", str(root)]


def be_file(root, theta: int, month, cost=COST):
    return breakeven_path(root, DEFAULT_KEY, cost_text(cost), theta_text(theta), month)


def l2_rows(lake, theta: int, month) -> list[dict]:
    path = (
        lake.l2
        / PARTITION
        / f"theta={theta_text(theta)}/year={month[0]}/month={month[1]:02d}/events.parquet"
    )
    return pq.read_table(path).to_pylist()


def crossing_level(row: dict, cost: str) -> tuple[Decimal, bool]:
    """El nivel `confirm_price × (1 ± cost)` y si el extremo lo cumple, en `Decimal` exacto."""
    sign = 1 if row["direction"] == 1 else -1
    level = row["confirm_price"] * (1 + sign * Decimal(cost))
    return level, (row["extreme_price"] - level) * sign >= 0


# ---------------------------------------------------------------------------------------
# Criterios 1 y 2: argumentos


@pytest.mark.parametrize(
    "cost",
    ["0", "1", "-0.1", "1.5", "0.123456789", "abc", "0,002", "nan", "inf", ""],
)
def test_an_invalid_cost_ends_before_reading_data(
    lake, tmp_path, catalog, root, cost, capsys
):
    code = run(lake, tmp_path, catalog, *BACKFILL, *be_args(root, cost))
    assert code == 2
    error = capsys.readouterr().err
    assert "--cost" in error
    assert "0 < cost < 1" in error
    assert emitted(tmp_path) == []
    assert not root.exists()
    assert l3_files(lake) == []


def test_breakeven_requires_a_cost_with_no_default(
    lake, tmp_path, catalog, root, capsys
):
    code = run(
        lake, tmp_path, catalog, *BACKFILL, "--family", "breakeven",
        "--extended-root", str(root),
    )  # fmt: skip
    assert code == 2
    assert "exige --cost" in capsys.readouterr().err
    assert not root.exists()


@pytest.mark.parametrize("family", ["summaries", "path", "fit", "spectrum"])
def test_other_families_reject_cost(lake, tmp_path, catalog, family, capsys):
    code = run(lake, tmp_path, catalog, *BACKFILL, "--family", family, "--cost", COST)
    assert code == 2
    assert "solo de --family breakeven" in capsys.readouterr().err
    assert l3_files(lake) == []


def test_breakeven_without_a_root_ends_before_reading_data(
    lake, tmp_path, catalog, capsys
):
    code = run(
        lake, tmp_path, catalog, *BACKFILL, "--family", "breakeven", "--cost", COST
    )
    assert code == 2
    error = capsys.readouterr().err
    assert "--extended-root" in error
    assert "L2E_ROOT" in error
    assert emitted(tmp_path) == []


def test_the_root_comes_from_the_variable_when_the_flag_is_missing(
    lake, tmp_path, catalog, root
):
    with_summaries(lake, tmp_path, catalog)
    args = ["--family", "breakeven", "--cost", COST]
    assert run(lake, tmp_path, catalog, *BACKFILL, *args, L2E_ROOT=str(root)) == 0
    for theta in lake.thetas:
        for month in lake.months:
            assert pq.ParquetFile(be_file(root, theta, month)).metadata.num_rows


def test_other_families_do_not_need_the_root(lake, tmp_path, catalog):
    assert run(lake, tmp_path, catalog, *BACKFILL) == 0
    assert run(lake, tmp_path, catalog, *BACKFILL, "--family", "path") == 0


# ---------------------------------------------------------------------------------------
# Criterios 3, 5, 7 y 9: ruta, esqueleto, pie, linaje y dos costos conviviendo


def test_backfill_writes_one_row_per_event_under_cost_and_repeats_the_skeleton(
    lake, tmp_path, catalog, root
):
    with_summaries(lake, tmp_path, catalog)
    before = {p: p.read_bytes() for p in l3_files(lake)}

    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0

    reached = 0
    for theta in lake.thetas:
        for month in lake.months:
            path = be_file(root, theta, month)
            assert f"/{PARTITION}/cost=0.00200000/theta={theta_text(theta)}/" in path
            file = pq.ParquetFile(path)
            assert file.schema_arrow.remove_metadata().equals(BREAKEVEN_SCHEMA)
            meta = file.schema_arrow.metadata
            assert meta[b"state_version"] == BREAKEVEN_STATE_VERSION.encode()
            assert meta[b"cost"] == b"0.00200000"
            events = l2_rows(lake, theta, month)
            assert file.metadata.num_rows == len(events)
            summaries = pq.ParquetFile(
                path.replace(str(root), str(lake.l3))
                .replace("cost=0.00200000/", "")
                .replace("breakeven", "summaries")
            )
            assert [
                file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)
            ] == [
                summaries.metadata.row_group(i).num_rows
                for i in range(summaries.num_row_groups)
            ]
            rows = file.read().to_pylist()
            for row, event in zip(rows, events, strict=True):
                assert row["confirm_agg_trade_id"] == event["confirm_agg_trade_id"]
                level, meets = crossing_level(event, COST)
                assert row["be_reached"] == meets
                reached += meets
                if meets:
                    sign = 1 if event["direction"] == 1 else -1
                    assert (row["be_price"] - level) * sign >= 0
                    assert (event["extreme_price"] - row["be_price"]) * sign >= 0
                    assert (
                        event["confirm_time"] < row["be_time"] <= event["extreme_time"]
                    )
                else:
                    assert row["be_price"] is None
                    assert row["be_time"] is None
                    assert row["be_agg_trade_id"] is None
    assert reached > 0  # la prueba ejercita el camino con cruce
    # Ni S ni ninguna otra familia cambia un byte.
    assert {p: p.read_bytes() for p in l3_files(lake)} == before


def test_a_second_cost_writes_beside_the_first_and_does_not_touch_it(
    lake, tmp_path, catalog, root
):
    with_summaries(lake, tmp_path, catalog)
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    bytes_first = {
        (t, m): Path(be_file(root, t, m)).read_bytes()
        for t in lake.thetas
        for m in lake.months
    }

    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root, OTHER)) == 0

    for (theta, month), data in bytes_first.items():
        assert Path(be_file(root, theta, month)).read_bytes() == data
        other = be_file(root, theta, month, OTHER)
        assert "cost=0.00050000" in other
        assert pq.ParquetFile(other).schema_arrow.metadata[b"cost"] == b"0.00050000"
    rows = {
        cost: pq.read_table(be_file(root, SMALL, M2, cost))
        .column("be_reached")
        .to_pylist()
        for cost in (COST, OTHER)
    }
    # Un costo menor se alcanza en al menos los mismos eventos.
    assert all(b or not a for a, b in zip(rows[COST], rows[OTHER], strict=True))


def test_the_lineage_and_the_timing_carry_family_and_cost(
    lake, tmp_path, catalog, root
):
    with_summaries(lake, tmp_path, catalog)
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    summary = [
        r["details"]
        for r in emitted(tmp_path, "summaries_summary")
        if r["details"]["family"] == "breakeven"
    ]
    assert len(summary) == len(lake.thetas) * len(lake.months)
    for details in summary:
        assert details["cost"] == "0.00200000"
        assert details["content_hash"]
        assert details["l2_events_content_hash"]
        assert "unassigned_ticks" not in details
    timing = [
        r["details"]
        for r in emitted(tmp_path, "unit_timing")
        if r["details"]["family"] == "breakeven"
    ]
    assert len(timing) == len(lake.months)
    assert {d["cost"] for d in timing} == {"0.00200000"}
    # Las demás familias no llevan `cost`.
    assert all(
        "cost" not in r["details"]
        for r in emitted(tmp_path, "unit_timing")
        if r["details"]["family"] == "summaries"
    )


def test_the_same_content_hash_before_and_after_another_family(
    lake, tmp_path, catalog, root
):
    """Correr breakeven en medio no cambia un `content_hash` de otra familia (criterio 10)."""
    with_summaries(lake, tmp_path, catalog)

    def path_hashes() -> list[dict]:
        return [
            r["details"]
            for r in emitted(tmp_path, "summaries_summary")
            if r["details"]["family"] == "path"
        ]

    assert run(lake, tmp_path, catalog, *BACKFILL, "--family", "path") == 0
    before = {(d["theta"], d["content_hash"]) for d in path_hashes()}
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    rerun = [*BACKFILL, "--from", "2017-08", "--force", "--family", "path"]
    assert run(lake, tmp_path, catalog, *rerun) == 0
    after = {(d["theta"], d["content_hash"]) for d in path_hashes()}
    assert after == before
    assert len(path_hashes()) == 2 * len(lake.thetas) * len(lake.months)


# ---------------------------------------------------------------------------------------
# Criterio 5: sin summaries.parquet


def test_breakeven_needs_summaries_parquet_of_the_month(lake, tmp_path, catalog, root):
    code = run(lake, tmp_path, catalog, *BACKFILL, *be_args(root))
    assert code == 1
    assert not root.exists() or list(root.rglob("*.parquet")) == []
    missing = emitted(tmp_path, "family_skeleton_missing")
    assert {r["details"]["theta"] for r in missing} == {
        theta_text(t) for t in lake.thetas
    }
    assert {r["details"]["family"] for r in missing} == {"breakeven"}


# ---------------------------------------------------------------------------------------
# Criterio 4: frontera por (cost, θ)


def frontier_of(lake, root, cost=COST, theta=SMALL) -> int | None:
    listed = list_breakeven(str(root), DEFAULT_KEY, cost_text(cost))
    summaries = {
        t: {(m[0] * 12 + m[1] - 1): {"summaries.parquet"} for m in lake.months}
        for t in lake.thetas
    }
    found = scan_frontiers(
        [theta], listed, M1, str(lake.l3), str(lake.l2), DEFAULT_KEY, "breakeven",
        summaries, 1, None, str(root), cost_text(cost),
    )  # fmt: skip
    return found[theta].reached


def ordinal(month) -> int:
    return month[0] * 12 + month[1] - 1


def test_the_frontier_is_per_cost_and_theta(lake, tmp_path, catalog, root):
    with_summaries(lake, tmp_path, catalog)
    assert frontier_of(lake, root) is None
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    assert frontier_of(lake, root) == ordinal(M3)
    # Otro costo no tiene nada escrito: su frontera es otra.
    assert frontier_of(lake, root, OTHER) is None


def test_a_file_with_another_cost_state_version_or_schema_is_invalid_and_rolls_back(
    lake, tmp_path, catalog, root
):
    with_summaries(lake, tmp_path, catalog)
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    target = be_file(root, SMALL, M2)
    original = pq.read_table(target)

    def rewrite(table, metadata):
        pq.write_table(
            table.replace_schema_metadata(metadata), target, row_group_size=5
        )

    rewrite(original, {"state_version": BREAKEVEN_STATE_VERSION, "cost": "0.00300000"})
    reason = invalid_reason(
        str(lake.l3), str(lake.l2), DEFAULT_KEY, SMALL, M2, "breakeven",
        family_root=str(root), cost="0.00200000",
    )  # fmt: skip
    assert "cost 0.00300000" in reason
    assert frontier_of(lake, root) == ordinal(M1)

    rewrite(original, {"state_version": "9.9.9", "cost": "0.00200000"})
    assert "state_version 9.9.9" in invalid_reason(
        str(lake.l3), str(lake.l2), DEFAULT_KEY, SMALL, M2, "breakeven",
        family_root=str(root), cost="0.00200000",
    )  # fmt: skip

    rewrite(
        original.drop_columns(["be_time"]),
        {"state_version": "1.0.0", "cost": "0.00200000"},
    )
    assert "esquema" in invalid_reason(
        str(lake.l3), str(lake.l2), DEFAULT_KEY, SMALL, M2, "breakeven",
        family_root=str(root), cost="0.00200000",
    )  # fmt: skip
    # Otro θ del mismo costo no se mueve.
    assert frontier_of(lake, root, theta=lake.thetas[-1]) == ordinal(M3)


def test_backfill_reprocesses_from_the_regressed_month(lake, tmp_path, catalog, root):
    with_summaries(lake, tmp_path, catalog)
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    target = be_file(root, SMALL, M2)
    good = Path(target).read_bytes()
    table = pq.read_table(target)
    pq.write_table(
        table.replace_schema_metadata({"state_version": "1.0.0", "cost": "0.00900000"}),
        target,
        row_group_size=5,
    )
    # Sin `--from` el rango empieza en el piso y la frontera retrocedida lo cubre.
    assert run(lake, tmp_path, catalog, *BACKFILL, *be_args(root)) == 0
    assert pq.read_table(target).equals(pq.read_table(pa.BufferReader(good)))
    assert pq.ParquetFile(target).schema_arrow.metadata[b"cost"] == b"0.00200000"


def test_monthly_writes_the_month_when_the_frontier_is_the_previous_one(
    lake, tmp_path, catalog, root
):
    with_summaries(lake, tmp_path, catalog)
    first = ["--mode", "monthly", *SERIES, "--from", "2017-08", *be_args(root)]
    assert run(lake, tmp_path, catalog, *first) == 0
    assert pq.ParquetFile(be_file(root, SMALL, M1))
    assert not Path(be_file(root, SMALL, M2)).exists()
    second = ["--mode", "monthly", *SERIES, "--from", "2017-09", *be_args(root)]
    assert run(lake, tmp_path, catalog, *second) == 0
    assert pq.ParquetFile(be_file(root, SMALL, M2))


# ---------------------------------------------------------------------------------------
# Criterio 6: verificación al escribir


def test_a_sealed_row_group_that_breaks_the_contract_fails_the_unit_and_writes_nothing(
    lake, tmp_path, catalog, root, monkeypatch, capsys
):
    with_summaries(lake, tmp_path, catalog)
    real = native.to_batch

    def flipped(theta, sealed, family="summaries"):
        position, index, batch = real(theta, sealed, family)
        if family != "breakeven":
            return position, index, batch
        column = batch.column("be_reached").to_pylist()
        column[0] = not column[0]  # una fila que contradice a L2 (y a sus nulos)
        return (
            position,
            index,
            batch.set_column(
                batch.schema.get_field_index("be_reached"),
                batch.schema.field("be_reached"),
                pa.array(column, pa.bool_()),
            ),
        )

    monkeypatch.setattr(native, "to_batch", flipped)
    code = run(lake, tmp_path, catalog, *BACKFILL, *be_args(root))
    assert code == 1
    assert "breakeven no cumple el contrato contra L2" in capsys.readouterr().err
    assert not root.exists() or list(root.rglob("*.parquet")) == []


def make_events(rows):
    """Un `BreakevenEvents` sobre filas de L2 a mano, sin archivo: lo que `tap` anota."""
    from l3_dc_descriptors.extended import BreakevenEvents

    events = BreakevenEvents.__new__(BreakevenEvents)
    events._cost = cost_scaled("0.002")
    types = ("<i8",) * 4 + ("i1", "<i8", "<i8")
    events._kept = {
        0: tuple(np.array(c, dtype=t) for c, t in zip(rows, types, strict=True))
    }
    events._keep_lock = threading.Lock()
    return events


def batch_of(reached, price, time, ident):
    return pa.RecordBatch.from_arrays(
        [
            pa.array(reached, pa.bool_()),
            pa.array(price, pa.decimal128(18, 8)),
            pa.array(time, pa.int64()),
            pa.array(ident, pa.int64()),
        ],
        names=["be_reached", "be_price", "be_time", "be_agg_trade_id"],
    )


def one_event(direction=1, confirm_price=10_000_000_000, extreme_price=10_020_000_000):
    # confirm 10 (id 10, t 1000), extremo (id 20, t 2000); precios en escala 10⁸.
    return ([10], [20], [1000], [2000], [direction], [confirm_price], [extreme_price])


def test_verify_accepts_a_valid_row_and_checks_every_invariant():
    ok = batch_of([True], [Decimal("100.2")], [1500], [15])
    # Un precio 100,2 es el nivel de un upturn con cost 0,002: cumple, a 10⁻⁸ por debajo no.
    one = make_events(
        one_event(confirm_price=10_000_000_000, extreme_price=10_020_000_000)
    )
    assert one.verify(0, ok) is None
    below = make_events(one_event(extreme_price=10_019_999_999))
    assert below.verify(0, batch_of([False], [None], [None], [None])) is None
    wrong = make_events(one_event(extreme_price=10_019_999_999))
    assert "be_reached es True" in wrong.verify(
        0, batch_of([True], [Decimal("100.2")], [1500], [15])
    )
    cases = {
        "be_agg_trade_id fuera": batch_of([True], [Decimal("100.2")], [1500], [10]),
        "be_agg_trade_id fuera ": batch_of([True], [Decimal("100.2")], [1500], [21]),
        "be_time fuera": batch_of([True], [Decimal("100.2")], [1000], [15]),
        "be_price pasa de extreme_price": batch_of(
            [True], [Decimal("100.3")], [1500], [15]
        ),
        "be_price no cumple el nivel": batch_of(
            [True], [Decimal("100.19999999")], [1500], [15]
        ),
    }
    for message, batch in cases.items():
        found = make_events(one_event()).verify(0, batch)
        assert found is not None
        assert message.strip() in found
    nulls = make_events(one_event()).verify(
        0, batch_of([True], [Decimal("100.2")], [None], [15])
    )
    assert "be_time es nulo" in nulls
    value = make_events(one_event()).verify(
        0, batch_of([False], [Decimal("100.2")], [None], [None])
    )
    assert "be_price no es nulo" in value


def test_verify_mirrors_a_downturn():
    # confirm 100, downturn: nivel 99,8; extremo 99,7; el cruce en 99,8 es válido, en 99,9 no.
    event = one_event(direction=-1, extreme_price=9_970_000_000)
    assert (
        make_events(event).verify(0, batch_of([True], [Decimal("99.8")], [1500], [15]))
        is None
    )
    assert "no cumple el nivel" in make_events(event).verify(
        0, batch_of([True], [Decimal("99.9")], [1500], [15])
    )
    assert "pasa de extreme_price" in make_events(event).verify(
        0, batch_of([True], [Decimal("99.6")], [1500], [15])
    )


def test_the_exact_level_is_decided_in_integers_not_floats():
    # Precios cerca de 10¹⁸ (sin escalar): `float64` no distingue una unidad; el entero sí.
    big = 999_999_999_999_999_000
    level = (
        big * (10**8 + 200_000) // 10**8
    )  # el producto no es múltiplo: se compara exacto
    events = make_events(one_event(confirm_price=big, extreme_price=level + 1))
    exact = (level + 1) * 10**8 - big * (10**8 + 200_000)
    assert (exact >= 0) == events._meets(
        np.array([1], "i1"), np.array([big], "<i8"), np.array([level + 1], "<i8")
    )[0]


def test_a_missing_row_group_of_l2_is_reported():
    events = make_events(one_event())
    assert events.verify(3, batch_of([False], [None], [None], [None])) is not None


def test_breakeven_mismatch_has_no_check_type_and_names_theta_and_month():
    error = BreakevenMismatch("0.00010000", (2017, 8), "row group 0, evento 10: x")
    assert error.check_type is None
    assert "0.00010000" in str(error)
    assert "2017-08" in str(error)


# ---------------------------------------------------------------------------------------
# Criterio 8: memoria


def test_the_open_event_figure_is_the_one_of_this_family():
    from l3_dc_descriptors import summarize
    from l3_dc_descriptors.boundaries import BOUNDARY_ROW_BYTES

    assert (
        summarize.EVENT_BYTES["breakeven"]
        == summarize.BREAKEVEN_STATE_BYTES + BOUNDARY_ROW_BYTES
        == 177
    )
    assert summarize.EVENT_BYTES["breakeven"] != summarize.EVENT_BYTES["summaries"]


def test_cli_accepts_breakeven_among_the_families():
    assert "breakeven" in cli.FAMILIES
