"""La familia L2e (`breakeven.parquet`, TRD-L3 §7.2.4): el motor nativo contra la referencia de
Python puro (`beref`) en los ocho casos a mano del criterio 7 de ITSC-440 y en series aleatorias
(ITSC-440, ADR-L3-20).

Se maneja `dc_pyo3.Engine` por los adaptadores de `l3_dc_descriptors.native` (`push_boundaries`,
`push`, `to_batch`), sin `FamilyWriter` ni lago: la familia aún no se conecta a la capa (card 2).
"""

import random
from decimal import Decimal
from itertools import pairwise, permutations

import beref
import dc_pyo3
import numpy as np
import pyarrow as pa
import pytest
from l3_dc_descriptors import native
from l3_dc_descriptors.schema import (
    BREAKEVEN_FAMILY,
    BREAKEVEN_SCHEMA,
    BREAKEVEN_STATE_VERSION,
    COST_SCALE,
    DECIMAL,
    cost_scaled,
    cost_text,
)

THETA = Decimal("0.001")
SCALE = 10**8


def scaled(price: Decimal) -> int:
    return int(price.scaleb(8))


class Series:
    """Los ticks de un mes sintético y sus eventos: `(r, c, e, direction)` con la confirmación en
    los ticks `[r, c)` y el overshoot en `[c, e)` (posiciones en la serie)."""

    def __init__(self, ticks: list[tuple[int, int, int]]) -> None:
        self.ids = [t[0] for t in ticks]
        self.time = [t[1] for t in ticks]
        self.price = [t[2] for t in ticks]  # enteros × 10⁸
        self.events: list[tuple[int, int, int, int]] = []

    def __len__(self) -> int:
        return len(self.ids)

    def candidates(self, c: int, e: int) -> list[beref.Tick]:
        return [
            (self.ids[k], self.time[k], Decimal(self.price[k]).scaleb(-8))
            for k in range(c, e)
        ]

    def events_batch(self) -> pa.RecordBatch:
        def prices(values):
            return pa.array([Decimal(v).scaleb(-8) for v in values], DECIMAL)

        r, c, e, d = (list(col) for col in zip(*self.events, strict=True))
        confirm_price = [self.price[k - 1] for k in c]
        extreme = [
            (max if dr == 1 else min)(self.price[ci:ei], default=self.price[ci - 1])
            for ci, ei, dr in zip(c, e, d, strict=True)
        ]
        return pa.record_batch(
            {
                "reference_agg_trade_id": pa.array(
                    [self.ids[k - 1] for k in r], pa.int64()
                ),
                "confirm_agg_trade_id": pa.array(
                    [self.ids[k - 1] for k in c], pa.int64()
                ),
                "confirm_time": pa.array([self.time[k - 1] for k in c], pa.int64()),
                "extreme_agg_trade_id": pa.array(
                    [self.ids[k - 1] for k in e], pa.int64()
                ),
                "direction": pa.array(d, pa.int8()),
                "confirm_price": prices(confirm_price),
                "extreme_price": prices(extreme),
                "reference_price": prices([self.price[k - 1] for k in r]),
                "reference_time": pa.array([self.time[k - 1] for k in r], pa.int64()),
                "extreme_time": pa.array([self.time[k - 1] for k in e], pa.int64()),
            }
        )

    def row_group(self, lo: int, hi: int) -> tuple[np.ndarray, list[pa.Array]]:
        ids = np.array(self.ids[lo:hi], "<i8")
        n = hi - lo
        return ids, [
            pa.array(self.time[lo:hi], pa.int64()),
            pa.array([Decimal(p).scaleb(-8) for p in self.price[lo:hi]], DECIMAL),
            pa.array([Decimal(1)] * n, DECIMAL),
            pa.array([False] * n, pa.bool_()),
        ]


def run(
    series: Series,
    cuts: list[int],
    order: list[int],
    threads: int,
    cost: Decimal,
    rows: list[int] | None = None,
) -> tuple[pa.Table, list]:
    """El motor sobre la serie cortada en `cuts` (posiciones donde empieza un row group), con los
    row groups empujados en `order`. Devuelve la tabla de salida y los bytes crudos de cada row
    group sellado (para comparar corridas bit a bit)."""
    batch = series.events_batch()
    engine = native.new_engine(
        [THETA],
        [rows or [batch.num_rows]],
        threads,
        BREAKEVEN_FAMILY,
        cost=cost_scaled(cost),
    )
    try:
        native.push_boundaries(engine, 0, batch)
        edges = [0, *cuts, len(series)]
        bounds = list(pairwise(edges))
        batches, raw = [], []

        def drain() -> None:
            while (sealed := engine.pop_sealed()) is not None:
                raw.append(
                    (
                        [bytes(memoryview(c)) for c in sealed[3]],
                        [
                            None if m is None else (bytes(memoryview(m[0])), m[1])
                            for m in sealed[4]
                        ],
                    )
                )
                batches.append(native.to_batch(THETA, sealed, BREAKEVEN_FAMILY)[2])

        for k in order:
            ids, columns = series.row_group(*bounds[k])
            native.push(engine, k, ids, columns, False)
            drain()
        engine.finish()
        drain()
    finally:
        engine.close()
    return pa.Table.from_batches(batches, schema=BREAKEVEN_SCHEMA), raw


def crossing(row: dict) -> beref.Crossing | None:
    if not row["be_reached"]:
        assert row["be_price"] is None
        assert row["be_time"] is None
        assert row["be_agg_trade_id"] is None
        return None
    return row["be_price"], row["be_time"], row["be_agg_trade_id"]


def hand_series(case: dict) -> Series:
    rows = [(9, 900, scaled(Decimal("99.5"))), (10, 1000, scaled(beref.CONFIRM_PRICE))]
    rows += [
        (i, t, scaled(Decimal(p))) for i, t, p in case["overshoot"] + case["after"]
    ]
    series = Series(rows)
    series.events = [(1, 2, 2 + len(case["overshoot"]), case["direction"])]
    return series


@pytest.mark.parametrize("case", beref.CASES, ids=lambda c: c["name"])
def test_the_reference_gives_the_hand_value(case):
    ticks = beref.ticks(case["overshoot"])
    got = beref.breakeven(ticks, beref.CONFIRM_PRICE, case["direction"], beref.COST)
    assert got == beref.wanted(case)


@pytest.mark.parametrize("case", beref.CASES, ids=lambda c: c["name"])
@pytest.mark.parametrize("threads", [1, 4])
def test_the_engine_gives_the_hand_value(case, threads):
    series = hand_series(case)
    table, _ = run(series, [], [0], threads, beref.COST)
    (row,) = table.to_pylist()
    assert row["theta"] == THETA
    assert row["confirm_agg_trade_id"] == beref.CONFIRM_ID
    assert crossing(row) == beref.wanted(case)


@pytest.mark.parametrize("case", beref.CASES, ids=lambda c: c["name"])
def test_the_hand_cases_give_the_same_bytes_in_every_cut_and_order(case):
    series = hand_series(case)
    baseline = run(series, [], [0], 1, beref.COST)
    for cut in range(1, len(series)):
        for order in ([0, 1], [1, 0]):
            for threads in (1, 4):
                again = run(series, [cut], order, threads, beref.COST)
                assert again[1] == baseline[1], (case["name"], cut, order)
                assert again[0].equals(baseline[0])


def test_an_instant_split_between_row_groups_keeps_the_highest_id_of_the_group():
    # El cruce (11, 2000, 100,3) en un row group y, en el siguiente, un tick del mismo instante que
    # no cumple (12, 2000, 100,1): el grupo llega hasta el id 12 y el precio es el del que cumple.
    case = {
        "direction": 1,
        "overshoot": [(11, 2000, "100.3"), (12, 2000, "100.1"), (13, 3000, "100.9")],
        "after": [],
    }
    series = hand_series(case)
    for order in ([0, 1, 2], [2, 1, 0], [1, 0, 2], [1, 2, 0]):
        table, _ = run(series, [3, 4], order, 4, beref.COST)
        (row,) = table.to_pylist()
        assert crossing(row) == (Decimal("100.3"), 2000, 12), order


def test_a_front_that_arrives_before_its_crossing_is_not_lost():
    # H1 de la revisión de ITSC-440: el tick 11 (sin cruce) y el 13 (mismo instante que el cruce,
    # sin cumplir) no son vecinos; si el 12 (el cruce) llega al final, el id del grupo del
    # instante 3000 sigue siendo 13 en cualquier orden y con cualquier número de hilos.
    case = {
        "direction": 1,
        "overshoot": [(11, 2000, "100.1"), (12, 3000, "100.3"), (13, 3000, "100.1")],
        "after": [],
    }
    series = hand_series(case)
    for order in permutations(range(3)):
        for threads in (1, 4):
            table, _ = run(series, [3, 4], list(order), threads, beref.COST)
            (row,) = table.to_pylist()
            assert crossing(row) == (Decimal("100.3"), 3000, 13), (order, threads)


def random_series(seed: int) -> Series:
    """Una caminata con empates de tiempo y huecos de id, cortada en eventos consecutivos."""
    rng = random.Random(seed)
    n = 900
    ids, times, prices = [], [], []
    i, t, p = 0, 1000, 10_000_000_000  # el precio 100 × 10⁸
    for _ in range(n):
        i += 1 + (rng.randint(1, 3) if rng.random() < 0.15 else 0)
        t += 0 if rng.random() < 0.35 else rng.randint(1, 4)
        p += 0 if rng.random() < 0.25 else rng.randint(-1000, 1000)
        ids.append(i)
        times.append(t)
        prices.append(p)
    series = Series(list(zip(ids, times, prices, strict=True)))
    pos = 1
    while True:
        c = pos + rng.randint(1, 8)
        e = c + (rng.randint(1, 7) if rng.random() < 0.8 else 0)
        if e > n:
            break
        # El overshoot no empieza en el instante de la confirmación (contrato de L2).
        if e > c and series.time[c] == series.time[c - 1]:
            for k in range(c, n):
                series.time[k] += 1
        series.events.append((pos, c, e, rng.choice((1, -1))))
        pos = e
    return series


COSTS = [Decimal(k).scaleb(-8) for k in (1, 5, 20)]


@pytest.mark.parametrize("seed", range(1, 7))
@pytest.mark.parametrize("cost", COSTS, ids=str)
def test_random_series_agree_with_the_reference_and_do_not_depend_on_threads_or_order(
    seed, cost
):
    series = random_series(seed)
    assert len(series.events) > 20
    rng = random.Random(seed * 31)
    cuts = sorted(rng.sample(range(1, len(series)), 12))
    in_order = list(range(len(cuts) + 1))
    shuffled = rng.sample(in_order, len(in_order))
    rows = [7] * (len(series.events) // 7) + [len(series.events) % 7]
    rows = [r for r in rows if r]

    baseline, raw = run(series, cuts, in_order, 1, cost, rows)
    got = baseline.to_pylist()
    assert len(got) == len(series.events)
    reached = 0
    for row, (r, c, e, direction) in zip(got, series.events, strict=True):
        wanted = beref.breakeven(
            series.candidates(c, e),
            Decimal(series.price[c - 1]).scaleb(-8),
            direction,
            cost,
        )
        where = (seed, cost, row["confirm_agg_trade_id"])
        assert row["confirm_agg_trade_id"] == series.ids[c - 1]
        assert crossing(row) == wanted, where
        # Invariante 1: llegó exactamente cuando el extremo cumple el nivel.
        level = Decimal(series.price[c - 1]) * (1 + direction * cost)
        overshoot = series.price[c:e]
        extreme = (max if direction == 1 else min)(overshoot, default=None)
        meets = extreme is not None and (
            extreme >= level if direction == 1 else extreme <= level
        )
        assert row["be_reached"] == meets, where
        if wanted is not None:
            reached += 1
            price, time, id_ = wanted
            # El precio del cruce no pasa del extremo.
            assert (
                (scaled(price) <= extreme)
                if direction == 1
                else (scaled(price) >= extreme)
            ), where
            # Invariante 2: dentro del overshoot y sin pasar del extremo.
            assert series.ids[c - 1] < id_ <= series.ids[e - 1], where
            assert series.time[c - 1] < time <= series.time[e - 1], where
            assert (
                (price * SCALE >= level) if direction == 1 else (price * SCALE <= level)
            ), where
    assert 0 < reached < len(got)  # la prueba ejercita las dos ramas

    for threads, order in ((4, in_order), (4, shuffled), (2, shuffled)):
        again, again_raw = run(series, cuts, order, threads, cost, rows)
        assert again_raw == raw, (threads, order)
        assert again.equals(baseline)
    other_cuts = sorted(rng.sample(range(1, len(series)), 120))
    order = list(reversed(range(len(other_cuts) + 1)))
    again, again_raw = run(series, other_cuts, order, 3, cost, rows)
    assert again_raw == raw
    assert again.equals(baseline)


def test_be_reached_is_a_real_boolean_and_the_nulls_follow_it():
    series = hand_series(beref.CASES[0])
    # Un segundo evento sin overshoot (confirma en el tick 15): no llega.
    for tick in ((14, 5000, 10_000_000_000), (15, 6000, 10_000_000_000)):
        series.ids.append(tick[0])
        series.time.append(tick[1])
        series.price.append(tick[2])
    series.events.append((5, 7, 7, 1))
    table, _ = run(series, [], [0], 2, beref.COST, [2])
    assert table.schema == BREAKEVEN_SCHEMA
    assert table.schema.field("be_reached").type == pa.bool_()
    reached = table.column("be_reached").to_pylist()
    assert reached[0] is True and reached[1] is False
    for name in ("be_price", "be_time", "be_agg_trade_id"):
        assert table.column(name).is_null().to_pylist() == [not r for r in reached]
    assert table.column("be_reached").null_count == 0


def test_the_engine_rejects_a_cost_out_of_range():
    for bad in (0, -1, COST_SCALE, 10 * COST_SCALE):
        with pytest.raises(dc_pyo3.DescriptorError) as error:
            native.new_engine([THETA], [[1]], 1, BREAKEVEN_FAMILY, cost=bad)
        assert error.value.kind == "input"


@pytest.mark.parametrize(
    "bad", ["0", "1", "-0.1", "1.5", "0.123456789", "0,002", "abc", "", "snan"]
)
def test_cost_scaled_rejects_what_the_engine_would(bad):
    with pytest.raises(ValueError):
        cost_scaled(bad)


def test_cost_scaled_names_the_text_the_operator_wrote():
    with pytest.raises(ValueError, match="0,002"):
        cost_scaled("0,002")


def test_cost_goes_to_the_footer_as_text_of_eight_decimals():
    assert cost_scaled("0.002") == 200_000
    assert cost_text("0.002") == "0.00200000"
    assert cost_text(Decimal("0.00000001")) == "0.00000001"
    assert cost_text("0.99999999") == "0.99999999"
    assert BREAKEVEN_STATE_VERSION == "1.0.0"


def test_the_schema_is_the_contract_of_the_card():
    assert [(f.name, str(f.type), f.nullable) for f in BREAKEVEN_SCHEMA] == [
        ("theta", "decimal128(9, 8)", False),
        ("confirm_agg_trade_id", "int64", False),
        ("be_reached", "bool", False),
        ("be_price", "decimal128(18, 8)", True),
        ("be_time", "int64", True),
        ("be_agg_trade_id", "int64", True),
    ]
    assert native.BREAKEVEN_ENGINE_SCHEMA == (
        ("confirm_agg_trade_id", 8, False),
        ("be_reached", 8, False),
        ("be_price", 16, True),
        ("be_time", 8, True),
        ("be_agg_trade_id", 8, True),
    )
