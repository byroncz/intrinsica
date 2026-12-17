"""La familia L2e de las pruebas: Python puro, sin el motor (TRD-L3 §7.2.4, ADR-L3-20).

Recorre los candidatos tick a tick con `Decimal` exacto. No importa nada de `l3_dc_descriptors`
ni de `dc_pyo3` y no comparte código con el motor (que compara enteros de 128 bits y fusiona
tramos con un estado O(1)): es lo que el motor debe reproducir.

Un tick es `(agg_trade_id, transact_time, precio)`. Los candidatos de un evento son los ticks del
overshoot, `confirm_agg_trade_id < id ≤ extreme_agg_trade_id`; el nivel es `confirm_price ×
(1 + cost)` en un upturn y `confirm_price × (1 − cost)` en un downturn. Regla del cruce (la de la
confirmación, ADR-L2-03):

  1. `be_time` es el `transact_time` del primer candidato que cumple el nivel.
  2. El grupo son los candidatos con ese mismo `transact_time` (cumplan o no); nunca pasa del
     extremo.
  3. `be_price` es, entre los del grupo que cumplen, el menor precio (upturn) o el mayor (downturn).
  4. `be_agg_trade_id` es el id más alto del grupo.

Si ningún candidato cumple, no llegó y las otras tres columnas son nulas (también con overshoot
vacío).
"""

from decimal import Decimal, localcontext

type Tick = tuple[int, int, Decimal]
type Crossing = tuple[Decimal, int, int]


def breakeven(
    candidates: list[Tick], confirm_price: Decimal, direction: int, cost: Decimal
) -> Crossing | None:
    """`(be_price, be_time, be_agg_trade_id)` o `None` si el overshoot no llegó al nivel.

    `candidates` son los ticks del overshoot en orden de id.
    """
    if direction not in (1, -1):
        raise ValueError(f"direction {direction} no es 1 ni -1")
    with localcontext() as context:
        context.prec = (
            60  # los precios y el costo caben en 26 dígitos: el producto es exacto
        )
        level = confirm_price * (1 + direction * cost)

        def meets(price: Decimal) -> bool:
            return price >= level if direction == 1 else price <= level

        first = next((t for t in candidates if meets(t[2])), None)
        if first is None:
            return None
        group = [t for t in candidates if t[1] == first[1]]
        prices = [price for _, _, price in group if meets(price)]
        best = min(prices) if direction == 1 else max(prices)
        return best, first[1], max(i for i, _, _ in group)


def dec(text: str) -> Decimal:
    return Decimal(text)


COST = Decimal("0.002")
CONFIRM_ID = 10
CONFIRM_PRICE = Decimal(100)

# Los ocho casos del criterio 7 de ITSC-440, calculados a mano (confirmación en 100 con id 10;
# nivel 100,2 en un upturn y 99,8 en un downturn). `overshoot` son los candidatos; `after` son
# ticks que siguen al extremo y son del evento siguiente.
CASES: tuple[dict, ...] = (
    {
        "name": "cruce simple",
        "direction": 1,
        "overshoot": [(11, 2000, "100.1"), (12, 3000, "100.25"), (13, 4000, "100.6")],
        "after": [],
        "wanted": ("100.25", 3000, 12),
    },
    {
        "name": "no llega",
        "direction": 1,
        "overshoot": [(11, 2000, "100.1"), (12, 3000, "100.19")],
        "after": [],
        "wanted": None,
    },
    {
        "name": "overshoot vacío",
        "direction": 1,
        "overshoot": [],
        "after": [],
        "wanted": None,
    },
    {
        "name": "exacto en el nivel",
        "direction": 1,
        "overshoot": [(11, 2000, "100.2"), (12, 3000, "100.3")],
        "after": [],
        "wanted": ("100.2", 2000, 11),
    },
    {
        "name": "empate",
        "direction": 1,
        "overshoot": [
            (11, 2000, "100.5"),
            (12, 2000, "100.21"),
            (13, 2000, "100.1"),
            (14, 3000, "100.9"),
        ],
        "after": [],
        "wanted": ("100.21", 2000, 13),
    },
    {
        "name": "extremo dentro del instante",
        "direction": 1,
        "overshoot": [(11, 2000, "100.3"), (12, 2000, "100.8")],
        "after": [(13, 2000, "100.9")],
        "wanted": ("100.3", 2000, 12),
    },
    {
        "name": "downturn con empate",
        "direction": -1,
        "overshoot": [
            (11, 2000, "99.9"),
            (12, 3000, "99.8"),
            (13, 3000, "99.5"),
            (14, 4000, "99.0"),
        ],
        "after": [],
        "wanted": ("99.8", 3000, 13),
    },
    {
        "name": "a 1e-8 del nivel",
        "direction": 1,
        "overshoot": [(11, 2000, "100.19999999")],
        "after": [],
        "wanted": None,
    },
)


def ticks(rows: list[tuple[int, int, str]]) -> list[Tick]:
    return [(i, t, dec(p)) for i, t, p in rows]


def wanted(case: dict) -> Crossing | None:
    if case["wanted"] is None:
        return None
    price, time, id_ = case["wanted"]
    return dec(price), time, id_
