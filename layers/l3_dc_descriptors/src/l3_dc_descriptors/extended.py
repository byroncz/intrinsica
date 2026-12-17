"""La raíz propia de la familia L2e (`breakeven`): su ruta y la verificación de cada row group.

`breakeven.parquet` no vive en el lago de L3: depende de un parámetro externo, `cost`, así que
cuelga de su propia raíz (`--extended-root` o `L2E_ROOT`) con un directorio `cost=<c>` entre el
activo y el θ. Dos comisiones conviven y ninguna pisa a la otra. La ruta repite el resto de la
partición de L2 y de L3 (`theta=<t>/year=YYYY/month=MM/`); lo que cambia es el directorio extra.

`BreakevenEvents` es el esqueleto de la familia (el de `summaries.parquet`, que repite el de
`events.parquet`) y, además, **la verificación al escribir**: mientras lee `events.parquet` anota,
por row group, las columnas de L2 que las invariantes necesitan (`BREAKEVEN_VERIFY_BYTES`, 49 B por
evento, solo hasta que el row group sellado se escribe; `summarize._unclosed` los cobra) y `verify` comprueba contra ellas lo que el motor selló. La
aritmética de la regla del cruce no se repite aquí: se comprueba que el resultado cumple las
invariantes del contrato (TRD-L3 §7.2.4), que es lo que una pasada independiente puede afirmar
sin recorrer los ticks.
"""

import threading
from pathlib import Path

import numpy as np
import pyarrow as pa
from dc_frames.lake import Month

from l3_dc_descriptors.boundaries import L2Events
from l3_dc_descriptors.schema import COST_SCALE

BREAKEVEN_FILE = "breakeven.parquet"
# Lo que `BreakevenEvents.tap` guarda por evento: cuatro `int64` (ids y tiempos), un `int8` (la
# dirección) y dos `int64` (las palabras bajas de los dos precios): 4·8 + 1 + 2·8 = 49 B.
BREAKEVEN_VERIFY_BYTES = 49
# La parte del nivel que no cabe en `float64` sin perder bits: dentro de esta distancia relativa el
# nivel se decide en enteros exactos. Los precios son enteros de escala 10⁸ menores que 10¹⁸ y el
# producto llega a 2·10²⁶, que ni `int64` ni `float64` guardan sin redondeo.
_FLOAT_MARGIN = 1e-9


def cost_dir(cost: str) -> str:
    """El directorio `cost=<c>` de la ruta, con `cost` ya como texto de 8 decimales."""
    return f"cost={cost}"


def breakeven_prefix(root: str | Path, key: tuple[str, str, str], cost: str) -> str:
    """`<raíz>/provider=<p>/market=<m>/asset=<a>/cost=<c>`: lo que cuelga de un costo."""
    provider, market, asset = key
    return (
        f"{str(root).rstrip('/')}/provider={provider}/market={market}/asset={asset}"
        f"/{cost_dir(cost)}"
    )


def breakeven_path(
    root: str | Path,
    key: tuple[str, str, str],
    cost: str,
    theta: str,
    month: Month,
) -> str:
    """`<raíz>/provider=<p>/market=<m>/asset=<a>/cost=<c>/theta=<t>/year=YYYY/month=MM/breakeven.parquet`.

    `cost` y `theta` son los textos de la partición (`0.00200000`, `0.00010000`).
    """
    year, number = month
    return (
        f"{breakeven_prefix(root, key, cost)}/theta={theta}"
        f"/year={year:04d}/month={number:02d}/{BREAKEVEN_FILE}"
    )


def _low_words(column: pa.Array) -> np.ndarray:
    """El valor de un `decimal128(18, 8)` como `int64` (cabe: es menor que 10¹⁸), una copia."""
    words = np.frombuffer(
        column.buffers()[1],
        dtype="<i8",
        count=2 * len(column),
        offset=16 * column.offset,
    ).reshape(-1, 2)
    return words[:, 0].copy()


def _int64(column: pa.Array) -> np.ndarray:
    return np.ascontiguousarray(column.to_numpy(zero_copy_only=False)).astype("<i8")


class BreakevenEvents(L2Events):
    """`L2Events` que además guarda lo que `verify` necesita de cada row group.

    Por evento: los ids y los tiempos de confirmación y extremo, la dirección y los dos precios
    (`BREAKEVEN_VERIFY_BYTES`, 49 B). Se guarda al completarse el row group de L2 y se suelta en
    `verify`, que el escritor llama con el row group sellado: lo retenido son los row groups leídos
    y aún sin escribir, y `summarize._unclosed` lo suma a la cuenta de `inflight_bytes`. No es el
    tope del esqueleto: `L2Events._done` guarda un digest de 32 B por row group, no por evento.
    """

    def __init__(self, file, theta, cost: int) -> None:
        super().__init__(file, theta)
        self._cost = cost
        self._pieces: list[tuple[np.ndarray, ...]] = []
        self._kept: dict[int, tuple[np.ndarray, ...]] = {}
        self._group_rows = list(self.row_groups)
        self._seen = 0
        self._index = 0
        self._keep_lock = threading.Lock()

    def tap(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        start = 0
        while start < batch.num_rows and self._index < len(self._group_rows):
            take = min(
                batch.num_rows - start, self._group_rows[self._index] - self._seen
            )
            part = batch.slice(start, take)
            self._pieces.append(
                (
                    _int64(part.column("confirm_agg_trade_id")),
                    _int64(part.column("extreme_agg_trade_id")),
                    _int64(part.column("confirm_time")),
                    _int64(part.column("extreme_time")),
                    part.column("direction")
                    .to_numpy(zero_copy_only=False)
                    .astype("i1"),
                    _low_words(part.column("confirm_price")),
                    _low_words(part.column("extreme_price")),
                )
            )
            self._seen += take
            start += take
            if self._seen == self._group_rows[self._index]:
                joined = tuple(np.concatenate(column) for column in zip(*self._pieces))
                with self._keep_lock:
                    self._kept[self._index] = joined
                self._pieces = []
                self._index += 1
                self._seen = 0
        return super().tap(batch)

    def verify(self, n: int, batch: pa.RecordBatch) -> str | None:
        """Por qué el row group sellado `n` no cumple el contrato contra L2, o `None`.

        Comprueba, con las columnas de L2 del mismo row group: `be_reached` es verdadero
        exactamente cuando `extreme_price` cumple el nivel; si llegó, `confirm_agg_trade_id <
        be_agg_trade_id ≤ extreme_agg_trade_id`, `confirm_time < be_time ≤ extreme_time` y
        `be_price` cumple el nivel sin pasar de `extreme_price`; y las tres columnas nulables son
        nulas si y solo si `be_reached` es falso.
        """
        with self._keep_lock:
            kept = self._kept.pop(n, None)
        if kept is None:
            return f"row group {n}: L3 aún no leyó ese row group de L2"
        (
            confirm_id,
            extreme_id,
            confirm_time,
            extreme_time,
            direction,
            confirm_price,
            extreme_price,
        ) = kept
        if batch.num_rows != len(confirm_id):
            return f"row group {n}: tiene {batch.num_rows} filas y L2 {len(confirm_id)}"
        reached = batch.column("be_reached").to_numpy(zero_copy_only=False).astype(bool)
        price_null = batch.column("be_price").is_null().to_numpy(zero_copy_only=False)
        time_null = batch.column("be_time").is_null().to_numpy(zero_copy_only=False)
        id_null = (
            batch.column("be_agg_trade_id").is_null().to_numpy(zero_copy_only=False)
        )
        for name, null in (
            ("be_price", price_null),
            ("be_time", time_null),
            ("be_agg_trade_id", id_null),
        ):
            wrong = null == reached  # nulo con be_reached verdadero, o valor con falso
            if wrong.any():
                row = int(np.argmax(wrong))
                return (
                    f"row group {n}, evento {int(confirm_id[row])}: {name} "
                    f"{'es nulo' if null[row] else 'no es nulo'} y be_reached es "
                    f"{'verdadero' if reached[row] else 'falso'}"
                )
        expected = self._meets(direction, confirm_price, extreme_price)
        wrong = expected != reached
        if wrong.any():
            row = int(np.argmax(wrong))
            return (
                f"row group {n}, evento {int(confirm_id[row])}: be_reached es "
                f"{bool(reached[row])} y extreme_price {'cumple' if expected[row] else 'no cumple'} "
                "el nivel"
            )
        got = np.flatnonzero(reached)
        if not got.size:
            return None
        be_id = (
            batch.column("be_agg_trade_id")
            .fill_null(0)
            .to_numpy(zero_copy_only=False)[got]
        )
        be_time = (
            batch.column("be_time").fill_null(0).to_numpy(zero_copy_only=False)[got]
        )
        be_price = _low_words(batch.column("be_price"))[got]
        checks = (
            (
                "be_agg_trade_id fuera de (confirm_agg_trade_id, extreme_agg_trade_id]",
                (be_id > confirm_id[got]) & (be_id <= extreme_id[got]),
            ),
            (
                "be_time fuera de (confirm_time, extreme_time]",
                (be_time > confirm_time[got]) & (be_time <= extreme_time[got]),
            ),
            (
                "be_price pasa de extreme_price",
                np.where(
                    direction[got] == 1,
                    be_price <= extreme_price[got],
                    be_price >= extreme_price[got],
                ),
            ),
            (
                "be_price no cumple el nivel",
                self._meets(direction[got], confirm_price[got], be_price),
            ),
        )
        for message, ok in checks:
            if not ok.all():
                row = int(got[int(np.argmin(ok))])
                return f"row group {n}, evento {int(confirm_id[row])}: {message}"
        return None

    def _meets(
        self, direction: np.ndarray, confirm_price: np.ndarray, price: np.ndarray
    ) -> np.ndarray:
        """¿`price` cumple el nivel `confirm_price × (1 ± cost)` de cada evento?

        Más o igual en un upturn (`direction` 1), menos o igual en un downturn, en enteros de
        escala 10⁸ sin redondear. Lo claro se decide en `float64` y lo que cae a menos de
        `_FLOAT_MARGIN` del nivel, en enteros de Python.
        """
        sign = np.where(direction == 1, 1, -1)
        level = confirm_price.astype(np.float64) * (
            COST_SCALE + sign * float(self._cost)
        )
        value = price.astype(np.float64) * COST_SCALE
        gap = (value - level) * sign  # ≥ 0 cumple
        result = gap >= 0
        close = np.flatnonzero(np.abs(gap) <= _FLOAT_MARGIN * np.maximum(level, 1.0))
        for i in close:
            exact = int(price[i]) * COST_SCALE - int(confirm_price[i]) * (
                COST_SCALE + int(sign[i]) * self._cost
            )
            result[i] = exact * int(sign[i]) >= 0
        return result
