"""Esquema de `summaries.parquet` (TRD-L3 §7.2), de `path.parquet` (TRD-L3 §7.2.1), de
`fit.parquet` (TRD-L3 §7.2.2), de `spectrum.parquet` (TRD-L3 §7.2.3) y de `breakeven.parquet`
(TRD-L3 §7.2.4), y su codificación en Arrow.

Las filas se arman en un buffer de NumPy por columna, con los decimales en su escala
(10⁻⁸): el valor de 64 bits es la palabra baja del decimal de 128 bits. Al llenar un row
group, Arrow envuelve esos buffers sin copiarlos y sin objetos de Python por valor.
"""

from decimal import Decimal
from types import MappingProxyType

import numpy as np
import pyarrow as pa

STATE_VERSION = "1.0.0"
FAMILY = "summaries"
# La familia T (trayectoria): su archivo, su versión de estado y el umbral de silencio (µs) que
# fija T-09 y T-10; va en los metadatos del archivo junto a `state_version`.
PATH_FAMILY = "path"
PATH_STATE_VERSION = "1.0.0"
SILENCE_US = 10_000_000
# La familia A (forma): su archivo y su versión de estado. No tiene parámetros: el pie de
# Parquet lleva solo `state_version`.
FIT_FAMILY = "fit"
FIT_STATE_VERSION = "1.0.0"
# La familia F (frecuencia): su archivo, su versión de estado y los parámetros que van en los
# metadatos del archivo junto a `state_version` (ADR-L3-19): los retornos mínimos de una fase, las
# bandas de período, la ventana y el presupuesto de ticks por evento.
SPECTRUM_FAMILY = "spectrum"
SPECTRUM_STATE_VERSION = "1.2.0"
SPECTRUM_N_MIN = 16
SPECTRUM_BANDS = 7
SPECTRUM_WINDOW = "hann"
SPECTRUM_BUDGET_TICKS = 130_000_000
# La familia L2e (punto de equilibrio, ITSC-440): su archivo, su versión de estado y `cost`, el único
# parámetro de la corrida, que va en los metadatos del archivo como texto de 8 decimales
# (`"0.00200000"`). El motor recibe `cost` como entero en escala 10⁸ y rechaza lo que no cumpla
# `0 < cost < 1`.
BREAKEVEN_FAMILY = "breakeven"
BREAKEVEN_STATE_VERSION = "1.0.0"
COST_SCALE = 10**8

DECIMAL = pa.decimal128(18, 8)
THETA = pa.decimal128(9, 8)
SCALE = 8
LIMIT = 10**18  # los valores de DECIMAL(18,8) son menores que 10^18 sin escalar

# (nombre, tipo, nulable) de las 18 columnas que van en el buffer de cada columna, tras `theta`.
_COLUMNS = (
    ("confirm_agg_trade_id", pa.int64(), False),
    ("c_ticks", pa.int64(), False),
    ("c_quantity_buy", DECIMAL, False),
    ("c_quantity_sell", DECIMAL, False),
    ("c_price_max", DECIMAL, False),
    ("c_price_min", DECIMAL, False),
    ("c_duration", pa.int64(), False),
    ("c_vwap", DECIMAL, False),
    ("os_ticks", pa.int64(), False),
    ("os_quantity_buy", DECIMAL, False),
    ("os_quantity_sell", DECIMAL, False),
    ("os_price_max", DECIMAL, True),
    ("os_price_min", DECIMAL, True),
    ("os_duration", pa.int64(), True),
    ("os_vwap", DECIMAL, True),
    ("confirm_instant_ticks", pa.int64(), False),
    ("confirm_instant_price_best", DECIMAL, False),
    ("confirm_instant_price_worst", DECIMAL, False),
)
SUMMARIES_SCHEMA = pa.schema(
    [
        pa.field("theta", THETA, nullable=False),
        *(pa.field(name, kind, nullable=null) for name, kind, null in _COLUMNS),
    ]
)
# Las 13 columnas de `path.parquet` tras las claves, con `(nombre, tipo, nulable)`: los DOUBLE
# viajan como los 64 bits del `f64` y los INT64 de huecos son µs.
_PATH_COLUMNS = (
    ("c_realized_var", pa.float64(), False),
    ("os_realized_var", pa.float64(), True),
    ("c_tortuosity", pa.float64(), False),
    ("os_tortuosity", pa.float64(), True),
    ("c_sign_autocorr", pa.float64(), True),
    ("os_sign_autocorr", pa.float64(), True),
    ("c_max_gap", pa.int64(), False),
    ("os_max_gap", pa.int64(), True),
    ("c_idle_fraction", pa.float64(), True),
    ("os_idle_fraction", pa.float64(), True),
    ("c_t25", pa.float64(), True),
    ("c_t50", pa.float64(), True),
    ("c_t75", pa.float64(), True),
)
PATH_SCHEMA = pa.schema(
    [
        pa.field("theta", THETA, nullable=False),
        pa.field("confirm_agg_trade_id", pa.int64(), nullable=False),
        *(pa.field(name, kind, nullable=null) for name, kind, null in _PATH_COLUMNS),
    ]
)
# Los 9 registros de `fit.parquet` tras las claves, todos DOUBLE nulables: los `*_slope` y
# `*_accel` de una fase con menos de dos ticks o con todos en el mismo `t`, y los `os_*` de un
# overshoot vacío, son nulos (TRD-L3 §7.2.2).
_FIT_COLUMNS = (
    ("c_slope", pa.float64(), True),
    ("os_slope", pa.float64(), True),
    ("ev_slope", pa.float64(), True),
    ("c_accel", pa.float64(), True),
    ("os_accel", pa.float64(), True),
    ("ev_accel", pa.float64(), True),
    ("c_jump_share", pa.float64(), True),
    ("os_jump_share", pa.float64(), True),
    ("ev_jump_share", pa.float64(), True),
)
FIT_SCHEMA = pa.schema(
    [
        pa.field("theta", THETA, nullable=False),
        pa.field("confirm_agg_trade_id", pa.int64(), nullable=False),
        *(pa.field(name, kind, nullable=null) for name, kind, null in _FIT_COLUMNS),
    ]
)
# Las 30 columnas de `spectrum.parquet` tras las claves, todas DOUBLE nulables: 28 por banda
# (F-01 y F-02, Fourier) o por nivel (F-03 y F-04, Haar) y por fase, en el orden del Inventario,
# y al final `c_energy_loc` y `os_energy_loc`, la ubicación en el tiempo de la energía total de
# cada fase. Una fase con menos de `SPECTRUM_N_MIN` retornos, un overshoot vacío, una banda sin
# bins o una serie sin energía dejan sus columnas nulas; la ubicación solo es nula si todos los
# retornos son cero (TRD-L3 §7.2.3).
_SPECTRUM_COLUMNS = (
    *(
        (f"{phase}_{register}_{unit}_{band}", pa.float64(), True)
        for register, unit in (("fourier", "band"), ("haar", "level"))
        for phase in ("c", "os")
        for band in range(1, SPECTRUM_BANDS + 1)
    ),
    ("c_energy_loc", pa.float64(), True),
    ("os_energy_loc", pa.float64(), True),
)
SPECTRUM_SCHEMA = pa.schema(
    [
        pa.field("theta", THETA, nullable=False),
        pa.field("confirm_agg_trade_id", pa.int64(), nullable=False),
        *(
            pa.field(name, kind, nullable=null)
            for name, kind, null in _SPECTRUM_COLUMNS
        ),
    ]
)
# Las 4 columnas de `breakeven.parquet` tras las claves (TRD-L3 §7.2.4). `be_reached` es booleano de
# Arrow; el motor lo entrega como `int64` de 0 o 1 y `native.to_batch` lo empaqueta. Las tres `be_*`
# nulables son nulas si y solo si `be_reached` es falso.
_BREAKEVEN_COLUMNS = (
    ("be_reached", pa.bool_(), False),
    ("be_price", DECIMAL, True),
    ("be_time", pa.int64(), True),
    ("be_agg_trade_id", pa.int64(), True),
)
BREAKEVEN_SCHEMA = pa.schema(
    [
        pa.field("theta", THETA, nullable=False),
        pa.field("confirm_agg_trade_id", pa.int64(), nullable=False),
        *(
            pa.field(name, kind, nullable=null)
            for name, kind, null in _BREAKEVEN_COLUMNS
        ),
    ]
)


def cost_scaled(cost: Decimal | str) -> int:
    """`cost` (fracción del precio de confirmación) como entero en escala 10⁸ para el motor.

    Falla con `ValueError` si no es un decimal ("0,002", "abc"), no es exacto a 8 decimales o no
    cumple `0 < cost < 1`: el motor rechaza lo mismo, pero aquí el error nombra el valor que
    escribió el operador.
    """
    try:
        value = Decimal(cost)
        scaled = value.scaleb(8)
        exact = scaled == scaled.to_integral_value()
    except (
        ArithmeticError
    ) as error:  # `decimal.InvalidOperation`: "0,002", "abc", "snan"
        raise ValueError(f"cost {cost!r} no es un número decimal") from error
    if not exact:
        raise ValueError(f"cost {cost} no es exacto a 8 decimales")
    if not 0 < value < 1:
        raise ValueError(f"cost {cost} debe cumplir 0 < cost < 1")
    return int(scaled)


def cost_text(cost: Decimal | str) -> str:
    """`cost` como texto de 8 decimales, el de los metadatos del archivo (`"0.00200000"`)."""
    whole, fraction = divmod(cost_scaled(cost), COST_SCALE)
    return f"{whole}.{fraction:08d}"


WIDTH = len(_COLUMNS)
COLUMN = MappingProxyType({name: i for i, (name, _, _) in enumerate(_COLUMNS)})
# Los `os_*` nulables son nulos juntos: cuando el overshoot es vacío (`os_ticks` = 0).
OVERSHOOT_TICKS = COLUMN["os_ticks"]
_WIDE = tuple(pa.types.is_decimal(kind) for _, kind, _ in _COLUMNS)


class RowGroupBuffer:
    """El row group de salida de un θ, en un buffer de NumPy por columna.

    Cada evento llena su fila directamente en el buffer de cada columna; los decimales
    ocupan 16 bytes (palabra baja y extensión de signo). `to_batch` envuelve esos
    buffers en Arrow sin copiarlos: no hay otra representación del mismo dato.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self.fill = 0
        self._data = [np.empty((size, 2) if wide else size, "<i8") for wide in _WIDE]

    def append(self, values: list[int]) -> None:
        """La fila del siguiente evento: `WIDTH` enteros, los decimales sin escalar."""
        i = self.fill
        for column, wide, value in zip(self._data, _WIDE, values, strict=True):
            if wide:
                column[i, 0] = value
                column[i, 1] = value >> 63
            else:
                column[i] = value
        self.fill += 1

    def extend(self, block: np.ndarray) -> None:
        """Las filas de varios eventos: `block` es `(k, WIDTH)` de `int64`, con los
        decimales sin escalar. Es `append` por columna, sin bucle por evento.
        """
        i, k = self.fill, len(block)
        for j, (column, wide) in enumerate(zip(self._data, _WIDE, strict=True)):
            if wide:
                column[i : i + k, 0] = block[:, j]
                column[i : i + k, 1] = block[:, j] >> 63
            else:
                column[i : i + k] = block[:, j]
        self.fill += k

    def to_batch(self, theta: int) -> pa.RecordBatch:
        """El row group lleno. `theta` es el θ sin escalar (× 10⁸).

        Los valores de las columnas nulables se ignoran donde `os_ticks` es 0.
        """
        valid = self._data[OVERSHOOT_TICKS] > 0
        validity, nulls = None, 0
        if not valid.all():
            validity = pa.py_buffer(np.packbits(valid, bitorder="little"))
            nulls = self.size - int(valid.sum())
        constant = np.zeros((self.size, 2), "<i8")
        constant[:, 0] = theta
        arrays = [
            pa.Array.from_buffers(THETA, self.size, [None, pa.py_buffer(constant)])
        ]
        for column, (_, kind, nullable) in zip(self._data, _COLUMNS, strict=True):
            buffers = [validity if nullable else None, pa.py_buffer(column)]
            arrays.append(
                pa.Array.from_buffers(
                    kind, self.size, buffers, nulls if nullable else 0
                )
            )
        return pa.RecordBatch.from_arrays(arrays, schema=SUMMARIES_SCHEMA)
