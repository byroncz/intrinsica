"""Censo del recorrido del overshoot en veces umbral (osv) por θ, semana, mes y dirección (ITSC-443).

Para cada θ del catálogo y cada mes con `events.parquet` en L2, lee un row group a la vez
`reference_price`, `confirm_price`, `extreme_price`, `confirm_time`, `confirm_agg_trade_id`,
`extreme_agg_trade_id` y `direction`. No lee L3 ni ticks. Solo cuenta y guarda: no dibuja ni analiza.
De las tablas salen los mapas umbral × mes de existencia y calidad del overshoot.

Por evento (`osv` es el de la vista `derived`; ningún indicador nuevo):
  - `osv` = `abs(extreme_price − confirm_price) / (reference_price × theta)`, en `float64`, igual
    que `derived.sql`;
  - sin overshoot (`no_os`): `extreme_agg_trade_id` = `confirm_agg_trade_id`;
  - tramo de `osv`, solo con overshoot: el número de bordes menores o iguales que `osv`, de 0 a 24,
    con el borde inferior incluido. Se asigna en decimal exacto, nunca en `float`:
    `abs(extreme_price − confirm_price) ≥ borde × reference_price × theta`;
  - `ge_cost` (la regla de L2e): en una subida, `extreme_price ≥ confirm_price × (1 + cost)`; en
    una bajada, `extreme_price ≤ confirm_price × (1 − cost)`. Exacto en decimal;
  - neto tras el costo (`net`, ITSC-446), solo en los eventos con `ge_cost`, exacto en decimal: en
    una subida `extreme_price − confirm_price × (1 + cost)`; en una bajada `confirm_price × (1 −
    cost) − extreme_price`. `net ≥ 0` es `ge_cost`. Dos tramos, con el borde inferior incluido:
    en veces umbral, el número de bordes `e` de `osv` con `net ≥ e × reference_price × theta`
    (`n00` a `n24`); en fracción del precio, el número de bordes `q` con `net ≥ q × confirm_price`
    (`p00` a `p07`), con `q` en 0,0005; 0,001; 0,002; 0,003; 0,005; 0,01; 0,02;
  - `ge_fee` (la comisión por lado): en una subida, `extreme_price × (1 − fee) ≥ confirm_price ×
    (1 + fee)`; en una bajada, `extreme_price × (1 + fee) ≤ confirm_price × (1 − fee)`. Exacto;
  - `net_osv` = `osv − cost × confirm_price / (reference_price × theta)`;
  - la semana y el mes salen de `confirm_time` en UTC (la semana empieza el lunes a las 00:00,
    igual que en `l2_event_census.py`). El mes es el de `confirm_time`, **no el del archivo**: en L2
    un evento se guarda en el mes en que confirma el evento siguiente (ADR-L2-06).
`ge_cost` y `ge_fee` son techos: suponen entrar en la confirmación y salir en el extremo exacto. No
son una ventaja operable.

Tres tablas Parquet y una ficha, en `<analysis-root>/l3/provider=<p>/market=<m>/asset=<a>/
overshoot-census/<sample>/`:
  - `weekly.parquet`: una fila por (`theta`, `week`, `direction`) con `events` mayor que cero.
    `week` es la fecha del lunes; `direction` es 1 (subida) o −1 (bajada). Columnas: `events`,
    `no_os`, `ge_cost`, `ge_fee`, `osv_sum`, `osv_sq_sum`, `net_osv_sum`, `b00` a `b24` (eventos
    por tramo de `osv`), `n00` a `n24` y `p00` a `p07` (eventos con `ge_cost` por tramo del neto).
    Las sumas incluyen todos los eventos: uno sin overshoot aporta 0 a `osv_sum` y a
    `osv_sq_sum`, y `cost × confirm_price / (reference_price × theta)` negativo a `net_osv_sum`;
  - `monthly.parquet`: lo mismo por (`theta`, `month`, `direction`), con `month` como fecha del
    día 1;
  - `files.parquet`: una fila por archivo de L2 leído, también con cero eventos: `theta`, `year`,
    `month` (los del archivo), `events`, `no_os`, `osv_mismatch` (eventos con overshoot y `osv` = 0,
    o sin overshoot y `osv` > 0), `chain_pairs` y `same_dir_pairs`. Un par son dos eventos seguidos
    del mismo θ, en orden de `confirm_agg_trade_id`; el último evento de un mes hace par con el
    primero del siguiente y el par se cuenta en el archivo del segundo. Si falta un mes entre los
    dos (sin archivo o ilegible), no hay par. `same_dir_pairs` cuenta los pares con la misma
    `direction`: debe ser 0 en todo el histórico, porque los eventos de un θ alternan;
  - `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ, bordes de los
    tramos, `cost`, `fee`, filas y totales de cada tabla y archivos faltantes con su motivo. Se
    escribe de última: su presencia dice que la salida está completa.
Las tres tablas deben sumar lo mismo por θ y los 25 tramos `b` de cada fila, `events − no_os`; los
tramos `n` y los `p` de cada fila, `ge_cost`; si no, el script no escribe la ficha y sale con 1.

Los 25 tramos de `osv`, con el borde inferior incluido: 0,01; 0,02; 0,03; 0,05; 0,075; 0,1; 0,15;
0,2; 0,25; 0,3; 0,4; 0,5; 0,6; 0,75; 1; 1,25; 1,5; 2; 2,5; 3; 4; 5; 7,5; 10 umbrales (el tramo 0 es
todo lo que queda por debajo de 0,01).

Args:
  --cost 0.00200200   (obligatorio: fracción del precio de confirmación; 0 < valor < 1, exacto a 8
                       decimales)
  --fee 0.00100000    (obligatorio: comisión por lado, misma validación)
  --catalog gs://<proyecto>-manifest/l2/thetas.yaml   (el catálogo único de θ; también local)
  --events-root gs://<proyecto>-dc-events/l2          (también una ruta local, disposición hive)
  --l3-root <ruta>    (se acepta por compatibilidad con l3_duration_census.py; no se lee L3)
  --analysis-root gs://<proyecto>-viz/analysis        (donde deja la salida; también local)
  --sample <nombre>   (subcarpeta de la salida; por defecto `<desde>_<hasta>`, los meses del rango)
  --provider binance --market spot --asset BTCUSDT
  --from YYYY-MM --to YYYY-MM   (meses, ambos incluidos; por defecto todo el histórico de L2)
  --readers 8      (θ-mes leídos a la vez, uno por lector)
  --min-theta <fracción>   (solo los θ del catálogo estrictamente mayores; 0 <= valor < 1; por
                       defecto todos)
  Sin los de ruta, con OPS_RESULTS_URI, deduce el proyecto y usa los de arriba.

Faltantes: un `(θ, mes)` del rango sin `events.parquet`, o cuyo archivo no se puede leer o no
cuadra (nulos, precios no positivos, dirección distinta de ±1, extremo antes de la confirmación,
claves que no crecen), es un faltante y no deja ninguna fila. Dos corridas por tramos de meses se
pueden sumar: las llaves (semana o mes, dirección) no dependen del archivo; los pares de frontera
entre dos tramos no se cuentan.

No pisa: si el destino ya tiene `meta.json`, sale con 2 antes de leer. Con `ops-script`, la cuenta
solo crea objetos bajo `analysis/` de viz: tampoco podría pisar.

No importa ninguna capa: una importación cambiaría `uv.lock`. Lee cada archivo por su ruta
completa (un listado de la raíz y una apertura por archivo), nunca un dataset sobre un prefijo, que
pide un objeto sin barra y la condición IAM por prefijo de `ops-script` lo niega con 403 (runbook de
operación de L3, «La trampa del 403 por prefijo»).

Memoria: un row group a la vez, con siete columnas. Un archivo deja solo sus conteos (unas cuantas
semanas, meses y tramos); el hilo principal los suma por θ y, al cerrarlo, los pasa a columnas
Arrow. Lo que sobrevive hasta escribir es la salida misma.

Salida: una línea por θ en cuanto lo cierra (el job vence a los 3.600 s: si no alcanza, se lanza
por tramos con `--from` y `--to` y queda lo impreso), las rutas escritas y, como última línea,
`overshoot census: thetas=… archivos=… faltantes=… eventos=… pared_s=…`. `thetas` son los θ con al
menos un archivo leído; `archivos`, los leídos; `faltantes`, los `(θ, mes)` sin `events.parquet` o
ilegibles. Si `same_dir_pairs` no es 0, antes de la última línea imprime `ALERTA same_dir_pairs=…`.

Códigos: 0 si leyó al menos un `(θ, mes)` completo; 1 si ninguno, si no se puede listar o leer el
catálogo, si no puede escribir o si los cruces internos no cuadran; 2 por uso (incluido un destino
que ya tiene `meta.json`).
"""

import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

KEY = "confirm_agg_trade_id"
EVENT_COLUMNS = (
    "reference_price",
    "confirm_price",
    "extreme_price",
    "confirm_time",
    KEY,
    "extreme_agg_trade_id",
    "direction",
)
PRICE_TYPE = pa.decimal128(18, 8)
DAY_US = 86_400_000_000
# El 1970-01-01 fue jueves: con `day` los días desde la época, `(day + 3) % 7` es 0 en lunes.
EPOCH_MONDAY_SHIFT = 3
# Los bordes inferiores de los tramos 1 a 24, en veces umbral; el tramo 0 es lo que queda por debajo.
EDGES = [
    "0.01",
    "0.02",
    "0.03",
    "0.05",
    "0.075",
    "0.1",
    "0.15",
    "0.2",
    "0.25",
    "0.3",
    "0.4",
    "0.5",
    "0.6",
    "0.75",
    "1",
    "1.25",
    "1.5",
    "2",
    "2.5",
    "3",
    "4",
    "5",
    "7.5",
    "10",
]
EDGE_SCALARS = [pa.scalar(Decimal(edge), pa.decimal128(5, 3)) for edge in EDGES]
BINS = len(EDGES) + 1
BIN_COLUMNS = [f"b{i:02d}" for i in range(BINS)]
# Los bordes del neto en veces umbral son los mismos 24 de `osv`: 25 tramos `n00` a `n24`.
NET_BIN_COLUMNS = [f"n{i:02d}" for i in range(BINS)]
# Los 7 bordes inferiores del neto en fracción del precio de confirmación: 8 tramos `p00` a `p07`.
PRICE_EDGES = ["0.0005", "0.001", "0.002", "0.003", "0.005", "0.01", "0.02"]
PRICE_EDGE_SCALARS = [
    pa.scalar(Decimal(edge), pa.decimal128(5, 4)) for edge in PRICE_EDGES
]
PRICE_BINS = len(PRICE_EDGES) + 1
PRICE_BIN_COLUMNS = [f"p{i:02d}" for i in range(PRICE_BINS)]
# Posición de cada total en la celda de una (semana o mes, dirección): contadores y luego tramos
# (`b`, `n` y `p`, en ese orden).
EVENTS, NO_OS, GE_COST, GE_FEE, OSV_SUM, OSV_SQ_SUM, NET_OSV_SUM = range(7)
FLOAT_CELLS = (OSV_SUM, OSV_SQ_SUM, NET_OSV_SUM)
B_START = 7
N_START = B_START + BINS
P_START = N_START + BINS
CELL = P_START + PRICE_BINS
FILE = re.compile(r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/events\.parquet$")
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")
SAMPLE = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+$")
PARAM = re.compile(r"\d+(?:\.\d+)?$")
GRID = Decimal("1e-8")


def _table_schema(period: str) -> pa.Schema:
    return pa.schema(
        [
            ("theta", pa.string()),
            (period, pa.date32()),
            ("direction", pa.int8()),
            ("events", pa.int64()),
            ("no_os", pa.int64()),
            ("ge_cost", pa.int64()),
            ("ge_fee", pa.int64()),
            ("osv_sum", pa.float64()),
            ("osv_sq_sum", pa.float64()),
            ("net_osv_sum", pa.float64()),
            *[
                (name, pa.int64())
                for name in BIN_COLUMNS + NET_BIN_COLUMNS + PRICE_BIN_COLUMNS
            ],
        ]
    )


SCHEMAS = {
    "weekly": _table_schema("week"),
    "monthly": _table_schema("month"),
    "files": pa.schema(
        [
            ("theta", pa.string()),
            ("year", pa.int32()),
            ("month", pa.int32()),
            ("events", pa.int64()),
            ("no_os", pa.int64()),
            ("osv_mismatch", pa.int64()),
            ("chain_pairs", pa.int64()),
            ("same_dir_pairs", pa.int64()),
        ]
    ),
}
PERIOD = {"weekly": "week", "monthly": "month"}


class InputError(Exception):
    """No se pudo listar o leer una raíz o el catálogo, o escribir la salida: sale con código 1."""


@dataclass
class Counts:
    """Los conteos de un archivo o de un θ.

    `weekly` y `monthly`: `{(día de inicio desde la época, dirección): celda}`; la celda tiene 7
    totales (`EVENTS` … `NET_OSV_SUM`), los 25 tramos `b`, los 25 `n` y los 8 `p`.
    """

    events: int = 0
    no_os: int = 0
    osv_mismatch: int = 0
    chain_pairs: int = 0
    same_dir_pairs: int = 0
    weekly: dict[tuple[int, int], list] = field(default_factory=dict)
    monthly: dict[tuple[int, int], list] = field(default_factory=dict)

    def merge(self, other: Counts) -> None:
        self.events += other.events
        self.no_os += other.no_os
        self.osv_mismatch += other.osv_mismatch
        self.chain_pairs += other.chain_pairs
        self.same_dir_pairs += other.same_dir_pairs
        for mine, theirs in (
            (self.weekly, other.weekly),
            (self.monthly, other.monthly),
        ):
            for key, values in theirs.items():
                cell = mine.setdefault(key, new_cell())
                for i, value in enumerate(values):
                    cell[i] += value


@dataclass
class FileResult:
    """Lo que deja un `(θ, mes)`: sus conteos y su primer y último evento `(clave, dirección)`."""

    counts: Counts
    first: tuple[int, int] | None = None
    last: tuple[int, int] | None = None


@dataclass
class Params:
    """Los escalares exactos que usan las reglas: θ, `cost` y `fee`."""

    theta: Decimal
    cost: Decimal
    fee: Decimal

    def __post_init__(self) -> None:
        self.theta_scalar = pa.scalar(self.theta, pa.decimal128(9, 8))
        self.theta_float = float(self.theta)
        self.cost_float = float(self.cost)
        self.cost_up = decimal_scalar(1 + self.cost)
        self.cost_down = decimal_scalar(1 - self.cost)
        self.fee_up = decimal_scalar(1 + self.fee)
        self.fee_down = decimal_scalar(1 - self.fee)


def new_cell() -> list:
    return [0] * 4 + [0.0] * 3 + [0] * (CELL - 7)


def decimal_scalar(value: Decimal) -> pa.Scalar:
    return pa.scalar(value, pa.decimal128(10, 8))


def log(message: str) -> None:
    print(message, flush=True)


def project() -> str | None:
    match = re.match(r"gs://(.+)-ops/", os.environ.get("OPS_RESULTS_URI", ""))
    return match[1] if match else None


def open_fs(uri: str) -> tuple[pafs.FileSystem, str]:
    """El sistema de archivos y la ruta de un `gs://` o de una ruta local."""
    if uri.startswith("gs://"):
        return pafs.FileSystem.from_uri(uri)
    return pafs.LocalFileSystem(), str(Path(uri).resolve())


def series_root(root: str, key: tuple[str, str, str]) -> str:
    provider, market, asset = key
    return f"{root.rstrip('/')}/provider={provider}/market={market}/asset={asset}"


def gcs_names(bucket: str, prefix: str) -> list[str]:
    """Los nombres de los objetos de `gs://bucket/prefix`, listados por la API de GCS."""
    from google.cloud import storage

    return [b.name for b in storage.Client().list_blobs(bucket, prefix=prefix)]


def list_files(root: str) -> list[str]:
    """Todos los archivos bajo `root`, de forma recursiva: objetos por prefijo en GCS."""
    if not root.startswith("gs://"):
        return [str(p) for p in Path(root).rglob("*") if p.is_file()]
    bucket, _, prefix = root.removeprefix("gs://").partition("/")
    prefix = prefix.rstrip("/") + "/"
    try:
        return [f"gs://{bucket}/{name}" for name in gcs_names(bucket, prefix)]
    except Exception as exc:
        raise InputError(
            f"no se pudo listar {root}: {type(exc).__name__}: {exc}"
        ) from exc


def listing(files: list[str], thetas: set[str]) -> dict[tuple[str, str], str]:
    """`{(θ, YYYY-MM): ruta}` de los `events.parquet` de los θ dados, entre los `files`."""
    found = {}
    for path in files:
        match = FILE.search(path)
        if match and match[1] in thetas:
            found[match[1], f"{match[2]}-{match[3]}"] = path
    return found


def read_catalog(source: str) -> list[str]:
    """Los θ del catálogo de L2 (`scale: 100000000` y `- <round(θ × 10⁸)>`) como texto."""
    try:
        fs, resolved = open_fs(source)
        with fs.open_input_stream(resolved) as stream:
            text = stream.read().decode()
    except OSError as exc:
        raise InputError(f"no se pudo leer el catálogo {source}: {exc}") from exc
    if not re.search(r"^scale:\s*100000000\s*(?:#.*)?$", text, re.MULTILINE):
        raise InputError(f"{source}: `scale` debe ser 100000000")
    integers = [
        int(m[1]) for m in re.finditer(r"^\s*-\s*(\d+)\s*(?:#.*)?$", text, re.MULTILINE)
    ]
    if not integers:
        raise InputError(f"{source}: sin θ")
    return [f"{Decimal(i).scaleb(-8):.8f}" for i in sorted(integers)]


def month_number(month: str) -> int:
    year, number = month.split("-")
    return int(year) * 12 + int(number) - 1


def month_range(first: str | None, last: str | None) -> list[str]:
    """Los meses `YYYY-MM` de `first` a `last`, ambos incluidos; vacío si falta un extremo."""
    if first is None or last is None:
        return []
    return [
        f"{n // 12:04d}-{n % 12 + 1:02d}"
        for n in range(month_number(first), month_number(last) + 1)
    ]


def parse_fraction(text: str) -> Decimal:
    """Un `--cost` o `--fee`: 0 < valor < 1 y exacto a 8 decimales; si no, `ValueError`."""
    if not PARAM.match(text):
        raise ValueError(f"{text!r} no es un decimal sin signo ni exponente")
    value = Decimal(text)
    if not 0 < value < 1:
        raise ValueError(f"{text} debe cumplir 0 < valor < 1")
    if value != value.quantize(GRID):
        raise ValueError(f"{text} tiene más de 8 decimales")
    return value


def week_start(confirm: pa.ChunkedArray) -> pa.ChunkedArray:
    """El lunes de la semana de cada `confirm_time`, en días desde la época."""
    day = pc.divide(confirm, DAY_US)  # entero con tiempos positivos: es el piso
    shifted = pc.add(day, EPOCH_MONDAY_SHIFT)
    since_monday = pc.subtract(shifted, pc.multiply(pc.divide(shifted, 7), 7))
    return pc.subtract(day, since_monday)


def month_start(confirm: pa.ChunkedArray) -> pa.ChunkedArray:
    """El día 1 del mes UTC de cada `confirm_time`, en días desde la época."""
    moment = pc.cast(confirm, pa.timestamp("us"))
    first = pc.floor_temporal(moment, unit="month")
    return pc.cast(pc.cast(first, pa.date32()), pa.int32())


def osv_bin(diff: pa.ChunkedArray, unit: pa.ChunkedArray) -> pa.ChunkedArray:
    """El tramo de cada evento: cuántos bordes alcanza, en decimal exacto.

    `diff` = `abs(extreme_price − confirm_price)`; `unit` = `reference_price × theta`. Un evento
    alcanza el borde si `diff ≥ borde × unit`.
    """
    index = None
    for edge in EDGE_SCALARS:
        reached = pc.cast(pc.greater_equal(diff, pc.multiply(unit, edge)), pa.int16())
        index = reached if index is None else pc.add(index, reached)
    return index


def reaches_cost(
    conf: pa.ChunkedArray,
    ext: pa.ChunkedArray,
    up: pa.ChunkedArray,
    params: Params,
) -> pa.ChunkedArray:
    """`ge_cost`: el extremo cubre `cost` sobre el precio de confirmación, en decimal exacto."""
    return pc.if_else(
        up,
        pc.greater_equal(ext, pc.multiply(conf, params.cost_up)),
        pc.less_equal(ext, pc.multiply(conf, params.cost_down)),
    )


def net_after_cost(
    conf: pa.ChunkedArray,
    ext: pa.ChunkedArray,
    up: pa.ChunkedArray,
    params: Params,
) -> pa.ChunkedArray:
    """El neto de cada evento tras pagar `cost`, en decimal exacto (sale `decimal128(30, 16)`).

    Subida: `extreme − confirm × (1 + cost)`; bajada: `confirm × (1 − cost) − extreme`. `net ≥ 0`
    es `ge_cost`.
    """
    return pc.if_else(
        up,
        pc.subtract(ext, pc.multiply(conf, params.cost_up)),
        pc.subtract(pc.multiply(conf, params.cost_down), ext),
    )


def net_bin(net: pa.ChunkedArray, unit: pa.ChunkedArray) -> pa.ChunkedArray:
    """El tramo del neto en veces umbral: cuántos bordes alcanza (`net ≥ borde × unit`), exacto.

    `unit` = `reference_price × theta`. Los bordes son los de `osv`. Solo vale para `net ≥ 0`.
    """
    index = None
    for edge in EDGE_SCALARS:
        reached = pc.cast(pc.greater_equal(net, pc.multiply(unit, edge)), pa.int16())
        index = reached if index is None else pc.add(index, reached)
    return index


def price_bin(net: pa.ChunkedArray, conf: pa.ChunkedArray) -> pa.ChunkedArray:
    """El tramo del neto en fracción del precio: cuántos bordes alcanza (`net ≥ q × confirm`), exacto."""
    index = None
    for edge in PRICE_EDGE_SCALARS:
        reached = pc.cast(pc.greater_equal(net, pc.multiply(conf, edge)), pa.int16())
        index = reached if index is None else pc.add(index, reached)
    return index


def reaches_fee(
    conf: pa.ChunkedArray,
    ext: pa.ChunkedArray,
    up: pa.ChunkedArray,
    params: Params,
) -> pa.ChunkedArray:
    """`ge_fee`: el extremo cubre la comisión por lado de entrada y de salida, en decimal exacto."""
    return pc.if_else(
        up,
        pc.greater_equal(
            pc.multiply(ext, params.fee_down), pc.multiply(conf, params.fee_up)
        ),
        pc.less_equal(
            pc.multiply(ext, params.fee_up), pc.multiply(conf, params.fee_down)
        ),
    )


def osv_float(
    ref: pa.ChunkedArray,
    conf: pa.ChunkedArray,
    ext: pa.ChunkedArray,
    params: Params,
) -> pa.ChunkedArray:
    """`osv` como lo calcula `derived.sql`: cada precio a `float64` y luego el cociente."""
    ref_f, conf_f, ext_f = (pc.cast(x, pa.float64()) for x in (ref, conf, ext))
    return pc.divide(
        pc.abs(pc.subtract(ext_f, conf_f)), pc.multiply(ref_f, params.theta_float)
    )


def add_cells(
    target: dict[tuple[int, int], list],
    period: pa.ChunkedArray,
    frame: pa.Table,
) -> None:
    """Suma al `target` los totales y los tramos de un row group, agrupados por período y dirección."""
    keyed = frame.append_column("period", period)
    totals = keyed.group_by(["period", "direction"]).aggregate(
        [
            ("no_os", "count"),
            ("no_os", "sum"),
            ("ge_cost", "sum"),
            ("ge_fee", "sum"),
            ("osv", "sum"),
            ("osv_sq", "sum"),
            ("net_osv", "sum"),
        ]
    )
    for row in zip(
        totals["period"].to_pylist(),
        totals["direction"].to_pylist(),
        totals["no_os_count"].to_pylist(),
        totals["no_os_sum"].to_pylist(),
        totals["ge_cost_sum"].to_pylist(),
        totals["ge_fee_sum"].to_pylist(),
        totals["osv_sum"].to_pylist(),
        totals["osv_sq_sum"].to_pylist(),
        totals["net_osv_sum"].to_pylist(),
        strict=True,
    ):
        cell = target.setdefault(row[:2], new_cell())
        cell[EVENTS] += row[2]
        cell[NO_OS] += row[3]
        cell[GE_COST] += row[4]
        cell[GE_FEE] += row[5]
        cell[OSV_SUM] += row[6]
        cell[OSV_SQ_SUM] += row[7]
        cell[NET_OSV_SUM] += row[8]
    with_overshoot = keyed.filter(pc.equal(keyed["no_os"], 0))
    if not len(with_overshoot):
        return
    bins = with_overshoot.group_by(["period", "direction", "bin"]).aggregate(
        [("bin", "count")]
    )
    for period_day, direction, index, count in zip(
        bins["period"].to_pylist(),
        bins["direction"].to_pylist(),
        bins["bin"].to_pylist(),
        bins["bin_count"].to_pylist(),
        strict=True,
    ):
        target[period_day, direction][B_START + index] += count
    # El neto solo se clasifica en los eventos que cubren el costo (`ge_cost`).
    covered = keyed.filter(pc.equal(keyed["ge_cost"], 1))
    if not len(covered):
        return
    for column, start in (("net_bin", N_START), ("price_bin", P_START)):
        grouped = covered.group_by(["period", "direction", column]).aggregate(
            [(column, "count")]
        )
        for period_day, direction, index, count in zip(
            grouped["period"].to_pylist(),
            grouped["direction"].to_pylist(),
            grouped[column].to_pylist(),
            grouped[f"{column}_count"].to_pylist(),
            strict=True,
        ):
            target[period_day, direction][start + index] += count


def count_group(events: pa.Table, params: Params) -> Counts:
    """Los conteos de un row group de `events`, sin los pares."""
    if any(events[name].null_count for name in EVENT_COLUMNS):
        raise ValueError("nulos")
    result = Counts(events=len(events))
    if not len(events):
        return result
    ref, conf, ext = (events[n].cast(PRICE_TYPE) for n in EVENT_COLUMNS[:3])
    confirm, direction = events["confirm_time"], events["direction"]
    if (
        pc.min(ref).as_py() <= 0
        or pc.min(conf).as_py() <= 0
        or pc.min(ext).as_py() <= 0
    ):
        raise ValueError("precio no positivo")
    if pc.min(confirm).as_py() < 0:
        raise ValueError("confirm_time negativo")
    if pc.min(pc.subtract(events["extreme_agg_trade_id"], events[KEY])).as_py() < 0:
        raise ValueError("extremo antes de la confirmación")
    up = pc.equal(direction, 1)
    if pc.sum(pc.cast(pc.or_(up, pc.equal(direction, -1)), pa.int64())).as_py() != len(
        events
    ):
        raise ValueError("direction distinta de 1 y -1")

    no_os = pc.equal(events["extreme_agg_trade_id"], events[KEY])
    diff = pc.abs(pc.subtract(ext, conf))
    unit = pc.multiply(ref, params.theta_scalar)
    flat = pc.equal(diff, 0)
    result.no_os = pc.sum(pc.cast(no_os, pa.int64())).as_py() or 0
    result.osv_mismatch = (
        pc.sum(pc.cast(pc.not_equal(no_os, flat), pa.int64())).as_py() or 0
    )
    osv = pc.if_else(no_os, 0.0, osv_float(ref, conf, ext, params))
    cost_osv = pc.divide(
        pc.multiply(pc.cast(conf, pa.float64()), params.cost_float),
        pc.multiply(pc.cast(ref, pa.float64()), params.theta_float),
    )
    net = net_after_cost(conf, ext, up, params)
    frame = pa.table(
        {
            "direction": direction,
            "no_os": pc.cast(no_os, pa.int64()),
            "ge_cost": pc.cast(reaches_cost(conf, ext, up, params), pa.int64()),
            "ge_fee": pc.cast(reaches_fee(conf, ext, up, params), pa.int64()),
            "osv": osv,
            "osv_sq": pc.multiply(osv, osv),
            "net_osv": pc.subtract(osv, cost_osv),
            "bin": osv_bin(diff, unit),
            "net_bin": net_bin(net, unit),
            "price_bin": price_bin(net, conf),
        }
    )
    add_cells(result.weekly, week_start(confirm), frame)
    add_cells(result.monthly, month_start(confirm), frame)
    return result


def read_file(fs: pafs.FileSystem, events_path: str, params: Params) -> FileResult:
    """Los conteos de un `(θ, mes)`: un row group de `events` a la vez y los pares de adentro."""
    total = Counts()
    first: tuple[int, int] | None = None
    last: tuple[int, int] | None = None
    with fs.open_input_file(events_path) as handle:
        file = pq.ParquetFile(handle)
        for index in range(file.num_row_groups):
            events = file.read_row_group(index, columns=list(EVENT_COLUMNS))
            if len(events):
                keys = events[KEY].combine_chunks()
                directions = events["direction"].combine_chunks()
                if keys.null_count or (
                    len(keys) > 1
                    and pc.min(pc.subtract(keys[1:], keys[:-1])).as_py() <= 0
                ):
                    raise ValueError(f"{KEY} nula o que no crece")
                if last is not None and pc.min(keys).as_py() <= last[0]:
                    raise ValueError(f"{KEY} nula o que no crece entre row groups")
                total.merge(count_group(events, params))
                # Los pares de adentro del row group y el que lo une con el row group anterior.
                total.chain_pairs += len(keys) - 1
                total.same_dir_pairs += (
                    pc.sum(
                        pc.cast(pc.equal(directions[1:], directions[:-1]), pa.int64())
                    ).as_py()
                    or 0
                )
                if last is not None:
                    total.chain_pairs += 1
                    total.same_dir_pairs += int(directions[0].as_py() == last[1])
                if first is None:
                    first = (keys[0].as_py(), directions[0].as_py())
                last = (keys[-1].as_py(), directions[-1].as_py())
                del keys, directions
            del events
    return FileResult(total, first, last)


def collect(
    fs: pafs.FileSystem,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str], str],
    params: dict[str, Params],
    readers: int,
):
    """Genera `(θ, por archivo, faltantes, conteos)` de cada θ del catálogo al cerrarlo.

    `por archivo` es `{mes: Counts}` de los `(θ, mes)` leídos; `faltantes`, `[(mes, motivo)]` de los
    sin `events.parquet` o ilegibles. Un `(θ, mes)` por lector. Todos se piden de entrada y se
    consumen en orden de θ y mes: el hilo principal suma los conteos de cada archivo, añade el par
    de frontera con el mes anterior y suelta el futuro.
    """
    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        futures = {
            (theta, month): pool.submit(
                read_file,
                fs,
                present[theta, month].removeprefix("gs://"),
                params[theta],
            )
            for theta in catalog
            for month in months
            if (theta, month) in present
        }
        for theta in catalog:
            counts, per_file, missing = Counts(), {}, []
            tail: tuple[int, int] | None = (
                None  # último evento del mes anterior, sin hueco
            )
            for month in months:
                future = futures.pop((theta, month), None)
                if future is None:
                    missing.append((month, "sin events.parquet"))
                    tail = None
                    continue
                try:
                    result = future.result()
                    if tail is not None and result.first is not None:
                        if result.first[0] <= tail[0]:
                            raise ValueError(
                                f"{KEY} no crece respecto del mes anterior"
                            )
                        result.counts.chain_pairs += 1
                        result.counts.same_dir_pairs += int(result.first[1] == tail[1])
                except Exception as exc:  # noqa: BLE001 - un archivo ilegible es un faltante
                    reason = f"{type(exc).__name__}: {exc}"
                    log(f"FALLO θ={theta} {month}: {reason}")
                    missing.append((month, reason))
                    tail = None
                    continue
                if result.last is not None:
                    tail = result.last
                per_file[month] = result.counts
                counts.merge(result.counts)
                del result
            yield theta, per_file, missing, counts
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def day_array(days: list[int]) -> pa.Array:
    return pa.array(days, pa.int32()).cast(pa.date32())


def theta_tables(
    theta: str, counts: Counts, per_file: dict[str, Counts]
) -> dict[str, pa.Table]:
    """Las tres tablas de un θ, ordenadas por sus llaves, ya en columnas Arrow."""
    tables = {}
    for name, cells in (("weekly", counts.weekly), ("monthly", counts.monthly)):
        keys = sorted(cells)
        columns = {
            "theta": pa.array([theta] * len(keys), pa.string()),
            PERIOD[name]: day_array([k[0] for k in keys]),
            "direction": pa.array([k[1] for k in keys], pa.int8()),
        }
        for position, column in enumerate(
            [
                "events",
                "no_os",
                "ge_cost",
                "ge_fee",
                "osv_sum",
                "osv_sq_sum",
                "net_osv_sum",
            ]
            + BIN_COLUMNS
            + NET_BIN_COLUMNS
            + PRICE_BIN_COLUMNS
        ):
            columns[column] = pa.array(
                [cells[k][position] for k in keys], SCHEMAS[name].field(column).type
            )
        tables[name] = pa.table(columns, schema=SCHEMAS[name])
    months = sorted(per_file)
    files = {
        "theta": [theta] * len(months),
        "year": [int(m[:4]) for m in months],
        "month": [int(m[5:]) for m in months],
        "events": [per_file[m].events for m in months],
        "no_os": [per_file[m].no_os for m in months],
        "osv_mismatch": [per_file[m].osv_mismatch for m in months],
        "chain_pairs": [per_file[m].chain_pairs for m in months],
        "same_dir_pairs": [per_file[m].same_dir_pairs for m in months],
    }
    tables["files"] = pa.Table.from_pydict(files, schema=SCHEMAS["files"])
    return tables


def cell_sums(cells: dict[tuple[int, int], list]) -> list:
    return [sum(cell[i] for cell in cells.values()) for i in range(CELL)]


def theta_mismatch(counts: Counts) -> str | None:
    """Los cruces de un θ: las tres tablas suman lo mismo y los tramos suman `events − no_os`."""
    weekly, monthly = cell_sums(counts.weekly), cell_sums(counts.monthly)
    for name, sums, cells in (
        ("weekly", weekly, counts.weekly),
        ("monthly", monthly, counts.monthly),
    ):
        if sums[EVENTS] != counts.events or sums[NO_OS] != counts.no_os:
            return f"{name} no suma events y no_os de files"
        if sum(sums[B_START:N_START]) != counts.events - counts.no_os:
            return f"los tramos de {name} no suman events − no_os"
        if sum(sums[N_START:P_START]) != sums[GE_COST]:
            return f"los tramos n de {name} no suman ge_cost"
        if sum(sums[P_START:]) != sums[GE_COST]:
            return f"los tramos p de {name} no suman ge_cost"
        for key, cell in cells.items():
            if sum(cell[B_START:N_START]) != cell[EVENTS] - cell[NO_OS]:
                return f"los tramos de {name} {key} no suman events − no_os"
            if sum(cell[N_START:P_START]) != cell[GE_COST]:
                return f"los tramos n de {name} {key} no suman ge_cost"
            if sum(cell[P_START:]) != cell[GE_COST]:
                return f"los tramos p de {name} {key} no suman ge_cost"
    if any(weekly[i] != monthly[i] for i in (GE_COST, GE_FEE)):
        return "weekly y monthly no suman lo mismo en ge_cost o ge_fee"
    if not all(
        math.isclose(weekly[i], monthly[i], rel_tol=1e-9, abs_tol=1e-6)
        for i in FLOAT_CELLS
    ):
        return "weekly y monthly no suman lo mismo en osv_sum, osv_sq_sum o net_osv_sum"
    return None


def total(table: pa.Table, column: str):
    """La suma de una columna entera (exacta, en un entero de Python) o `float64`."""
    return sum(
        (pc.sum(chunk).as_py() or 0)
        if pa.types.is_floating(chunk.type)
        else int(pc.sum(pc.cast(chunk, pa.decimal128(38, 0))).as_py() or 0)
        for chunk in table[column].chunks
    )


def table_totals(tables: dict[str, pa.Table]) -> dict[str, dict]:
    """Filas y totales de cada tabla, para la ficha y para la igualdad entre ellas."""
    totals: dict[str, dict] = {}
    for name in ("weekly", "monthly"):
        table = tables[name]
        totals[name] = {
            "rows": table.num_rows,
            **{
                column: total(table, column)
                for column in (
                    "events",
                    "no_os",
                    "ge_cost",
                    "ge_fee",
                    "osv_sum",
                    "osv_sq_sum",
                    "net_osv_sum",
                )
            },
            "bins": sum(total(table, column) for column in BIN_COLUMNS),
            "net_bins": sum(total(table, column) for column in NET_BIN_COLUMNS),
            "price_bins": sum(total(table, column) for column in PRICE_BIN_COLUMNS),
        }
    files = tables["files"]
    totals["files"] = {
        "rows": files.num_rows,
        **{
            column: total(files, column)
            for column in (
                "events",
                "no_os",
                "osv_mismatch",
                "chain_pairs",
                "same_dir_pairs",
            )
        },
    }
    return totals


def totals_add_up(events: int, totals: dict[str, dict]) -> bool:
    """Las tres tablas suman lo mismo y los tramos suman `events − no_os`."""
    weekly, monthly, files = (totals[n] for n in ("weekly", "monthly", "files"))
    return (
        events == weekly["events"] == monthly["events"] == files["events"]
        and weekly["no_os"] == monthly["no_os"] == files["no_os"]
        and weekly["bins"] == monthly["bins"] == events - files["no_os"]
        and weekly["ge_cost"] == monthly["ge_cost"]
        and weekly["net_bins"] == monthly["net_bins"] == weekly["ge_cost"]
        and weekly["price_bins"] == monthly["price_bins"] == weekly["ge_cost"]
        and weekly["ge_fee"] == monthly["ge_fee"]
        and all(
            math.isclose(weekly[c], monthly[c], rel_tol=1e-9, abs_tol=1e-6)
            for c in ("osv_sum", "osv_sq_sum", "net_osv_sum")
        )
    )


def ops_version() -> str:
    """La versión de ops_tools: `IMAGE_VERSION` en la imagen, el `VERSION` del repo en local."""
    image = os.environ.get("IMAGE_VERSION")
    if image:
        return image
    version = Path(__file__).resolve().parents[1] / "VERSION"
    return version.read_text().strip() if version.is_file() else "unknown"


def execution_name() -> str:
    """El nombre de la ejecución: el último tramo de `OPS_RESULTS_URI`, o `local`."""
    uri = os.environ.get("OPS_RESULTS_URI", "").rstrip("/")
    return uri.rsplit("/", 1)[-1] if uri.startswith("gs://") and "/" in uri else "local"


def destination(ns: argparse.Namespace, analysis_root: str, sample: str) -> str:
    return (
        f"{analysis_root.rstrip('/')}/l3/provider={ns.provider}/market={ns.market}"
        f"/asset={ns.asset}/overshoot-census/{sample}"
    )


def meta_exists(dest: str) -> bool:
    fs, path = open_fs(f"{dest}/meta.json")
    try:
        return fs.get_file_info(path).type != pafs.FileType.NotFound
    except OSError as exc:
        raise InputError(f"no se pudo comprobar {dest}/meta.json: {exc}") from exc


def write_output(dest: str, name: str, writer) -> str:
    """Escribe `<dest>/<name>` con `writer(stream)`; en local crea la carpeta."""
    fs, path = open_fs(f"{dest}/{name}")
    if not dest.startswith("gs://"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with fs.open_output_stream(path) as stream:
        writer(stream)
    return f"{dest}/{name}"


def write_tables(dest: str, tables: dict[str, pa.Table]) -> None:
    for name, table in tables.items():
        write_output(
            dest,
            f"{name}.parquet",
            lambda stream, table=table: pq.write_table(table, stream),
        )
        log(f"tabla en {dest}/{name}.parquet")


def parse_min_theta(
    parser: argparse.ArgumentParser, text: str | None
) -> Decimal | None:
    """`--min-theta` como decimal exacto (como los θ del catálogo); fuera de [0, 1) es error de uso."""
    if text is None:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        value = None
    if value is None or not value.is_finite() or not 0 <= value < 1:
        parser.error(f"--min-theta {text}: se esperaba una fracción, 0 <= valor < 1")
    return value


def run(parser: argparse.ArgumentParser, ns: argparse.Namespace) -> int:
    values = {}
    for option, text in (("--cost", ns.cost), ("--fee", ns.fee)):
        try:
            values[option] = parse_fraction(text)
        except ValueError as exc:
            parser.error(f"{option} {exc}")
    cost, fee = values["--cost"], values["--fee"]
    key = (ns.provider, ns.market, ns.asset)
    name_project = project()
    if (
        not (ns.catalog and ns.events_root and ns.analysis_root)
        and name_project is None
    ):
        parser.error(
            "sin --catalog, --events-root y --analysis-root y sin "
            "OPS_RESULTS_URI: no sé de qué proyecto es"
        )
    catalog_uri = ns.catalog or f"gs://{name_project}-manifest/l2/thetas.yaml"
    events_root = ns.events_root or f"gs://{name_project}-dc-events/l2"
    analysis_root = ns.analysis_root or f"gs://{name_project}-viz/analysis"
    for option, value in (("--from", ns.from_month), ("--to", ns.to_month)):
        if value is not None and not MONTH.match(value):
            parser.error(f"{option} {value}: se esperaba YYYY-MM")
    if ns.from_month and ns.to_month and ns.from_month > ns.to_month:
        parser.error(f"--from {ns.from_month} es posterior a --to {ns.to_month}")
    if ns.readers < 1:
        parser.error("--readers debe ser al menos 1")
    min_theta = parse_min_theta(parser, ns.min_theta)
    if ns.sample is not None and not SAMPLE.match(ns.sample):
        parser.error(f"--sample {ns.sample}: solo letras, cifras, `.`, `_` y `-`")

    started = time.perf_counter()
    try:
        catalog = read_catalog(catalog_uri)
        event_files = list_files(series_root(events_root, key))
    except InputError as exc:
        log(f"FALLO {exc}")
        return 1
    if min_theta is not None:
        catalog = [t for t in catalog if Decimal(t) > min_theta]
        if not catalog:
            log(f"FALLO ningún θ del catálogo es mayor que --min-theta {ns.min_theta}")
            return 1
    present = listing(event_files, set(catalog))
    del event_files
    seen = sorted({month for _, month in present})
    months = month_range(
        ns.from_month or (seen[0] if seen else None),
        ns.to_month or (seen[-1] if seen else None),
    )
    if not months:
        log(
            f"FALLO sin events.parquet de ningún θ bajo {series_root(events_root, key)}"
        )
        return 1
    sample = ns.sample or f"{months[0]}_{months[-1]}"
    dest = destination(ns, analysis_root, sample)
    try:
        exists = meta_exists(dest)
    except InputError as exc:
        log(f"FALLO {exc}")
        return 1
    if exists:
        log(f"USO {dest}/meta.json ya existe: no se pisa; elige otro --sample")
        return 2
    fs, _ = open_fs(events_root)
    params = {theta: Params(Decimal(theta), cost, fee) for theta in catalog}
    log(
        f"inicio: catálogo={catalog_uri} l2={events_root} destino={dest} "
        f"θ={len(catalog)} meses={months[0]}..{months[-1]} cost={cost:.8f} fee={fee:.8f} "
        f"readers={ns.readers}"
    )

    tables: dict[str, list[pa.Table]] = {name: [] for name in SCHEMAS}
    read_thetas: list[str] = []
    missing_files: list[dict[str, str]] = []
    mismatches: list[str] = []
    files_read = events = same_dir = 0
    for theta, per_file, missing, counts in collect(
        fs, catalog, months, present, params, ns.readers
    ):
        log(
            f"θ={theta} archivos={len(per_file)} faltantes={len(missing)} "
            f"events={counts.events:,} no_os={counts.no_os:,} "
            f"ge_cost={cell_sums(counts.weekly)[GE_COST]:,} "
            f"ge_fee={cell_sums(counts.weekly)[GE_FEE]:,} "
            f"osv_mismatch={counts.osv_mismatch:,} chain_pairs={counts.chain_pairs:,} "
            f"same_dir_pairs={counts.same_dir_pairs:,}"
        )
        reason = theta_mismatch(counts)
        if reason:
            mismatches.append(f"θ={theta}: {reason}")
        for name, table in theta_tables(theta, counts, per_file).items():
            tables[name].append(table)
        missing_files += [
            {"theta": theta, "month": month, "reason": reason}
            for month, reason in missing
        ]
        if per_file:
            read_thetas.append(theta)
        files_read += len(per_file)
        events += counts.events
        same_dir += counts.same_dir_pairs
        del counts, per_file

    def summary() -> None:
        if same_dir:
            log(
                f"ALERTA same_dir_pairs={same_dir}: hay eventos seguidos con la misma "
                "dirección; no se interpreta nada que dependa de la alternancia"
            )
        log(
            f"overshoot census: thetas={len(read_thetas)} archivos={files_read} "
            f"faltantes={len(missing_files)} eventos={events} "
            f"pared_s={time.perf_counter() - started:.1f}"
        )

    if not files_read:
        summary()
        return 1
    joined = {name: pa.concat_tables(parts) for name, parts in tables.items()}
    del tables
    totals = table_totals(joined)
    if mismatches or not totals_add_up(events, totals):
        for line in mismatches:
            log(f"FALLO {line}")
        log(f"FALLO las tablas no suman lo mismo: filas leídas={events} {totals}")
        summary()
        return 1
    meta = {
        "script": "l3_overshoot_census.py",
        "ops_tools_version": ops_version(),
        "execution": execution_name(),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": ns.provider,
        "market": ns.market,
        "asset": ns.asset,
        "sample": sample,
        "months": {"from": months[0], "to": months[-1]},
        "thetas": catalog,
        "thetas_read": read_thetas,
        "cost": f"{cost:.8f}",
        "fee": f"{fee:.8f}",
        "osv_edges": [float(edge) for edge in EDGES],
        "osv_bins": BINS,
        "net_edges": [float(edge) for edge in EDGES],
        "net_bins": BINS,
        "price_edges": [float(edge) for edge in PRICE_EDGES],
        "price_bins": PRICE_BINS,
        "min_theta": ns.min_theta if min_theta is not None else None,
        "files_read": files_read,
        "events": events,
        "tables": totals,
        "missing_files": missing_files,
    }
    try:
        write_tables(dest, joined)
        del joined
        write_output(
            dest,
            "meta.json",
            lambda stream: stream.write(
                (json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode()
            ),
        )
        log(f"ficha en {dest}/meta.json")
    except Exception as exc:  # noqa: BLE001 - sin salida completa no hay ficha
        log(f"FALLO no se pudo escribir en {dest}: {type(exc).__name__}: {exc}")
        summary()
        return 1
    summary()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cost", required=True, help="fracción del precio de confirmación"
    )
    parser.add_argument("--fee", required=True, help="comisión por lado")
    parser.add_argument("--catalog")
    parser.add_argument("--events-root")
    parser.add_argument("--l3-root", help="sin efecto: no se lee L3")
    parser.add_argument("--analysis-root")
    parser.add_argument("--sample")
    parser.add_argument("--provider", default="binance")
    parser.add_argument("--market", default="spot")
    parser.add_argument("--asset", default="BTCUSDT")
    parser.add_argument("--from", dest="from_month", metavar="YYYY-MM")
    parser.add_argument("--to", dest="to_month", metavar="YYYY-MM")
    parser.add_argument("--readers", type=int, default=8)
    parser.add_argument("--min-theta", dest="min_theta", metavar="FRACCIÓN")
    return run(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
