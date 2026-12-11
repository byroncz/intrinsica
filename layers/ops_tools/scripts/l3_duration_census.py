"""Censo de duración neta y de duración por fase por θ y semana, para el cierre exploratorio (ITSC-439).

Para cada θ del catálogo y cada mes con `events.parquet` en L2, lee un row group a la vez:
  - de `events.parquet` (L2): `reference_time`, `confirm_time`, `extreme_time`,
    `confirm_agg_trade_id` y `extreme_agg_trade_id`;
  - de `summaries.parquet` (L3): `confirm_agg_trade_id`, `c_duration` y `os_duration`;
  - de `path.parquet` (L3): `confirm_agg_trade_id`, `c_idle_fraction` y `os_idle_fraction`.
Solo cuenta y guarda: no dibuja ni analiza. De las tablas salen los gráficos.

Los tres archivos se unen por `confirm_agg_trade_id` dentro del mismo θ y mes. Un evento de L2 sin
fila en `summaries` o sin fila en `path` no se descarta: su `net_duration` es nula y cuenta en
`net_null`.

Por evento (todo en µs):
  - `duration` = `extreme_time − reference_time`;
  - `net_duration`: la fórmula de la vista `derived` (contrato de datos, «`net_duration` es N»). A
    `duration` se le restan cuatro silencios: `c_idle_fraction · c_duration`;
    `os_idle_fraction · os_duration`; `confirm_time − c_duration − reference_time` si es
    estrictamente mayor que 10 000 000 µs; `extreme_time − os_duration − confirm_time` si es
    estrictamente mayor que 10 000 000 µs. Un término nulo cuenta 0. El resultado se redondea al
    microsegundo antes de asignarle tramo;
  - `c_span` = `confirm_time − reference_time`; `os_span` = `extreme_time − confirm_time`;
  - sin overshoot (`no_os`): `extreme_agg_trade_id` = `confirm_agg_trade_id`;
  - la semana sale de `confirm_time` en UTC y empieza el lunes a las 00:00, igual que en
    `l2_event_census.py`.

Tres tablas Parquet y una ficha, en `<analysis-root>/l3/provider=<p>/market=<m>/asset=<a>/
duration-census/<sample>/`:
  - `weekly_net.parquet`: `theta`, `week` (fecha del lunes), `duration_bin` (0..29), `net_bin`
    (0..29, o −1 si `net_duration` es nula), `events`, `duration_sum_us`, `net_duration_sum_us`
    (una fila con `net_bin` −1 suma 0 aquí);
  - `weekly_phase.parquet`: `theta`, `week`, `phase` (`c` u `os`), `span_bin` (0..29), `events`,
    `span_sum_us`. La fase `c` trae todos los eventos; la `os`, solo los que tienen overshoot;
  - `files.parquet`: `theta`, `year`, `month` (los del archivo), `events`, `no_os`, `net_null`,
    `touched` (eventos con descuento mayor que cero) y `discount_sum_us` (Σ de
    `duration − net_duration` de los eventos con `net_duration` no nula);
  - `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ, bordes de los
    tramos, valor del silencio, filas y totales de cada tabla, meses con `summaries` o `path`
    ausentes y archivos faltantes con su motivo. Se escribe de última: su presencia dice que la
    salida está completa.
Las tablas semanales solo traen filas con `events` mayor que cero. `files` trae una fila por archivo
de L2 leído, también con cero eventos. Las tres tablas deben sumar lo mismo; si no, el script no
escribe la ficha y sale con 1.

Los tramos son los 30 de `l2_event_census.py`, con los mismos bordes y el borde inferior incluido:
0,001; 0,01; 0,1; 1; 2; 5; 10; 20; 30; 60; 120; 180; 300; 600; 900; 1 800; 3 600; 7 200; 14 400;
28 800; 43 200; 86 400; 172 800; 259 200; 604 800; 1 209 600; 2 592 000; 5 184 000; 7 776 000 s.

Args (todos opcionales):
  --catalog gs://<proyecto>-manifest/l2/thetas.yaml   (el catálogo único de θ; también local)
  --events-root gs://<proyecto>-dc-events/l2          (también una ruta local, disposición hive)
  --l3-root gs://<proyecto>-dc-descriptors/l3         (también una ruta local, disposición hive)
  --analysis-root gs://<proyecto>-viz/analysis        (donde deja la salida; también local)
  --sample <nombre>   (subcarpeta de la salida; por defecto `<desde>_<hasta>`, los meses del rango)
  --provider binance --market spot --asset BTCUSDT
  --from YYYY-MM --to YYYY-MM   (meses, ambos incluidos; por defecto todo el histórico de L2)
  --readers 8      (θ-mes leídos a la vez, uno por lector)
  Sin argumentos, con OPS_RESULTS_URI, deduce el proyecto y usa los cuatro de arriba.

Faltantes: un `(θ, mes)` del rango sin `events.parquet`, o cuyos archivos no se pueden leer o no
cuadran (nulos, tiempos invertidos, claves que no crecen, `silence_us` distinto de 10 000 000 en
`path.parquet`), es un faltante y no deja ninguna fila. Si `events.parquet` existe pero falta
`summaries.parquet` o `path.parquet`, el mes se lee igual y todos sus eventos cuentan en
`net_null`; la ficha lo anota en `net_missing_inputs`. Dos corridas por tramos de meses se pueden
sumar: las llaves (semana, tramo) no dependen del archivo.

No pisa: si el destino ya tiene `meta.json`, sale con 2 antes de leer. Con `ops-script`, la cuenta
solo crea objetos bajo `analysis/` de viz: tampoco podría pisar.

No importa ninguna capa: una importación cambiaría `uv.lock`. Lee cada archivo por su ruta
completa (un listado de cada raíz y una apertura por archivo), nunca un dataset sobre un prefijo,
que pide un objeto sin barra y la condición IAM por prefijo de `ops-script` lo niega con 403
(runbook de operación de L3, «La trampa del 403 por prefijo»).

Memoria: `summaries` y `path` tienen las mismas filas y los mismos row groups que `events` (contrato
de datos), pero el script no lo supone: avanza por cada uno con un cursor y une por clave, así que
un lector tiene a lo sumo unos pocos row groups de columnas angostas. Un archivo deja solo sus
conteos (unas cuantas semanas y tramos); el hilo principal los suma por θ y, al cerrarlo, los pasa a
columnas Arrow. Lo que sobrevive hasta escribir es la salida misma.

Salida: una línea por θ en cuanto lo cierra (el job vence a los 3.600 s: si no alcanza, se lanza
por tramos con `--from` y `--to` y queda lo impreso), las rutas escritas y, como última línea,
`duration census: thetas=… archivos=… faltantes=… eventos=… pared_s=…`. `thetas` son los θ con al
menos un archivo leído; `archivos`, los leídos; `faltantes`, los `(θ, mes)` sin `events.parquet` o
ilegibles.

Códigos: 0 si leyó al menos un `(θ, mes)` completo; 1 si ninguno, si no se puede listar o leer el
catálogo, o si no puede escribir; 2 por uso (incluido un destino que ya tiene `meta.json`).
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

KEY = "confirm_agg_trade_id"
EVENT_COLUMNS = (
    "reference_time",
    "confirm_time",
    "extreme_time",
    KEY,
    "extreme_agg_trade_id",
)
SUMMARY_COLUMNS = ("c_duration", "os_duration")
PATH_COLUMNS = ("c_idle_fraction", "os_idle_fraction")
# El silencio de L3 (`silence_us` de `path.parquet`) y de la vista `derived`, en µs.
SILENCE_US = 10_000_000
DAY_US = 86_400_000_000
# El 1970-01-01 fue jueves: con `day` los días desde la época, `(day + 3) % 7` es 0 en lunes.
EPOCH_MONDAY_SHIFT = 3
# Los bordes inferiores de los tramos 1 a 29, en segundos; el tramo 0 es lo que queda por debajo.
# Los mismos de `l2_event_census.py`: una prueba exige que las dos listas sean iguales.
EDGES_S = [
    "0.001",
    "0.01",
    "0.1",
    "1",
    "2",
    "5",
    "10",
    "20",
    "30",
    "60",
    "120",
    "180",
    "300",
    "600",
    "900",
    "1800",
    "3600",
    "7200",
    "14400",
    "28800",
    "43200",
    "86400",
    "172800",
    "259200",
    "604800",
    "1209600",
    "2592000",
    "5184000",
    "7776000",
]
EDGES_US = tuple(int(Decimal(edge) * 1_000_000) for edge in EDGES_S)
BINS = len(EDGES_US) + 1
NET_NULL_BIN = -1
FILE = re.compile(
    r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/(events|summaries|path)\.parquet$"
)
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")
SAMPLE = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+$")
# La suma de un row group, exacta; int64 podría desbordar.
SUM_TYPE = pa.decimal128(38, 0)
SCHEMAS = {
    "weekly_net": pa.schema(
        [
            ("theta", pa.string()),
            ("week", pa.date32()),
            ("duration_bin", pa.int16()),
            ("net_bin", pa.int16()),
            ("events", pa.int64()),
            ("duration_sum_us", pa.int64()),
            ("net_duration_sum_us", pa.int64()),
        ]
    ),
    "weekly_phase": pa.schema(
        [
            ("theta", pa.string()),
            ("week", pa.date32()),
            ("phase", pa.string()),
            ("span_bin", pa.int16()),
            ("events", pa.int64()),
            ("span_sum_us", pa.int64()),
        ]
    ),
    "files": pa.schema(
        [
            ("theta", pa.string()),
            ("year", pa.int32()),
            ("month", pa.int32()),
            ("events", pa.int64()),
            ("no_os", pa.int64()),
            ("net_null", pa.int64()),
            ("touched", pa.int64()),
            ("discount_sum_us", pa.int64()),
        ]
    ),
}


class InputError(Exception):
    """No se pudo listar o leer una raíz o el catálogo, o escribir la salida: sale con código 1."""


@dataclass
class Counts:
    """Los conteos de un archivo o de un θ.

    `net`: `{(lunes en días desde la época, tramo de duración, tramo neto): [events, Σ duration,
    Σ net_duration]}`.
    `phase`: `{(lunes, fase, tramo): [events, Σ span]}`, con la fase `c` u `os`.
    """

    events: int = 0
    no_os: int = 0
    net_null: int = 0
    touched: int = 0
    discount_sum: int = 0
    net: dict[tuple[int, int, int], list[int]] = field(default_factory=dict)
    phase: dict[tuple[int, str, int], list[int]] = field(default_factory=dict)

    def merge(self, other: Counts) -> None:
        self.events += other.events
        self.no_os += other.no_os
        self.net_null += other.net_null
        self.touched += other.touched
        self.discount_sum += other.discount_sum
        for key, values in other.net.items():
            cell = self.net.setdefault(key, [0, 0, 0])
            for i, value in enumerate(values):
                cell[i] += value
        for key, values in other.phase.items():
            cell = self.phase.setdefault(key, [0, 0])
            for i, value in enumerate(values):
                cell[i] += value

    def duration_total(self) -> int:
        return sum(cell[1] for cell in self.net.values())


@dataclass
class FileResult:
    """Lo que deja un `(θ, mes)`: sus conteos y las entradas de `net_duration` que no tenía."""

    counts: Counts
    absent: list[str]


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


def listing(
    files: list[str], thetas: set[str], names: set[str]
) -> dict[tuple[str, str, str], str]:
    """`{(θ, YYYY-MM, archivo): ruta}` de los archivos `names` de los θ dados, entre los `files`."""
    found = {}
    for path in files:
        match = FILE.search(path)
        if match and match[1] in thetas and match[4] in names:
            found[match[1], f"{match[2]}-{match[3]}", match[4]] = path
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


def duration_bin(duration: pa.ChunkedArray) -> pa.ChunkedArray:
    """El índice del tramo de cada duración (µs): cuántos bordes inferiores alcanza o supera.

    Una duración nula da un tramo nulo.
    """
    index = pc.cast(pc.greater_equal(duration, EDGES_US[0]), pa.int16())
    for edge in EDGES_US[1:]:
        index = pc.add(index, pc.cast(pc.greater_equal(duration, edge), pa.int16()))
    return index


def week_start(confirm: pa.ChunkedArray) -> pa.ChunkedArray:
    """El lunes de la semana de cada `confirm_time`, en días desde la época."""
    day = pc.divide(confirm, DAY_US)  # entero con tiempos positivos: es el piso
    shifted = pc.add(day, EPOCH_MONDAY_SHIFT)
    since_monday = pc.subtract(shifted, pc.multiply(pc.divide(shifted, 7), 7))
    return pc.subtract(day, since_monday)


def as_sum(values: pa.ChunkedArray) -> pa.ChunkedArray:
    return pc.cast(values, SUM_TYPE)


def lookup(
    keys: pa.ChunkedArray, side: pa.Table | None, names: tuple[str, ...]
) -> tuple[pa.ChunkedArray, list[pa.ChunkedArray]]:
    """Por cada clave de `keys`, si hay fila en `side` y el valor de cada columna de `names`.

    Sin fila, o con `side` ausente, el valor es nulo. Se distingue «sin fila» de «fila con valor
    nulo» por el primer resultado.
    """
    if side is None or not len(side):
        nulls = pa.chunked_array([pa.nulls(len(keys), pa.int64())])
        return pc.is_valid(nulls), [nulls for _ in names]
    index = pc.index_in(keys, value_set=side[KEY].combine_chunks())
    return pc.is_valid(index), [pc.take(side[name], index) for name in names]


def net_duration(
    events: pa.Table, summaries: pa.Table | None, path: pa.Table | None
) -> pa.ChunkedArray:
    """La `net_duration` de cada evento (µs, entera, redondeada); nula sin fila de `summaries` o `path`."""
    keys = events[KEY]
    reference, confirm, extreme = (
        events[n] for n in ("reference_time", "confirm_time", "extreme_time")
    )
    has_summary, (c_duration, os_duration) = lookup(keys, summaries, SUMMARY_COLUMNS)
    has_path, (c_idle, os_idle) = lookup(keys, path, PATH_COLUMNS)

    def number(values: pa.ChunkedArray) -> pa.ChunkedArray:
        return pc.cast(values, pa.float64())

    def idle(fraction: pa.ChunkedArray, duration: pa.ChunkedArray) -> pa.ChunkedArray:
        return pc.fill_null(pc.multiply(number(fraction), number(duration)), 0.0)

    def gap(width: pa.ChunkedArray) -> pa.ChunkedArray:
        # Un hueco cuenta si es estrictamente mayor que el silencio; nulo cuenta 0.
        return pc.fill_null(
            pc.if_else(pc.greater(width, SILENCE_US), number(width), 0.0), 0.0
        )

    first_gap = pc.subtract(pc.subtract(confirm, c_duration), reference)
    last_gap = pc.subtract(pc.subtract(extreme, os_duration), confirm)
    net = pc.subtract(
        pc.subtract(
            pc.subtract(
                pc.subtract(
                    number(pc.subtract(extreme, reference)), idle(c_idle, c_duration)
                ),
                idle(os_idle, os_duration),
            ),
            gap(first_gap),
        ),
        gap(last_gap),
    )
    net = pc.round(net, ndigits=0, round_mode="half_towards_infinity")
    net = pc.if_else(pc.and_(has_summary, has_path), net, pa.scalar(None, pa.float64()))
    return pc.cast(net, pa.int64())


def count_group(
    events: pa.Table, summaries: pa.Table | None, path: pa.Table | None
) -> Counts:
    """Los conteos de un row group de `events` y de las filas de `summaries` y `path` que le tocan."""
    if any(events[name].null_count for name in EVENT_COLUMNS):
        raise ValueError("nulos")
    result = Counts(events=len(events))
    if not len(events):
        return result
    reference, confirm, extreme = (
        events[n] for n in ("reference_time", "confirm_time", "extreme_time")
    )
    duration = pc.subtract(extreme, reference)
    c_span = pc.subtract(confirm, reference)
    os_span = pc.subtract(extreme, confirm)
    if (
        pc.min(c_span).as_py() < 0
        or pc.min(os_span).as_py() < 0
        or pc.min(confirm).as_py() < 0
    ):
        raise ValueError(
            "confirmación antes de la referencia, extremo antes de la confirmación o confirm_time negativo"
        )
    no_os = pc.equal(events["extreme_agg_trade_id"], events[KEY])
    result.no_os = pc.sum(pc.cast(no_os, pa.int64())).as_py() or 0
    week = week_start(confirm)
    net = net_duration(events, summaries, path)
    discount = pc.subtract(duration, net)  # nulo si `net_duration` es nula
    result.net_null = net.null_count
    result.touched = pc.sum(pc.cast(pc.greater(discount, 0), pa.int64())).as_py() or 0
    result.discount_sum = int(pc.sum(as_sum(discount)).as_py() or 0)

    nets = (
        pa.table(
            {
                "week": week,
                "duration_bin": duration_bin(duration),
                "net_bin": pc.fill_null(duration_bin(net), NET_NULL_BIN),
                "duration": as_sum(duration),
                "net": as_sum(net),
            }
        )
        .group_by(["week", "duration_bin", "net_bin"])
        .aggregate([("duration", "count"), ("duration", "sum"), ("net", "sum")])
    )
    for row in zip(
        nets["week"].to_pylist(),
        nets["duration_bin"].to_pylist(),
        nets["net_bin"].to_pylist(),
        nets["duration_count"].to_pylist(),
        nets["duration_sum"].to_pylist(),
        nets["net_sum"].to_pylist(),
        strict=True,
    ):
        result.net[row[:3]] = [row[3], int(row[4]), int(row[5] or 0)]

    for name, span, rows in (
        ("c", c_span, None),
        ("os", os_span, pc.invert(no_os)),
    ):
        frame = pa.table(
            {"week": week, "bin": duration_bin(span), "span": as_sum(span)}
        )
        if rows is not None:
            frame = frame.filter(rows)
        if not len(frame):
            continue
        phases = frame.group_by(["week", "bin"]).aggregate(
            [("span", "count"), ("span", "sum")]
        )
        for week_day, index, count, total in zip(
            phases["week"].to_pylist(),
            phases["bin"].to_pylist(),
            phases["span_count"].to_pylist(),
            phases["span_sum"].to_pylist(),
            strict=True,
        ):
            result.phase[week_day, name, index] = [count, int(total)]
    return result


class Side:
    """Un cursor sobre `summaries` o `path`: entrega las filas de un rango de claves, sin soltar de más.

    Las claves de cada archivo crecen (contrato de datos). El cursor lee row groups hasta cubrir el
    máximo pedido y retiene a lo sumo lo que sobra de uno. No supone que sus row groups coincidan
    con los de `events`: une por clave. Una clave que no crece es un error del archivo.
    """

    def __init__(self, handle, columns: tuple[str, ...]):
        self.file = pq.ParquetFile(handle)
        self.columns = [KEY, *columns]
        self.next = 0
        self.last: int | None = None
        self.buffer: pa.Table | None = None

    def silence_us(self) -> int | None:
        raw = (self.file.schema_arrow.metadata or {}).get(b"silence_us")
        return int(raw) if raw is not None else None

    def window(self, low: int, high: int) -> pa.Table:
        buffer = self.buffer
        if buffer is not None:
            buffer = buffer.filter(pc.greater_equal(buffer[KEY], low))
        while (
            buffer is None or not len(buffer) or pc.max(buffer[KEY]).as_py() < high
        ) and self.next < self.file.num_row_groups:
            group = self.file.read_row_group(self.next, columns=self.columns)
            self.next += 1
            if not len(group):
                continue
            first, last = pc.min(group[KEY]).as_py(), pc.max(group[KEY]).as_py()
            if (
                group[KEY].null_count
                or (self.last is not None and first <= self.last)
                or pc.count_distinct(group[KEY]).as_py() != len(group)
            ):
                raise ValueError(f"{KEY} nula, repetida o que no crece")
            self.last = last
            group = group.filter(pc.greater_equal(group[KEY], low))
            buffer = (
                group
                if buffer is None or not len(buffer)
                else pa.concat_tables([buffer, group])
            )
        self.buffer = buffer
        if buffer is None:
            return pa.table({n: pa.array([], pa.int64()) for n in self.columns})
        return buffer.filter(pc.less_equal(buffer[KEY], high))


def read_file(
    fs: pafs.FileSystem,
    l3_fs: pafs.FileSystem,
    events_path: str,
    summaries_path: str | None,
    path_path: str | None,
) -> FileResult:
    """Los conteos de un `(θ, mes)`: un row group de `events` a la vez y las filas que le tocan."""
    total = Counts()
    absent = [
        name
        for name, found in (("summaries", summaries_path), ("path", path_path))
        if found is None
    ]
    with ExitStack() as stack:
        file = pq.ParquetFile(stack.enter_context(fs.open_input_file(events_path)))
        sides: dict[str, Side | None] = {"summaries": None, "path": None}
        for name, side_path, columns in (
            ("summaries", summaries_path, SUMMARY_COLUMNS),
            ("path", path_path, PATH_COLUMNS),
        ):
            if side_path is not None:
                sides[name] = Side(
                    stack.enter_context(l3_fs.open_input_file(side_path)), columns
                )
        silence = sides["path"].silence_us() if sides["path"] else None
        if silence is not None and silence != SILENCE_US:
            raise ValueError(
                f"silence_us={silence} en path.parquet, se esperaba {SILENCE_US}"
            )
        previous: int | None = None
        for index in range(file.num_row_groups):
            events = file.read_row_group(index, columns=list(EVENT_COLUMNS))
            if len(events):
                keys = events[KEY]
                low, high = pc.min(keys).as_py(), pc.max(keys).as_py()
                if keys.null_count or (previous is not None and low <= previous):
                    raise ValueError(f"{KEY} nula o que no crece entre row groups")
                previous = high
                windows = {
                    name: side.window(low, high) if side else None
                    for name, side in sides.items()
                }
                total.merge(count_group(events, windows["summaries"], windows["path"]))
                del windows
            del events
    return FileResult(total, absent)


def collect(
    fs: pafs.FileSystem,
    l3_fs: pafs.FileSystem,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str, str], str],
    readers: int,
):
    """Genera `(θ, por archivo, faltantes, sin entradas, conteos)` de cada θ del catálogo al cerrarlo.

    `por archivo` es `{mes: Counts}` de los `(θ, mes)` leídos; `faltantes`, `[(mes, motivo)]` de los
    sin `events.parquet` o ilegibles; `sin entradas`, `[(mes, [archivos de L3 ausentes])]`. Un
    `(θ, mes)` por lector. Todos se piden de entrada y se consumen en orden de θ y mes: el hilo
    principal suma los conteos de cada archivo y suelta el futuro.
    """

    def source(theta: str, month: str, name: str) -> str | None:
        found = present.get((theta, month, name))
        return found.removeprefix("gs://") if found else None

    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        futures = {
            (theta, month): pool.submit(
                read_file,
                fs,
                l3_fs,
                source(theta, month, "events"),
                source(theta, month, "summaries"),
                source(theta, month, "path"),
            )
            for theta in catalog
            for month in months
            if (theta, month, "events") in present
        }
        for theta in catalog:
            counts, per_file, missing, partial = Counts(), {}, [], []
            for month in months:
                future = futures.pop((theta, month), None)
                if future is None:
                    missing.append((month, "sin events.parquet"))
                    continue
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - un archivo ilegible es un faltante
                    reason = f"{type(exc).__name__}: {exc}"
                    log(f"FALLO θ={theta} {month}: {reason}")
                    missing.append((month, reason))
                    continue
                per_file[month] = result.counts
                if result.absent:
                    partial.append((month, result.absent))
                counts.merge(result.counts)
                del result
            yield theta, per_file, missing, partial, counts
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def theta_tables(
    theta: str, counts: Counts, per_file: dict[str, Counts]
) -> dict[str, pa.Table]:
    """Las tres tablas de un θ, ordenadas por sus llaves, ya en columnas Arrow."""
    nets = sorted(counts.net)
    phases = sorted(counts.phase)
    months = sorted(per_file)
    columns = {
        "weekly_net": {
            "theta": [theta] * len(nets),
            "week": [k[0] for k in nets],
            "duration_bin": [k[1] for k in nets],
            "net_bin": [k[2] for k in nets],
            "events": [counts.net[k][0] for k in nets],
            "duration_sum_us": [counts.net[k][1] for k in nets],
            "net_duration_sum_us": [counts.net[k][2] for k in nets],
        },
        "weekly_phase": {
            "theta": [theta] * len(phases),
            "week": [k[0] for k in phases],
            "phase": [k[1] for k in phases],
            "span_bin": [k[2] for k in phases],
            "events": [counts.phase[k][0] for k in phases],
            "span_sum_us": [counts.phase[k][1] for k in phases],
        },
        "files": {
            "theta": [theta] * len(months),
            "year": [int(m[:4]) for m in months],
            "month": [int(m[5:]) for m in months],
            "events": [per_file[m].events for m in months],
            "no_os": [per_file[m].no_os for m in months],
            "net_null": [per_file[m].net_null for m in months],
            "touched": [per_file[m].touched for m in months],
            "discount_sum_us": [per_file[m].discount_sum for m in months],
        },
    }
    return {
        name: pa.Table.from_pydict(columns[name], schema=SCHEMAS[name])
        for name in SCHEMAS
    }


def total(table: pa.Table, column: str, where=None) -> int:
    """La suma exacta de una columna entera (con un filtro opcional), en un entero de Python."""
    if where is not None:
        table = table.filter(where)
    return sum(
        int(pc.sum(as_sum(chunk)).as_py() or 0) for chunk in table[column].chunks
    )


def table_totals(tables: dict[str, pa.Table]) -> dict[str, dict[str, int]]:
    """Filas y totales de cada tabla, para la ficha y para la igualdad entre ellas."""
    net, phase, files = (tables[n] for n in ("weekly_net", "weekly_phase", "files"))
    is_c = pc.equal(phase["phase"], "c")
    is_os = pc.equal(phase["phase"], "os")
    return {
        "weekly_net": {
            "rows": net.num_rows,
            "events": total(net, "events"),
            "net_null": total(net, "events", pc.equal(net["net_bin"], NET_NULL_BIN)),
            "duration_sum_us": total(net, "duration_sum_us"),
            "duration_sum_us_net_null": total(
                net, "duration_sum_us", pc.equal(net["net_bin"], NET_NULL_BIN)
            ),
            "net_duration_sum_us": total(net, "net_duration_sum_us"),
        },
        "weekly_phase": {
            "rows": phase.num_rows,
            "events_c": total(phase, "events", is_c),
            "events_os": total(phase, "events", is_os),
            "span_sum_us_c": total(phase, "span_sum_us", is_c),
            "span_sum_us_os": total(phase, "span_sum_us", is_os),
        },
        "files": {
            "rows": files.num_rows,
            "events": total(files, "events"),
            "no_os": total(files, "no_os"),
            "net_null": total(files, "net_null"),
            "touched": total(files, "touched"),
            "discount_sum_us": total(files, "discount_sum_us"),
        },
    }


def totals_add_up(events: int, totals: dict[str, dict[str, int]]) -> bool:
    """Las tres tablas suman lo mismo (lectura 1 de la card) y se reconcilian entre sí."""
    net, phase, files = totals["weekly_net"], totals["weekly_phase"], totals["files"]
    return (
        events == net["events"] == files["events"] == phase["events_c"]
        and phase["events_os"] == events - files["no_os"]
        and net["net_null"] == files["net_null"]
        and phase["span_sum_us_c"] + phase["span_sum_us_os"] == net["duration_sum_us"]
        # El descuento es Σ duration − Σ net_duration, solo sobre los eventos con `net_duration`.
        and net["duration_sum_us"]
        - net["duration_sum_us_net_null"]
        - net["net_duration_sum_us"]
        == files["discount_sum_us"]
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
        f"/asset={ns.asset}/duration-census/{sample}"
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


def run(parser: argparse.ArgumentParser, ns: argparse.Namespace) -> int:
    key = (ns.provider, ns.market, ns.asset)
    name_project = project()
    if (
        not (ns.catalog and ns.events_root and ns.l3_root and ns.analysis_root)
        and name_project is None
    ):
        parser.error(
            "sin --catalog, --events-root, --l3-root y --analysis-root y sin "
            "OPS_RESULTS_URI: no sé de qué proyecto es"
        )
    catalog_uri = ns.catalog or f"gs://{name_project}-manifest/l2/thetas.yaml"
    events_root = ns.events_root or f"gs://{name_project}-dc-events/l2"
    l3_root = ns.l3_root or f"gs://{name_project}-dc-descriptors/l3"
    analysis_root = ns.analysis_root or f"gs://{name_project}-viz/analysis"
    for option, value in (("--from", ns.from_month), ("--to", ns.to_month)):
        if value is not None and not MONTH.match(value):
            parser.error(f"{option} {value}: se esperaba YYYY-MM")
    if ns.from_month and ns.to_month and ns.from_month > ns.to_month:
        parser.error(f"--from {ns.from_month} es posterior a --to {ns.to_month}")
    if ns.readers < 1:
        parser.error("--readers debe ser al menos 1")
    if ns.sample is not None and not SAMPLE.match(ns.sample):
        parser.error(f"--sample {ns.sample}: solo letras, cifras, `.`, `_` y `-`")

    started = time.perf_counter()
    try:
        catalog = read_catalog(catalog_uri)
        event_files = list_files(series_root(events_root, key))
        l3_files = list_files(series_root(l3_root, key))
    except InputError as exc:
        log(f"FALLO {exc}")
        return 1
    present = listing(event_files, set(catalog), {"events"})
    present |= listing(l3_files, set(catalog), {"summaries", "path"})
    del event_files, l3_files
    seen = sorted({month for _, month, name in present if name == "events"})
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
    l3_fs, _ = open_fs(l3_root)
    log(
        f"inicio: catálogo={catalog_uri} l2={events_root} l3={l3_root} destino={dest} "
        f"θ={len(catalog)} meses={months[0]}..{months[-1]} readers={ns.readers}"
    )

    tables: dict[str, list[pa.Table]] = {name: [] for name in SCHEMAS}
    read_thetas: list[str] = []
    missing_files: list[dict[str, str]] = []
    net_missing_inputs: list[dict] = []
    files_read = events = 0
    for theta, per_file, missing, partial, counts in collect(
        fs, l3_fs, catalog, months, present, ns.readers
    ):
        log(
            f"θ={theta} archivos={len(per_file)} faltantes={len(missing)} "
            f"events={counts.events:,} no_os={counts.no_os:,} net_null={counts.net_null:,} "
            f"touched={counts.touched:,} duration_sum_us={counts.duration_total():,} "
            f"discount_sum_us={counts.discount_sum:,}"
        )
        for name, table in theta_tables(theta, counts, per_file).items():
            tables[name].append(table)
        missing_files += [
            {"theta": theta, "month": month, "reason": reason}
            for month, reason in missing
        ]
        net_missing_inputs += [
            {"theta": theta, "month": month, "missing": names}
            for month, names in partial
        ]
        if per_file:
            read_thetas.append(theta)
        files_read += len(per_file)
        events += counts.events
        del counts, per_file

    def summary() -> None:
        log(
            f"duration census: thetas={len(read_thetas)} archivos={files_read} "
            f"faltantes={len(missing_files)} eventos={events} "
            f"pared_s={time.perf_counter() - started:.1f}"
        )

    if not files_read:
        summary()
        return 1
    joined = {name: pa.concat_tables(parts) for name, parts in tables.items()}
    del tables
    totals = table_totals(joined)
    if not totals_add_up(events, totals):
        log(f"FALLO las tablas no suman lo mismo: filas leídas={events} {totals}")
        summary()
        return 1
    meta = {
        "script": "l3_duration_census.py",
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
        "duration_edges_s": [float(edge) for edge in EDGES_S],
        "duration_bins": BINS,
        "silence_us": SILENCE_US,
        "files_read": files_read,
        "events": events,
        "tables": totals,
        "net_missing_inputs": net_missing_inputs,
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
    parser.add_argument("--catalog")
    parser.add_argument("--events-root")
    parser.add_argument("--l3-root")
    parser.add_argument("--analysis-root")
    parser.add_argument("--sample")
    parser.add_argument("--provider", default="binance")
    parser.add_argument("--market", default="spot")
    parser.add_argument("--asset", default="BTCUSDT")
    parser.add_argument("--from", dest="from_month", metavar="YYYY-MM")
    parser.add_argument("--to", dest="to_month", metavar="YYYY-MM")
    parser.add_argument("--readers", type=int, default=8)
    return run(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
