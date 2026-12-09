"""Señales de la ventana útil de umbrales por θ y por día, sumables, sobre `events.parquet` de L2 (ITSC-438).

Para cada θ del catálogo y cada mes con `events.parquet`, lee **ocho** columnas (`reference_price`,
`confirm_price`, `extreme_price`, los tres `*_agg_trade_id`, `direction` y `confirm_time`), un row
group a la vez, y reduce cada archivo a una fila por día. Es la sonda de `l2_threshold_window.py`
(ITSC-435) con el día en lugar del mes y con estadísticos que se pueden sumar: la semana, o
cualquier otra ventana, se lee sumando días sin volver a correr. Es una medición: no lleva
veredicto ni regla de lectura.

Con R, C y E los precios de referencia, de confirmación y de extremo, d la dirección y θ el umbral
(las mismas medidas y fórmulas de `l2_threshold_window.py`):
  - `tmv`    = |E − R| / (R·θ)
  - `excess` = |C − R| / (R·θ) − 1
  - sin overshoot: `extreme_agg_trade_id` = `confirm_agg_trade_id`
  - `follow` = d·(C′ − C) / (C·θ), con C′ el precio de confirmación del evento siguiente del mismo θ.

El día de un evento es la fecha UTC de su `confirm_time`, no el mes del archivo: un evento se escribe
en el mes que lo cierra (ADR-L2-06), pero ese mes es el de `confirm_time` solo si el cierre y la
partición coinciden. Un par se cuenta en el día de su primer evento.

Pares. Las reglas de `l2_threshold_window.py`, sin cambio. Cada evento hace par con el siguiente. El
último de un mes hace par con el primero del mes calendario siguiente del mismo θ; sin ese mes
(falta, no se pudo leer o no tiene eventos) no hay par. Con `--to`, el mes siguiente a `--to` se lee
solo por su primer evento, para cerrar el par del último mes del rango; no emite fila. Un par solo
vale si `reference_agg_trade_id` del segundo es igual a `extreme_agg_trade_id` del primero: si no,
suma en `chain_breaks` del día del primero y no entra en `follow`.

Dos tablas Parquet y una ficha, en `<analysis-root>/l2/provider=<p>/market=<m>/asset=<a>/
threshold-window-daily/<sample>/`:
  - `daily.parquet`: una fila por (θ, día) con `events` mayor que cero: `theta`, `day`, `events`,
    `no_os`, `tmv_min`, `tmv_sum`, `excess_sum`, `excess_gt_10`, `excess_gt_25`, `excess_gt_50`,
    `excess_gt_100` (eventos con `excess` mayor que 0,10, 0,25, 0,50 y 1, contados en decimal
    exacto), `pairs`, `follow_sum`, `follow_sq_sum` (suma de `follow` al cuadrado), `follow_neg` y
    `chain_breaks`. Todas se suman entre días, salvo `tmv_min`, que se combina con el mínimo;
  - `files.parquet`: `theta`, `year`, `month` (los del archivo), `events`, `no_os`; una fila por
    archivo leído, también con cero eventos;
  - `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ, filas y totales
    de cada tabla y archivos faltantes. Se escribe de última: su presencia dice que la salida está
    completa.
Las dos tablas deben sumar lo mismo en `events` y `no_os` por θ; si no, el script no escribe la ficha
y sale con 1.

Args (todos opcionales):
  --catalog gs://<proyecto>-manifest/l2/thetas.yaml   (el catálogo único de θ; también local)
  --events-root gs://<proyecto>-dc-events/l2          (también una ruta local, disposición hive)
  --analysis-root gs://<proyecto>-viz/analysis        (donde deja la salida; también local)
  --sample <nombre>   (subcarpeta de la salida; por defecto `<desde>_<hasta>`, los meses del rango)
  --provider binance --market spot --asset BTCUSDT
  --from YYYY-MM --to YYYY-MM   (meses, ambos incluidos; por defecto todo el histórico)
  --readers 8      (archivos leídos a la vez, uno por lector)
  Sin argumentos, con OPS_RESULTS_URI, deduce el proyecto y usa los tres de arriba.

El histórico va de `--from` (o el primer mes con archivo) a `--to` (o el último). Un `(θ, mes)` de
ese rango sin `events.parquet`, o cuyo archivo no se puede leer, es un faltante.

No pisa: si el destino ya tiene `meta.json`, sale con 2 antes de leer. Con `ops-script`, la cuenta
solo crea objetos bajo `analysis/` de viz: tampoco podría pisar.

No importa ninguna capa: una importación cambiaría `uv.lock`. Lee cada archivo por su ruta
completa (un listado de la raíz y una apertura por archivo), nunca un dataset sobre un prefijo,
que pide un objeto sin barra y la condición IAM por prefijo de `ops-script` lo niega con 403
(runbook de operación de L3, «La trampa del 403 por prefijo»).

Memoria: un lector tiene a lo sumo un row group de ocho columnas, más una fila de cola del row group
anterior para el par que cruza row groups. De un archivo sobreviven solo sus acumulados por día y su
primer y último evento; el hilo principal arma con ellos el par entre meses, suma los días por θ y,
al cerrarlo, los pasa a columnas Arrow.

Salida: una línea por θ en cuanto lo cierra (el job vence a los 3.600 s: si no alcanza, se lanza por
tramos con `--from` y `--to` y queda lo impreso), las rutas escritas y, como última línea,
`window daily: thetas=… archivos=… faltantes=… eventos=… pared_s=…`. `thetas` son los θ con al menos
un archivo leído; `archivos`, los leídos; `faltantes`, los `(θ, mes)` sin archivo o ilegibles.

Códigos: 0 si leyó al menos un archivo; 1 si ninguno, si no se puede listar o leer el catálogo, o si
no puede escribir; 2 por uso (incluido un destino que ya tiene `meta.json`).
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
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

COLUMNS = (
    "reference_price",
    "confirm_price",
    "extreme_price",
    "reference_agg_trade_id",
    "confirm_agg_trade_id",
    "extreme_agg_trade_id",
    "direction",
    "confirm_time",
)
DAY_US = 86_400_000_000
# Los cortes de `excess` y el sufijo de su columna: 0,10 → `excess_gt_10`, 1 → `excess_gt_100`.
EXCESS_CUTS = (
    (Decimal("0.10"), "10"),
    (Decimal("0.25"), "25"),
    (Decimal("0.50"), "50"),
    (Decimal(1), "100"),
)
EXACT = pa.decimal256(19, 8)  # |C − R| y R, exactos
EXACT_FACTOR = pa.decimal256(20, 10)  # (1 + corte)·θ: θ de 8 cifras por un corte de 2
FILE = re.compile(r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/events\.parquet$")
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")
SAMPLE = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+$")
TAIL_COLUMNS = ("confirm_price", "direction", "extreme_agg_trade_id", "day")
SCHEMAS = {
    "daily": pa.schema(
        [
            ("theta", pa.string()),
            ("day", pa.date32()),
            ("events", pa.int64()),
            ("no_os", pa.int64()),
            ("tmv_min", pa.float64()),
            ("tmv_sum", pa.float64()),
            ("excess_sum", pa.float64()),
            *((f"excess_gt_{suffix}", pa.int64()) for _, suffix in EXCESS_CUTS),
            ("pairs", pa.int64()),
            ("follow_sum", pa.float64()),
            ("follow_sq_sum", pa.float64()),
            ("follow_neg", pa.int64()),
            ("chain_breaks", pa.int64()),
        ]
    ),
    "files": pa.schema(
        [
            ("theta", pa.string()),
            ("year", pa.int32()),
            ("month", pa.int32()),
            ("events", pa.int64()),
            ("no_os", pa.int64()),
        ]
    ),
}


class InputError(Exception):
    """No se pudo listar o leer una raíz o el catálogo, o escribir la salida: sale con código 1."""


@dataclass
class DayAcc:
    """Los acumulados de un día de un θ. Todo se suma; `tmv_min` se combina con el mínimo."""

    events: int = 0
    no_os: int = 0
    tmv_min: float = math.inf
    tmv_sum: float = 0.0
    excess_sum: float = 0.0
    excess_gt: list[int] = field(default_factory=lambda: [0] * len(EXCESS_CUTS))
    pairs: int = 0
    follow_sum: float = 0.0
    follow_sq_sum: float = 0.0
    follow_neg: int = 0
    chain_breaks: int = 0

    def merge(self, other: DayAcc) -> None:
        self.events += other.events
        self.no_os += other.no_os
        self.tmv_min = min(self.tmv_min, other.tmv_min)
        self.tmv_sum += other.tmv_sum
        self.excess_sum += other.excess_sum
        for i, value in enumerate(other.excess_gt):
            self.excess_gt[i] += value
        self.pairs += other.pairs
        self.follow_sum += other.follow_sum
        self.follow_sq_sum += other.follow_sq_sum
        self.follow_neg += other.follow_neg
        self.chain_breaks += other.chain_breaks


# Los acumulados de un archivo o de un θ: `{día en días desde la época: DayAcc}`.
Days = dict[int, DayAcc]


def cell(days: Days, day: int) -> DayAcc:
    if day not in days:
        days[day] = DayAcc()
    return days[day]


def merge_days(into: Days, other: Days) -> None:
    for day, acc in other.items():
        cell(into, day).merge(acc)


@dataclass
class FileResult:
    """Lo único que sobrevive a un archivo: sus acumulados por día y su primer y último evento."""

    days: Days = field(default_factory=dict)
    first: tuple[int, Decimal] | None = None  # (reference_agg_trade_id, confirm_price)
    # (confirm_price, direction, extreme_agg_trade_id, día)
    last: tuple[Decimal, int, int, int] | None = None

    def totals(self) -> tuple[int, int]:
        """`(events, no_os)` del archivo."""
        return (
            sum(acc.events for acc in self.days.values()),
            sum(acc.no_os for acc in self.days.values()),
        )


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


def month_name(number: int) -> str:
    return f"{number // 12:04d}-{number % 12 + 1:02d}"


def month_range(first: str | None, last: str | None) -> list[str]:
    """Los meses `YYYY-MM` de `first` a `last`, ambos incluidos; vacío si falta un extremo."""
    if first is None or last is None:
        return []
    return [month_name(n) for n in range(month_number(first), month_number(last) + 1)]


def as_float(values: pa.Array) -> pa.Array:
    """Precios (decimal) o enteros como float64."""
    return pc.cast(values, pa.float64())


def group_columns(table: pa.Table) -> dict[str, pa.Array]:
    """Las ocho columnas de un row group como arreglos planos, tras validarlas, más `day`.

    `day` es el día UTC de `confirm_time`, en días desde la época: el piso, porque el tiempo es
    positivo.
    """
    cols = {name: table[name].combine_chunks() for name in COLUMNS}
    for name, values in cols.items():
        if values.null_count:
            raise ValueError(f"{name} con nulos")
    if not len(cols["direction"]):
        return cols | {"day": pc.divide(cols["confirm_time"], DAY_US)}
    for name in ("reference_price", "confirm_price", "extreme_price"):
        if pc.min(cols[name]).as_py() <= 0:
            raise ValueError(f"{name} no positivo")
    if pc.min(cols["confirm_time"]).as_py() < 0:
        raise ValueError("confirm_time negativo")
    return cols | {"day": pc.divide(cols["confirm_time"], DAY_US)}


def count_events(days: Days, cols: dict[str, pa.Array], theta: Decimal) -> None:
    """Las medidas por evento de un row group, sumadas por día a `days`."""
    reference = as_float(cols["reference_price"])
    scale = pc.multiply(reference, float(theta))
    # La resta va en decimal, exacta; solo el cociente es de punto flotante.
    tmv = pc.divide(
        as_float(pc.abs(pc.subtract(cols["extreme_price"], cols["reference_price"]))),
        scale,
    )
    excess = pc.subtract(
        pc.divide(
            as_float(
                pc.abs(pc.subtract(cols["confirm_price"], cols["reference_price"]))
            ),
            scale,
        ),
        1.0,
    )
    measures = {
        "day": cols["day"],
        "no_os": pc.cast(
            pc.equal(cols["extreme_agg_trade_id"], cols["confirm_agg_trade_id"]),
            pa.int64(),
        ),
        "tmv": tmv,
        "excess": excess,
    }
    # Los conteos por corte son exactos, en decimal: `excess > cut` ⇔ |C − R| > (1 + cut)·R·θ.
    # En float, 1,1 − 1 > 0,1 cuenta un evento que está justo en el corte.
    moved = pc.cast(
        pc.abs(pc.subtract(cols["confirm_price"], cols["reference_price"])), EXACT
    )
    base = pc.cast(cols["reference_price"], EXACT)
    for i, (cut, _) in enumerate(EXCESS_CUTS):
        limit = pc.multiply(base, pa.scalar((1 + cut) * theta, EXACT_FACTOR))
        measures[f"gt{i}"] = pc.cast(pc.greater(moved, limit), pa.int64())
    grouped = (
        pa.table(measures)
        .group_by("day")
        .aggregate(
            [
                ("tmv", "count"),
                ("no_os", "sum"),
                ("tmv", "min"),
                ("tmv", "sum"),
                ("excess", "sum"),
                *((f"gt{i}", "sum") for i in range(len(EXCESS_CUTS))),
            ]
        )
    )
    names = (
        "day",
        "tmv_count",
        "no_os_sum",
        "tmv_min",
        "tmv_sum",
        "excess_sum",
        *(f"gt{i}_sum" for i in range(len(EXCESS_CUTS))),
    )
    rows = zip(*(grouped[name].to_pylist() for name in names), strict=True)
    for day, events, no_os, tmv_min, tmv_sum, excess_sum, *gts in rows:
        acc = cell(days, day)
        acc.events += events
        acc.no_os += no_os
        acc.tmv_min = min(acc.tmv_min, tmv_min)
        acc.tmv_sum += tmv_sum
        acc.excess_sum += excess_sum
        for i, value in enumerate(gts):
            acc.excess_gt[i] += value


def count_pairs(
    days: Days,
    cols: dict[str, pa.Array],
    tail: dict[str, pa.Array] | None,
    theta: Decimal,
) -> None:
    """Los pares (evento, siguiente) de un row group, con `tail` el último evento del anterior.

    Un par es `(prev, next)`: con cola, `prev` es la cola seguida de todos los eventos menos el
    último y `next` son todos; sin cola, `prev` son todos menos el último y `next` todos menos el
    primero. El par se cuenta en el día de `prev`.
    """
    n = len(cols["direction"])
    if tail is None:
        prev = {k: cols[k].slice(0, n - 1) for k in TAIL_COLUMNS}
        nxt = {k: cols[k].slice(1) for k in ("confirm_price", "reference_agg_trade_id")}
    else:
        prev = {
            k: pa.concat_arrays([tail[k], cols[k].slice(0, n - 1)])
            for k in TAIL_COLUMNS
        }
        nxt = {k: cols[k] for k in ("confirm_price", "reference_agg_trade_id")}
    if len(nxt["confirm_price"]) == 0:
        return
    valid = pc.equal(nxt["reference_agg_trade_id"], prev["extreme_agg_trade_id"])
    broken = (
        pa.table({"day": prev["day"], "broken": pc.cast(pc.invert(valid), pa.int64())})
        .group_by("day")
        .aggregate([("broken", "sum")])
    )
    for day, count in zip(
        broken["day"].to_pylist(), broken["broken_sum"].to_pylist(), strict=True
    ):
        if count:
            cell(days, day).chain_breaks += count
    keep = lambda values: pc.filter(values, valid)
    previous = keep(prev["confirm_price"])
    step = pc.subtract(keep(nxt["confirm_price"]), previous)
    follow = pc.divide(
        pc.multiply(as_float(keep(prev["direction"])), as_float(step)),
        pc.multiply(as_float(previous), float(theta)),
    )
    if len(follow) == 0:
        return
    grouped = (
        pa.table(
            {
                "day": keep(prev["day"]),
                "follow": follow,
                "square": pc.multiply(follow, follow),
                "neg": pc.cast(pc.less(follow, 0.0), pa.int64()),
            }
        )
        .group_by("day")
        .aggregate(
            [("follow", "count"), ("follow", "sum"), ("square", "sum"), ("neg", "sum")]
        )
    )
    for day, count, total, squares, negatives in zip(
        grouped["day"].to_pylist(),
        grouped["follow_count"].to_pylist(),
        grouped["follow_sum"].to_pylist(),
        grouped["square_sum"].to_pylist(),
        grouped["neg_sum"].to_pylist(),
        strict=True,
    ):
        acc = cell(days, day)
        acc.pairs += count
        acc.follow_sum += total
        acc.follow_sq_sum += squares
        acc.follow_neg += negatives


def last_row(cols: dict[str, pa.Array], n: int) -> dict[str, pa.Array]:
    """La cola del row group: su último evento, solo con las columnas que usa `count_pairs`.

    `take` copia; un `slice` seguiría apuntando a los buffers del row group entero y lo mantendría
    vivo mientras se lee el siguiente.
    """
    index = pa.array([n - 1])
    return {k: cols[k].take(index) for k in TAIL_COLUMNS}


def read_file(fs: pafs.FileSystem, path: str, theta: Decimal) -> FileResult:
    """Los acumulados por día de un archivo y su primer y último evento: un row group a la vez."""
    result = FileResult()
    tail = None
    with fs.open_input_file(path) as handle:
        file = pq.ParquetFile(handle)
        for index in range(file.num_row_groups):
            table = file.read_row_group(index, columns=list(COLUMNS))
            cols = group_columns(table)
            del table
            n = len(cols["direction"])
            if n == 0:
                continue
            if result.first is None:
                result.first = (
                    cols["reference_agg_trade_id"][0].as_py(),
                    cols["confirm_price"][0].as_py(),
                )
            count_events(result.days, cols, theta)
            count_pairs(result.days, cols, tail, theta)
            tail = last_row(cols, n)
            del cols
    if tail is not None:
        result.last = tuple(tail[k][0].as_py() for k in TAIL_COLUMNS)
    return result


def read_first(fs: pafs.FileSystem, path: str) -> tuple[int, Decimal] | None:
    """El primer evento de un archivo, `(reference_agg_trade_id, confirm_price)`, o None si no hay.

    Lee solo dos columnas y se detiene en el primer row group con filas.
    """
    names = ["reference_agg_trade_id", "confirm_price"]
    with fs.open_input_file(path) as handle:
        file = pq.ParquetFile(handle)
        for index in range(file.num_row_groups):
            table = file.read_row_group(index, columns=names)
            if table.num_rows:
                return tuple(table[name][0].as_py() for name in names)
    return None


def join_months(
    days: Days,
    last: tuple[Decimal, int, int, int],
    first: tuple[int, Decimal],
    theta: Decimal,
) -> None:
    """El par entre el último evento de un mes (`last`) y el primero del siguiente (`first`).

    Se cuenta en el día del último evento del mes.
    """
    confirm, direction, extreme_id, day = last
    reference_id, next_confirm = first
    acc = cell(days, day)
    if reference_id != extreme_id:
        acc.chain_breaks += 1
        return
    value = direction * float(next_confirm - confirm) / (float(confirm) * float(theta))
    acc.pairs += 1
    acc.follow_sum += value
    acc.follow_sq_sum += value * value
    acc.follow_neg += int(value < 0)


def collect(
    fs: pafs.FileSystem,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str], str],
    readers: int,
):
    """Genera `(θ, por archivo, faltantes, días)` de cada θ del catálogo al cerrarlo.

    `por archivo` es `{mes: (events, no_os)}` de los archivos leídos, `faltantes` la lista de meses
    sin archivo o ilegibles y `días` los acumulados `{día: DayAcc}` de todo el θ. Un archivo por
    lector. Todos se piden de entrada, en orden de θ (sus meses y su mes siguiente al rango), y se
    consumen en ese orden: el hilo principal suma los días de cada archivo en los del θ, suelta el
    resultado y guarda solo el último evento del mes anterior para armar el par con el siguiente.
    """
    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        # El pool es FIFO y el hilo principal consume por θ: se encola en ese mismo orden, los meses
        # de un θ y enseguida su mes siguiente, para que cada θ cierre en cuanto llega su turno.
        # El mes siguiente al rango, si existe, solo da su primer evento para el par del último mes.
        after = month_name(month_number(months[-1]) + 1) if months else None
        futures = {}
        for theta in catalog:
            for month in months:
                if (theta, month) in present:
                    futures[theta, month] = pool.submit(
                        read_file,
                        fs,
                        present[theta, month].removeprefix("gs://"),
                        Decimal(theta),
                    )
            if (theta, after) in present:
                futures[theta, after] = pool.submit(
                    read_first, fs, present[theta, after].removeprefix("gs://")
                )
        for theta in catalog:
            value = Decimal(theta)
            days: Days = {}
            per_file: dict[str, tuple[int, int]] = {}
            missing: list[str] = []
            held = None  # (mes, último evento) del mes anterior, a la espera de su par
            for month in months:
                future = futures.pop((theta, month), None)
                result = None
                if future is not None:
                    try:
                        result = future.result()
                    except Exception as exc:  # noqa: BLE001 - un archivo ilegible es un faltante
                        log(f"FALLO θ={theta} {month}: {type(exc).__name__}: {exc}")
                if result is None:
                    missing.append(month)
                    held = None
                    continue
                if (
                    held is not None
                    and result.first is not None
                    and month_number(held[0]) + 1 == month_number(month)
                ):
                    join_months(days, held[1], result.first, value)
                per_file[month] = result.totals()
                merge_days(days, result.days)
                held = (month, result.last) if result.last is not None else None
                del result
            following = futures.pop((theta, after), None)
            if held is not None and held[0] == months[-1] and following is not None:
                try:
                    first = following.result()
                except Exception as exc:  # noqa: BLE001 - sin su primer evento no hay par
                    log(
                        f"FALLO θ={theta} mes siguiente a {held[0]}: {type(exc).__name__}: {exc}"
                    )
                    first = None
                if first is not None:
                    join_months(days, held[1], first, value)
            yield theta, per_file, missing, days
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def theta_tables(
    theta: str, days: Days, per_file: dict[str, tuple[int, int]]
) -> dict[str, pa.Table]:
    """Las dos tablas de un θ, ordenadas por sus llaves, ya en columnas Arrow."""
    keys = sorted(day for day, acc in days.items() if acc.events > 0)
    accs = [days[day] for day in keys]
    months = sorted(per_file)
    daily = {
        "theta": [theta] * len(keys),
        "day": keys,
        "events": [a.events for a in accs],
        "no_os": [a.no_os for a in accs],
        "tmv_min": [a.tmv_min for a in accs],
        "tmv_sum": [a.tmv_sum for a in accs],
        "excess_sum": [a.excess_sum for a in accs],
        **{
            f"excess_gt_{suffix}": [a.excess_gt[i] for a in accs]
            for i, (_, suffix) in enumerate(EXCESS_CUTS)
        },
        "pairs": [a.pairs for a in accs],
        "follow_sum": [a.follow_sum for a in accs],
        "follow_sq_sum": [a.follow_sq_sum for a in accs],
        "follow_neg": [a.follow_neg for a in accs],
        "chain_breaks": [a.chain_breaks for a in accs],
    }
    files = {
        "theta": [theta] * len(months),
        "year": [int(m[:4]) for m in months],
        "month": [int(m[5:]) for m in months],
        "events": [per_file[m][0] for m in months],
        "no_os": [per_file[m][1] for m in months],
    }
    return {
        "daily": pa.Table.from_pydict(daily, schema=SCHEMAS["daily"]),
        "files": pa.Table.from_pydict(files, schema=SCHEMAS["files"]),
    }


def sums_by_theta(table: pa.Table) -> dict[str, tuple[int, int]]:
    """`{θ: (events, no_os)}` de una tabla, sin los θ en cero."""
    grouped = table.group_by("theta").aggregate([("events", "sum"), ("no_os", "sum")])
    sums = zip(
        grouped["theta"].to_pylist(),
        grouped["events_sum"].to_pylist(),
        grouped["no_os_sum"].to_pylist(),
        strict=True,
    )
    return {theta: (events, no_os) for theta, events, no_os in sums if events or no_os}


def table_totals(tables: dict[str, pa.Table]) -> dict[str, dict[str, int]]:
    """Filas y totales de cada tabla, para la ficha y para la igualdad entre ellas."""
    totals = {}
    for name, table in tables.items():
        entry = {
            "rows": table.num_rows,
            "events": pc.sum(table["events"]).as_py() or 0,
            "no_os": pc.sum(table["no_os"]).as_py() or 0,
        }
        if name == "daily":
            entry["pairs"] = pc.sum(table["pairs"]).as_py() or 0
            entry["chain_breaks"] = pc.sum(table["chain_breaks"]).as_py() or 0
        totals[name] = entry
    return totals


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
        f"{analysis_root.rstrip('/')}/l2/provider={ns.provider}/market={ns.market}"
        f"/asset={ns.asset}/threshold-window-daily/{sample}"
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
        not (ns.catalog and ns.events_root and ns.analysis_root)
        and name_project is None
    ):
        parser.error(
            "sin --catalog, --events-root y --analysis-root y sin OPS_RESULTS_URI: "
            "no sé de qué proyecto es"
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
    if ns.sample is not None and not SAMPLE.match(ns.sample):
        parser.error(f"--sample {ns.sample}: solo letras, cifras, `.`, `_` y `-`")

    started = time.perf_counter()
    try:
        catalog = read_catalog(catalog_uri)
        files = list_files(series_root(events_root, key))
    except InputError as exc:
        log(f"FALLO {exc}")
        return 1
    present = listing(files, set(catalog))
    del files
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
    log(
        f"inicio: catálogo={catalog_uri} l2={events_root} destino={dest} θ={len(catalog)} "
        f"meses={months[0]}..{months[-1]} readers={ns.readers}"
    )

    tables: dict[str, list[pa.Table]] = {name: [] for name in SCHEMAS}
    read_thetas: list[str] = []
    missing_files: list[dict[str, str]] = []
    files_read = events = 0
    for theta, per_file, missing, days in collect(
        fs, catalog, months, present, ns.readers
    ):
        by_theta = theta_tables(theta, days, per_file)
        totals = table_totals(by_theta)["daily"]
        log(
            f"θ={theta} archivos={len(per_file)} faltantes={len(missing)} "
            f"events={totals['events']:,} no_os={totals['no_os']:,} "
            f"pairs={totals['pairs']:,} chain_breaks={totals['chain_breaks']:,} "
            f"dias={totals['rows']:,}"
        )
        for name, table in by_theta.items():
            tables[name].append(table)
        missing_files += [{"theta": theta, "month": month} for month in missing]
        if per_file:
            read_thetas.append(theta)
        files_read += len(per_file)
        events += sum(count for count, _ in per_file.values())
        del days, by_theta

    def summary() -> None:
        log(
            f"window daily: thetas={len(read_thetas)} archivos={files_read} "
            f"faltantes={len(missing_files)} eventos={events} "
            f"pared_s={time.perf_counter() - started:.1f}"
        )

    if not files_read:
        summary()
        return 1
    joined = {name: pa.concat_tables(parts) for name, parts in tables.items()}
    del tables
    totals = table_totals(joined)
    if not (
        events == totals["daily"]["events"] == totals["files"]["events"]
        and totals["daily"]["no_os"] == totals["files"]["no_os"]
        and sums_by_theta(joined["daily"]) == sums_by_theta(joined["files"])
    ):
        log(f"FALLO las tablas no suman lo mismo: filas leídas={events} {totals}")
        summary()
        return 1
    meta = {
        "script": "l2_window_daily.py",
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
        "files_read": files_read,
        "events": events,
        "tables": totals,
        "missing_files": missing_files,
    }
    try:
        write_tables(dest, joined)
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
