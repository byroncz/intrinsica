"""Señales de la ventana útil de umbrales, por θ y por mes, sobre `events.parquet` de L2 (ITSC-435).

Para cada θ del catálogo y cada mes con `events.parquet`, lee **siete** columnas (`reference_price`,
`confirm_price`, `extreme_price`, los tres `*_agg_trade_id` y `direction`), un row group a la vez, y
reduce el mes a una fila. Es una medición: no lleva veredicto ni regla de lectura.

Con R, C y E los precios de referencia, de confirmación y de extremo, d la dirección y θ el umbral:
  - `tmv`    = |E − R| / (R·θ)
  - `excess` = |C − R| / (R·θ) − 1
  - sin overshoot: `extreme_agg_trade_id` = `confirm_agg_trade_id`
  - `follow` = d·(C′ − C) / (C·θ), con C′ el precio de confirmación del evento siguiente del mismo θ.

Una fila por (θ, mes): `events`, `no_os`, `tmv_min`, `tmv_mean`, `excess_mean`, `excess_gt_10`,
`excess_gt_25`, `excess_gt_50`, `excess_gt_100` (eventos con `excess` mayor que 0,10, 0,25, 0,50 y 1,
contados en decimal exacto),
`pairs`, `follow_mean`, `follow_se`, `follow_neg` y `chain_breaks`.

Pares. Cada evento hace par con el siguiente. El último de un mes hace par con el primero del mes
calendario siguiente del mismo θ, y el par se cuenta en el mes del primero; sin ese mes (falta, no se
pudo leer o no tiene eventos) no hay par. Con `--to`, el mes siguiente a `--to` se lee solo por su
primer evento, para cerrar el par del último mes del rango; no emite fila. Un par solo vale si
`reference_agg_trade_id` del segundo es igual a `extreme_agg_trade_id` del primero: si no, suma en
`chain_breaks` y no entra en `follow`. `pairs` cuenta solo los pares que valen. `follow_se` es la
desviación estándar muestral (n − 1) de `follow` sobre la raíz de `pairs`; vacía con menos de 2 pares.

Args (todos opcionales):
  --catalog gs://<proyecto>-manifest/l2/thetas.yaml   (el catálogo único de θ; también local)
  --events-root gs://<proyecto>-dc-events/l2          (también una ruta local, disposición hive)
  --provider binance --market spot --asset BTCUSDT
  --from YYYY-MM --to YYYY-MM   (meses, ambos incluidos; por defecto todo el histórico)
  --readers 8      (archivos leídos a la vez, uno por lector)
  --out <ruta o gs://…/archivo.csv>   (por defecto, `l2_threshold_window.csv` bajo OPS_RESULTS_URI
                                       o, en local, en el directorio actual; una ruta que termina
                                       en `/` es un directorio)
  Sin argumentos, con OPS_RESULTS_URI, deduce el proyecto y usa los dos de arriba.

El histórico va de `--from` (o el primer mes con archivo) a `--to` (o el último). Un `(θ, mes)` de
ese rango sin `events.parquet`, o cuyo archivo no se puede leer, es un faltante y no tiene fila.

No importa ninguna capa: una importación cambiaría `uv.lock`. Lee cada archivo por su ruta
completa (un listado de la raíz y una apertura por archivo), nunca un dataset sobre un prefijo,
que pide un objeto sin barra y la condición IAM por prefijo de `ops-script` lo niega con 403
(runbook de operación de L3, «La trampa del 403 por prefijo»).

Memoria: un lector tiene a lo sumo un row group de siete columnas, más una fila de cola del row group
anterior para el par que cruza row groups. Entre archivos sobreviven solo los acumulados del mes y
el primer y el último evento de cada archivo; el hilo principal arma con ellos el par entre meses.

Salida: una línea por (θ, mes) en cuanto lo cierra (el job vence a los 3.600 s: si no alcanza, se
lanza por tramos con `--from` y `--to` y queda lo impreso), la ruta del CSV y, como última línea,
`threshold window: thetas=… archivos=… faltantes=… eventos=… pared_s=…`. `thetas` son los θ con al
menos un archivo leído; `archivos`, los leídos; `faltantes`, los `(θ, mes)` sin archivo o ilegibles.

Códigos: 0 si leyó al menos un archivo; 1 si ninguno, o si no se puede listar o leer el catálogo;
2 por uso. Solo lee; lo único que escribe es el CSV de `--out`.
"""

import argparse
import csv
import io
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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
)
# Los cortes de `excess` y el sufijo de su columna: 0,10 → `excess_gt_10`, 1 → `excess_gt_100`.
EXCESS_CUTS = (
    (Decimal("0.10"), "10"),
    (Decimal("0.25"), "25"),
    (Decimal("0.50"), "50"),
    (Decimal(1), "100"),
)
EXACT = pa.decimal256(19, 8)  # |C − R| y R, exactos
EXACT_FACTOR = pa.decimal256(20, 10)  # (1 + corte)·θ: θ de 8 cifras por un corte de 2
CSV_NAME = "l2_threshold_window.csv"
CSV_HEADER = [
    "theta",
    "month",
    "events",
    "no_os",
    "tmv_min",
    "tmv_mean",
    "excess_mean",
    *(f"excess_gt_{suffix}" for _, suffix in EXCESS_CUTS),
    "pairs",
    "follow_mean",
    "follow_se",
    "follow_neg",
    "chain_breaks",
]
FILE = re.compile(r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/events\.parquet$")
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")


class InputError(Exception):
    """No se pudo listar o leer una raíz o el catálogo: sale con código 1."""


@dataclass
class Acc:
    """Los acumulados de un mes de un θ. `follow` se lleva como (n, media, M2) de Welford."""

    events: int = 0
    no_os: int = 0
    tmv_min: float = math.inf
    tmv_sum: float = 0.0
    excess_sum: float = 0.0
    excess_gt: list[int] = field(default_factory=lambda: [0] * len(EXCESS_CUTS))
    pairs: int = 0
    follow_mean: float = 0.0
    follow_m2: float = 0.0
    follow_neg: int = 0
    chain_breaks: int = 0

    def add_follow(self, n: int, mean: float, m2: float) -> None:
        """Suma `n` valores de `follow` con media `mean` y suma de cuadrados centrada `m2` (Chan)."""
        if n == 0:
            return
        total = self.pairs + n
        delta = mean - self.follow_mean
        self.follow_m2 += m2 + delta * delta * self.pairs * n / total
        self.follow_mean += delta * n / total
        self.pairs = total

    def merge(self, other: Acc) -> None:
        self.events += other.events
        self.no_os += other.no_os
        self.tmv_min = min(self.tmv_min, other.tmv_min)
        self.tmv_sum += other.tmv_sum
        self.excess_sum += other.excess_sum
        for i, value in enumerate(other.excess_gt):
            self.excess_gt[i] += value
        self.add_follow(other.pairs, other.follow_mean, other.follow_m2)
        self.follow_neg += other.follow_neg
        self.chain_breaks += other.chain_breaks


@dataclass
class FileResult:
    """Lo único que sobrevive a un archivo: sus acumulados y su primer y último evento."""

    acc: Acc
    first: tuple[int, Decimal] | None = None  # (reference_agg_trade_id, confirm_price)
    last: tuple[Decimal, int, int] | None = (
        None  # (confirm_price, direction, extreme_agg_trade_id)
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


def check_out(out: str) -> None:
    """Con `ops-script`, un `gs://` fuera de OPS_RESULTS_URI da 403 al final: falla ya."""
    results = os.environ.get("OPS_RESULTS_URI", "")
    if out.startswith("gs://") and results and not out.startswith(results):
        raise ValueError(
            f"--out {out} no está bajo {results}; el job solo crea objetos ahí"
        )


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
    """Las siete columnas de un row group como arreglos planos, tras validarlas."""
    cols = {name: table[name].combine_chunks() for name in COLUMNS}
    for name, values in cols.items():
        if values.null_count:
            raise ValueError(f"{name} con nulos")
    if not len(cols["direction"]):
        return cols
    for name in ("reference_price", "confirm_price", "extreme_price"):
        if pc.min(cols[name]).as_py() <= 0:
            raise ValueError(f"{name} no positivo")
    return cols


def count_events(acc: Acc, cols: dict[str, pa.Array], theta: Decimal) -> None:
    """Las medidas por evento de un row group, sumadas a `acc`."""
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
    acc.events += len(reference)
    acc.no_os += pc.sum(
        pc.equal(cols["extreme_agg_trade_id"], cols["confirm_agg_trade_id"])
    ).as_py()
    acc.tmv_min = min(acc.tmv_min, pc.min(tmv).as_py())
    acc.tmv_sum += pc.sum(tmv).as_py()
    acc.excess_sum += pc.sum(excess).as_py()
    # Los conteos por corte son exactos, en decimal: `excess > cut` ⇔ |C − R| > (1 + cut)·R·θ.
    # En float, 1,1 − 1 > 0,1 cuenta un evento que está justo en el corte.
    moved = pc.cast(
        pc.abs(pc.subtract(cols["confirm_price"], cols["reference_price"])), EXACT
    )
    base = pc.cast(cols["reference_price"], EXACT)
    for i, (cut, _) in enumerate(EXCESS_CUTS):
        limit = pc.multiply(base, pa.scalar((1 + cut) * theta, EXACT_FACTOR))
        acc.excess_gt[i] += pc.sum(pc.greater(moved, limit)).as_py() or 0


def count_pairs(
    acc: Acc,
    cols: dict[str, pa.Array],
    tail: dict[str, pa.Array] | None,
    theta: Decimal,
) -> None:
    """Los pares (evento, siguiente) de un row group, con `tail` el último evento del anterior.

    Un par es `(prev, next)`: con cola, `prev` es la cola seguida de todos los eventos menos el
    último y `next` son todos; sin cola, `prev` son todos menos el último y `next` todos menos el
    primero.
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
    acc.chain_breaks += len(valid) - pc.sum(valid).as_py()
    keep = lambda values: pc.filter(values, valid)
    previous = keep(prev["confirm_price"])
    step = pc.subtract(keep(nxt["confirm_price"]), previous)
    follow = pc.divide(
        pc.multiply(as_float(keep(prev["direction"])), as_float(step)),
        pc.multiply(as_float(previous), float(theta)),
    )
    n_valid = len(follow)
    if n_valid == 0:
        return
    mean = pc.mean(follow).as_py()
    m2 = (pc.variance(follow, ddof=0).as_py() or 0.0) * n_valid
    acc.add_follow(n_valid, mean, m2)
    acc.follow_neg += pc.sum(pc.less(follow, 0.0)).as_py()


TAIL_COLUMNS = ("confirm_price", "direction", "extreme_agg_trade_id")


def last_row(cols: dict[str, pa.Array], n: int) -> dict[str, pa.Array]:
    """La cola del row group: su último evento, solo con las tres columnas que usa `count_pairs`.

    `take` copia; un `slice` seguiría apuntando a los buffers del row group entero y lo mantendría
    vivo mientras se lee el siguiente.
    """
    index = pa.array([n - 1])
    return {k: cols[k].take(index) for k in TAIL_COLUMNS}


def read_file(fs: pafs.FileSystem, path: str, theta: Decimal) -> FileResult:
    """Los acumulados de un archivo y su primer y último evento: un row group a la vez."""
    result = FileResult(Acc())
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
            count_events(result.acc, cols, theta)
            count_pairs(result.acc, cols, tail, theta)
            tail = last_row(cols, n)
            del cols
    if tail is not None:
        result.last = (
            tail["confirm_price"][0].as_py(),
            tail["direction"][0].as_py(),
            tail["extreme_agg_trade_id"][0].as_py(),
        )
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
    acc: Acc, last: tuple[Decimal, int, int], first: tuple[int, Decimal], theta: Decimal
) -> None:
    """El par entre el último evento de un mes (`last`) y el primero del siguiente (`first`)."""
    confirm, direction, extreme_id = last
    reference_id, next_confirm = first
    if reference_id != extreme_id:
        acc.chain_breaks += 1
        return
    value = direction * float(next_confirm - confirm) / (float(confirm) * float(theta))
    acc.add_follow(1, value, 0.0)
    acc.follow_neg += value < 0


def collect(
    fs: pafs.FileSystem,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str], str],
    readers: int,
):
    """Genera `(θ, mes, acumulados)` de cada archivo leído, en cuanto cierra su mes.

    Genera `(θ, mes, None)` por cada mes faltante o ilegible. Un archivo por lector. Todos se piden
    de entrada, en orden de θ (sus meses y su mes siguiente al rango), y se consumen en ese orden: el hilo principal une el último evento de un mes
    con el primero del siguiente y suelta el futuro. El mes anterior queda abierto hasta saber si
    el siguiente le da un par.
    """
    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        # El pool es FIFO y el hilo principal consume por θ: se encola en ese mismo orden, los meses
        # de un θ y enseguida su mes siguiente, para que cada línea salga al cerrar su mes.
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
            held = None  # (mes, FileResult) del mes anterior, a la espera de su par
            for month in months:
                future = futures.pop((theta, month), None)
                result = None
                if future is not None:
                    try:
                        result = future.result()
                    except Exception as exc:  # noqa: BLE001 - un archivo ilegible es un faltante
                        log(f"FALLO θ={theta} {month}: {type(exc).__name__}: {exc}")
                if (
                    held is not None
                    and result is not None
                    and held[1].last is not None
                    and result.first is not None
                    and month_number(held[0]) + 1 == month_number(month)
                ):
                    join_months(held[1].acc, held[1].last, result.first, value)
                if held is not None:
                    yield theta, held[0], held[1].acc
                held = None
                if result is None:
                    yield theta, month, None
                    continue
                held = (month, result)  # su fila cierra al resolverse el mes siguiente
            if held is not None:
                first = None
                if future := futures.pop(
                    (theta, month_name(month_number(held[0]) + 1)), None
                ):
                    try:
                        first = future.result()
                    except Exception as exc:  # noqa: BLE001 - sin su primer evento no hay par
                        log(
                            f"FALLO θ={theta} mes siguiente a {held[0]}: {type(exc).__name__}: {exc}"
                        )
                if held[1].last is not None and first is not None:
                    join_months(held[1].acc, held[1].last, first, value)
                yield theta, held[0], held[1].acc
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def csv_row(theta: str, month: str, acc: Acc) -> dict:
    row = {"theta": theta, "month": month, "events": acc.events, "no_os": acc.no_os}
    row["tmv_min"] = acc.tmv_min if acc.events else ""
    row["tmv_mean"] = acc.tmv_sum / acc.events if acc.events else ""
    row["excess_mean"] = acc.excess_sum / acc.events if acc.events else ""
    for (_, suffix), count in zip(EXCESS_CUTS, acc.excess_gt, strict=True):
        row[f"excess_gt_{suffix}"] = count
    row["pairs"] = acc.pairs
    row["follow_mean"] = acc.follow_mean if acc.pairs else ""
    row["follow_se"] = (
        math.sqrt(acc.follow_m2 / (acc.pairs - 1) / acc.pairs) if acc.pairs > 1 else ""
    )
    row["follow_neg"] = acc.follow_neg
    row["chain_breaks"] = acc.chain_breaks
    return row


def line(row: dict) -> str:
    cells = (
        f"{name}={value:.6g}" if isinstance(value, float) else f"{name}={value}"
        for name, value in row.items()
        if name not in ("theta", "month")
    )
    return f"θ={row['theta']} {row['month']} " + " ".join(cells)


def write_csv(rows: list[dict], out: str) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_HEADER)
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode()
    if out.startswith("gs://"):
        fs, path = pafs.FileSystem.from_uri(out)
        with fs.open_output_stream(path) as stream:
            stream.write(data)
    else:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(data)


def run(parser: argparse.ArgumentParser, ns: argparse.Namespace) -> int:
    key = (ns.provider, ns.market, ns.asset)
    name_project = project()
    if not (ns.catalog and ns.events_root) and name_project is None:
        parser.error(
            "sin --catalog y --events-root y sin OPS_RESULTS_URI: no sé de qué proyecto es"
        )
    catalog_uri = ns.catalog or f"gs://{name_project}-manifest/l2/thetas.yaml"
    events_root = ns.events_root or f"gs://{name_project}-dc-events/l2"
    out = ns.out or f"{os.environ.get('OPS_RESULTS_URI', '')}{CSV_NAME}"
    if out.endswith("/"):
        out += CSV_NAME
    try:
        check_out(out)
    except ValueError as exc:
        parser.error(str(exc))
    for option, value in (("--from", ns.from_month), ("--to", ns.to_month)):
        if value is not None and not MONTH.match(value):
            parser.error(f"{option} {value}: se esperaba YYYY-MM")
    if ns.from_month and ns.to_month and ns.from_month > ns.to_month:
        parser.error(f"--from {ns.from_month} es posterior a --to {ns.to_month}")
    if ns.readers < 1:
        parser.error("--readers debe ser al menos 1")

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
    fs, _ = open_fs(events_root)
    log(
        f"inicio: catálogo={catalog_uri} l2={events_root} θ={len(catalog)} "
        f"meses={months[0] if months else '-'}..{months[-1] if months else '-'} "
        f"readers={ns.readers}"
    )

    rows, read_thetas = [], set()
    files_read = files_missing = events = 0
    for theta, month, acc in collect(fs, catalog, months, present, ns.readers):
        if acc is None:
            files_missing += 1
            continue
        row = csv_row(theta, month, acc)
        log(line(row))
        rows.append(row)
        read_thetas.add(theta)
        files_read += 1
        events += acc.events
    try:
        write_csv(rows, out)
        log(f"tabla en {out}")
    except Exception as exc:  # noqa: BLE001 - la sonda no falla por no poder guardar el CSV
        log(f"no se guardó la tabla en {out}: {type(exc).__name__}: {exc}")
    log(
        f"threshold window: thetas={len(read_thetas)} archivos={files_read} "
        f"faltantes={files_missing} eventos={events} "
        f"pared_s={time.perf_counter() - started:.1f}"
    )
    return 0 if files_read else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog")
    parser.add_argument("--events-root")
    parser.add_argument("--provider", default="binance")
    parser.add_argument("--market", default="spot")
    parser.add_argument("--asset", default="BTCUSDT")
    parser.add_argument("--from", dest="from_month", metavar="YYYY-MM")
    parser.add_argument("--to", dest="to_month", metavar="YYYY-MM")
    parser.add_argument("--readers", type=int, default=8)
    parser.add_argument("--out")
    return run(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
