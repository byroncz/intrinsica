"""Censo de los eventos de L2 por θ, hora, semana y duración, para el cierre exploratorio (ITSC-436).

Para cada θ del catálogo y cada mes con `events.parquet`, lee **cinco** columnas (`reference_time`,
`confirm_time`, `extreme_time`, `confirm_agg_trade_id` y `extreme_agg_trade_id`), un row group a la
vez, y cuenta. Solo cuenta y guarda: no dibuja ni analiza. De las tablas salen los gráficos.

Por evento:
  - duración = `extreme_time − reference_time`, en µs;
  - sin overshoot (`no_os`): `extreme_agg_trade_id` = `confirm_agg_trade_id`;
  - la hora y la semana salen de `confirm_time` en UTC, no del mes del archivo: un evento se escribe
    en el mes que lo cierra (ADR-L2-06), pero ese mes es el de `confirm_time` solo si el cierre y la
    partición coinciden. La semana empieza el lunes a las 00:00 UTC.

Tres tablas Parquet y una ficha, en `<analysis-root>/l2/provider=<p>/market=<m>/asset=<a>/
event-census/<sample>/`:
  - `hourly.parquet`: `theta`, `hour` (inicio de la hora, UTC), `events`, `no_os`;
  - `weekly_duration.parquet`: `theta`, `week` (fecha del lunes), `duration_bin` (índice 0..29),
    `has_os` (verdadero si el evento tiene overshoot), `events`, `duration_sum_us`;
  - `files.parquet`: `theta`, `year`, `month` (los del archivo), `events`, `no_os`;
  - `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ, bordes de los
    tramos, filas y totales de cada tabla y archivos faltantes. Se escribe de última: su presencia
    dice que la salida está completa.
`hourly` y `weekly_duration` solo traen filas con `events` mayor que cero. `files` trae una fila por
archivo leído, también con cero eventos. Las tres tablas deben sumar lo mismo; si no, el script no
escribe la ficha y sale con 1.

Los tramos de duración tienen estos bordes en segundos, con el borde inferior incluido: 0,001; 0,01;
0,1; 1; 2; 5; 10; 20; 30; 60; 120; 180; 300; 600; 900; 1 800; 3 600; 7 200; 14 400; 28 800; 43 200;
86 400; 172 800; 259 200; 604 800; 1 209 600; 2 592 000; 5 184 000; 7 776 000. Son 30 tramos: el 0 es
«menos de 1 ms» y el 29, «90 días o más». Una duración de 60 s exactos va al tramo que empieza en 60.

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
ese rango sin `events.parquet`, o cuyo archivo no se puede leer, es un faltante. Dos corridas por
tramos de meses se pueden sumar: las llaves (hora, semana) no dependen del archivo.

No pisa: si el destino ya tiene `meta.json`, sale con 2 antes de leer. Con `ops-script`, la cuenta
solo crea objetos bajo `analysis/` de viz: tampoco podría pisar.

No importa ninguna capa: una importación cambiaría `uv.lock`. Lee cada archivo por su ruta
completa (un listado de la raíz y una apertura por archivo), nunca un dataset sobre un prefijo,
que pide un objeto sin barra y la condición IAM por prefijo de `ops-script` lo niega con 403
(runbook de operación de L3, «La trampa del 403 por prefijo»).

Memoria: un lector tiene a lo sumo un row group de cinco columnas y sus agregados. Un archivo deja
solo sus conteos (a lo sumo unas cuantas horas y semanas); el hilo principal los suma por θ y, al
cerrarlo, los pasa a columnas Arrow. Lo que sobrevive hasta escribir es la salida misma.

Salida: una línea por θ en cuanto lo cierra (el job vence a los 3.600 s: si no alcanza, se lanza
por tramos con `--from` y `--to` y queda lo impreso), las rutas escritas y, como última línea,
`event census: thetas=… archivos=… faltantes=… eventos=… pared_s=…`. `thetas` son los θ con al menos
un archivo leído; `archivos`, los leídos; `faltantes`, los `(θ, mes)` sin archivo o ilegibles.

Códigos: 0 si leyó al menos un archivo; 1 si ninguno, si no se puede listar o leer el catálogo, o si
no puede escribir; 2 por uso (incluido un destino que ya tiene `meta.json`).
"""

import argparse
import json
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
    "reference_time",
    "confirm_time",
    "extreme_time",
    "confirm_agg_trade_id",
    "extreme_agg_trade_id",
)
HOUR_US = 3_600_000_000
DAY_US = 86_400_000_000
# El 1970-01-01 fue jueves: con `day` los días desde la época, `(day + 3) % 7` es 0 en lunes.
EPOCH_MONDAY_SHIFT = 3
# Los bordes inferiores de los tramos 1 a 29, en segundos; el tramo 0 es lo que queda por debajo.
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
FILE = re.compile(r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/events\.parquet$")
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")
SAMPLE = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+$")
DURATION_SUM = pa.decimal128(
    38, 0
)  # la suma de un row group, exacta; int64 podría desbordar
SCHEMAS = {
    "hourly": pa.schema(
        [
            ("theta", pa.string()),
            ("hour", pa.timestamp("us", tz="UTC")),
            ("events", pa.int64()),
            ("no_os", pa.int64()),
        ]
    ),
    "weekly_duration": pa.schema(
        [
            ("theta", pa.string()),
            ("week", pa.date32()),
            ("duration_bin", pa.int16()),
            ("has_os", pa.bool_()),
            ("events", pa.int64()),
            ("duration_sum_us", pa.int64()),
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
class Counts:
    """Los conteos de un archivo o de un θ.

    `hourly`: `{inicio de hora en µs: [events, no_os]}`.
    `weekly`: `{(lunes en días desde la época, tramo, has_os): [events, duration_sum_us]}`.
    """

    events: int = 0
    no_os: int = 0
    hourly: dict[int, list[int]] = field(default_factory=dict)
    weekly: dict[tuple[int, int, bool], list[int]] = field(default_factory=dict)

    def merge(self, other: Counts) -> None:
        self.events += other.events
        self.no_os += other.no_os
        for key, (a, b) in other.hourly.items():
            cell = self.hourly.setdefault(key, [0, 0])
            cell[0] += a
            cell[1] += b
        for key, (a, b) in other.weekly.items():
            cell = self.weekly.setdefault(key, [0, 0])
            cell[0] += a
            cell[1] += b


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


def duration_bin(duration: pa.ChunkedArray) -> pa.ChunkedArray:
    """El índice del tramo de cada duración (µs): cuántos bordes inferiores alcanza o supera."""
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


def count_group(table: pa.Table) -> Counts:
    """Los conteos de un row group de las cinco columnas."""
    if any(table[name].null_count for name in COLUMNS):
        raise ValueError("nulos")
    confirm = table["confirm_time"]
    duration = pc.subtract(table["extreme_time"], table["reference_time"])
    if len(table) and (pc.min(duration).as_py() < 0 or pc.min(confirm).as_py() < 0):
        raise ValueError("extremo antes de la referencia o confirm_time negativo")
    no_os = pc.equal(table["extreme_agg_trade_id"], table["confirm_agg_trade_id"])
    no_os_int = pc.cast(no_os, pa.int64())
    result = Counts(events=len(table), no_os=pc.sum(no_os_int).as_py() or 0)
    if not len(table):
        return result
    hourly = (
        pa.table(
            {
                "hour": pc.multiply(pc.divide(confirm, HOUR_US), HOUR_US),
                "no_os": no_os_int,
            }
        )
        .group_by("hour")
        .aggregate([("no_os", "count"), ("no_os", "sum")])
    )
    for hour, count, without in zip(
        hourly["hour"].to_pylist(),
        hourly["no_os_count"].to_pylist(),
        hourly["no_os_sum"].to_pylist(),
        strict=True,
    ):
        result.hourly[hour] = [count, without]
    weekly = (
        pa.table(
            {
                "week": week_start(confirm),
                "bin": duration_bin(duration),
                "has_os": pc.invert(no_os),
                "duration": pc.cast(duration, DURATION_SUM),
            }
        )
        .group_by(["week", "bin", "has_os"])
        .aggregate([("duration", "count"), ("duration", "sum")])
    )
    for week, index, has_os, count, total in zip(
        weekly["week"].to_pylist(),
        weekly["bin"].to_pylist(),
        weekly["has_os"].to_pylist(),
        weekly["duration_count"].to_pylist(),
        weekly["duration_sum"].to_pylist(),
        strict=True,
    ):
        result.weekly[week, index, has_os] = [count, int(total)]
    return result


def read_file(fs: pafs.FileSystem, path: str) -> Counts:
    """Los conteos de un archivo: cinco columnas, un row group a la vez."""
    total = Counts()
    with fs.open_input_file(path) as handle:
        file = pq.ParquetFile(handle)
        for index in range(file.num_row_groups):
            table = file.read_row_group(index, columns=list(COLUMNS))
            total.merge(count_group(table))
            del table
    return total


def collect(
    fs: pafs.FileSystem,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str], str],
    readers: int,
):
    """Genera `(θ, por archivo, faltantes, conteos)` de cada θ del catálogo al cerrarlo.

    `por archivo` es `{mes: (events, no_os)}` de los archivos leídos y `faltantes`, la lista de
    meses sin archivo o ilegibles. Un archivo por lector. Todos se piden de entrada y se consumen en
    orden de θ y mes: el hilo principal suma los conteos de cada archivo y suelta el futuro.
    """
    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        futures = {
            (theta, month): pool.submit(
                read_file, fs, present[theta, month].removeprefix("gs://")
            )
            for theta in catalog
            for month in months
            if (theta, month) in present
        }
        for theta in catalog:
            counts, per_file, missing = Counts(), {}, []
            for month in months:
                future = futures.pop((theta, month), None)
                if future is None:
                    missing.append(month)
                    continue
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001 - un archivo ilegible es un faltante
                    log(f"FALLO θ={theta} {month}: {type(exc).__name__}: {exc}")
                    missing.append(month)
                    continue
                per_file[month] = (result.events, result.no_os)
                counts.merge(result)
                del result
            yield theta, per_file, missing, counts
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def theta_tables(
    theta: str, counts: Counts, per_file: dict[str, tuple[int, int]]
) -> dict[str, pa.Table]:
    """Las tres tablas de un θ, ordenadas por sus llaves, ya en columnas Arrow."""
    hours = sorted(counts.hourly)
    weeks = sorted(counts.weekly)
    months = sorted(per_file)
    columns = {
        "hourly": {
            "theta": [theta] * len(hours),
            "hour": hours,
            "events": [counts.hourly[h][0] for h in hours],
            "no_os": [counts.hourly[h][1] for h in hours],
        },
        "weekly_duration": {
            "theta": [theta] * len(weeks),
            "week": [w[0] for w in weeks],
            "duration_bin": [w[1] for w in weeks],
            "has_os": [w[2] for w in weeks],
            "events": [counts.weekly[w][0] for w in weeks],
            "duration_sum_us": [counts.weekly[w][1] for w in weeks],
        },
        "files": {
            "theta": [theta] * len(months),
            "year": [int(m[:4]) for m in months],
            "month": [int(m[5:]) for m in months],
            "events": [per_file[m][0] for m in months],
            "no_os": [per_file[m][1] for m in months],
        },
    }
    return {
        name: pa.Table.from_pydict(columns[name], schema=SCHEMAS[name])
        for name in SCHEMAS
    }


def duration_total(counts: Counts) -> int:
    return sum(cell[1] for cell in counts.weekly.values())


def table_totals(tables: dict[str, pa.Table]) -> dict[str, dict[str, int]]:
    """Filas y totales de cada tabla, para la ficha y para la igualdad entre ellas."""
    totals = {}
    for name, table in tables.items():
        entry = {"rows": table.num_rows, "events": pc.sum(table["events"]).as_py() or 0}
        if name != "weekly_duration":
            entry["no_os"] = pc.sum(table["no_os"]).as_py() or 0
        else:
            entry["duration_sum_us"] = sum(
                int(pc.sum(pc.cast(chunk, DURATION_SUM)).as_py() or 0)
                for chunk in table["duration_sum_us"].chunks
            )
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
    base = (
        f"{analysis_root.rstrip('/')}/l2/provider={ns.provider}/market={ns.market}"
        f"/asset={ns.asset}/event-census/{sample}"
    )
    return base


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


def write_tables(dest: str, tables: dict[str, list[pa.Table]]) -> None:
    for name, parts in tables.items():
        table = pa.concat_tables(parts) if parts else SCHEMAS[name].empty_table()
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
    for theta, per_file, missing, counts in collect(
        fs, catalog, months, present, ns.readers
    ):
        log(
            f"θ={theta} archivos={len(per_file)} faltantes={len(missing)} "
            f"events={counts.events:,} no_os={counts.no_os:,} "
            f"duration_sum_us={duration_total(counts):,}"
        )
        for name, table in theta_tables(theta, counts, per_file).items():
            tables[name].append(table)
        missing_files += [{"theta": theta, "month": month} for month in missing]
        if per_file:
            read_thetas.append(theta)
        files_read += len(per_file)
        events += counts.events
        del counts

    def summary() -> None:
        log(
            f"event census: thetas={len(read_thetas)} archivos={files_read} "
            f"faltantes={len(missing_files)} eventos={events} "
            f"pared_s={time.perf_counter() - started:.1f}"
        )

    code = 0 if files_read else 1
    if files_read:
        totals = table_totals(
            {name: pa.concat_tables(parts) for name, parts in tables.items()}
        )
        if not (
            events
            == totals["hourly"]["events"]
            == totals["weekly_duration"]["events"]
            == totals["files"]["events"]
            and totals["hourly"]["no_os"] == totals["files"]["no_os"]
        ):
            log(f"FALLO las tablas no suman lo mismo: filas leídas={events} {totals}")
            summary()
            return 1
        meta = {
            "script": "l2_event_census.py",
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
            "files_read": files_read,
            "events": events,
            "tables": totals,
            "missing_files": missing_files,
        }
        try:
            write_tables(dest, tables)
            del tables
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
    return code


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
