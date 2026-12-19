"""Tabla ancha de eventos: una fila por evento con L2 y las cuatro familias de L3, por θ y año (ITSC-454).

Para cada θ del catálogo y cada mes del rango, une por posición los cinco archivos de la partición:
  - `events.parquet` de L2 (11 columnas);
  - `summaries.parquet`, `path.parquet`, `fit.parquet` y `spectrum.parquet` de L3 (17, 13, 9 y 30
    columnas de datos, sin repetir `theta` ni `confirm_agg_trade_id`).
Solo une y copia: no calcula ningún indicador, no convierte tipos, no redondea y no decide nada.
Nombres, tipos y nulos de cada columna son los del lago. Las 80 columnas se declaran en este archivo
con su tipo, tomadas de `docs/data-contracts.md` («Salida Parquet de L2» y «Salida Parquet de L3»);
una prueba compara la declaración con el contrato. Al final de cada fila van `file_year` (int16) y
`file_month` (int8), el año y el mes de la partición: 82 columnas en total.

La unión es por posición, y se verifica antes de copiar nada. Los cinco archivos de una partición
tienen el mismo esquema que declara el contrato (nombre, tipo y si admite nulos), los mismos row groups y las mismas filas; y en cada
row group, `theta` y `confirm_agg_trade_id` de cada familia igualan a los de `events`, fila por fila.
`confirm_agg_trade_id` crece estrictamente dentro del θ de principio a fin, también entre meses y
años. Una partición que no cumple no deja ninguna fila y queda como faltante, con su motivo.

Salida, en `<analysis-root>/l3/provider=<p>/market=<m>/asset=<a>/event-table/<sample>/`:
  - `theta=<θ>/year=<YYYY>/table.parquet`: las filas de las particiones de ese año, en orden de
    mes, con un row group de salida por row group de entrada y ZSTD. Solo se escribe si el año
    tiene al menos una fila. El año es el de la partición, no el de `confirm_time` (en L2 un evento
    se guarda en el mes que confirma el evento siguiente, ADR-L2-06);
  - `files.parquet`: una fila por partición leída, también con cero filas: `theta` (texto), `year`,
    `month`, `events` y `no_os` (filas con `extreme_agg_trade_id` = `confirm_agg_trade_id`);
  - `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ pedidos y leídos,
    las 82 columnas con su tipo, filas totales y por θ, tablas escritas con sus filas, faltantes con
    su motivo y segundos de pared. Se escribe de última: su presencia dice que la salida está
    completa.
Cruce interno: las filas de las tablas, la suma de `events` de `files.parquet` y las filas de la ficha
son el mismo número, también por θ. Si no cuadra, el script no escribe `files.parquet` ni la ficha y
sale con 1.

Args (todos opcionales):
  --catalog gs://<proyecto>-manifest/l2/thetas.yaml   (el catálogo único de θ; también local)
  --events-root gs://<proyecto>-dc-events/l2          (también una ruta local, disposición hive)
  --l3-root gs://<proyecto>-dc-descriptors/l3         (también una ruta local, disposición hive)
  --analysis-root gs://<proyecto>-viz/analysis        (donde deja la salida; también local)
  --sample <nombre>   (subcarpeta de la salida; por defecto `<desde>_<hasta>`, los meses del rango)
  --provider binance --market spot --asset BTCUSDT
  --from YYYY-MM --to YYYY-MM   (meses, ambos incluidos; por defecto todo el histórico de L2)
  --readers 8      (θ procesados a la vez, uno por lector; los meses de un θ van en orden)
  --min-theta <fracción>   (solo los θ del catálogo estrictamente mayores; 0 <= valor < 1; por
                       defecto todos)
  Sin los de ruta, con OPS_RESULTS_URI, deduce el proyecto y usa los cuatro de arriba.

Faltantes: un `(θ, mes)` del rango sin `events.parquet`, o con una familia ausente, ilegible, con
otro esquema o que no cumple la unión, es un faltante y no deja ninguna fila. El script sigue con
las demás particiones. Una excepción: si una lectura falla en la segunda pasada (la que copia) y la
partición ya escribió filas, no es un faltante, porque esas filas no se pueden retirar de la tabla; la
corrida sale con 1 con el motivo «falló a medias tras N filas escritas» y sin `meta.json`.

No pisa: si el destino ya tiene `meta.json`, sale con 2 antes de leer. Con `ops-script`, la cuenta
solo crea objetos bajo `analysis/` de viz: una corrida que falló no se reescribe, se relanza con
otro `--sample`.

No importa ninguna capa: una importación cambiaría `uv.lock`. Lee cada archivo por su ruta
completa (un listado de cada raíz y una apertura por archivo), nunca un dataset sobre un prefijo,
que pide un objeto sin barra y la condición IAM por prefijo de `ops-script` lo niega con 403
(runbook de operación de L3, «La trampa del 403 por prefijo»).

Memoria: un row group a la vez por θ. Cada partición se recorre dos veces: la primera lee solo
`theta` y `confirm_agg_trade_id` de los cinco archivos y verifica la unión (así una partición que
falla no deja filas a medias en la tabla); la segunda lee las columnas y las escribe. El pico no
crece con el mes ni con el año: un row group de cinco archivos y el escritor de un año.

Salida: una línea por θ en cuanto lo cierra (el job vence a los 3.600 s: si no alcanza, se lanza
por tramos con `--from` y `--to` y queda lo impreso), las rutas escritas y, como última línea,
`event table: thetas=… particiones=… faltantes=… filas=… pared_s=…`. `thetas` son los θ con al menos
una partición leída; `particiones`, las leídas; `faltantes`, los `(θ, mes)` sin `events.parquet` o
que no cumplen.

Códigos: 0 si leyó al menos una partición completa; 1 si ninguna, si no se puede listar o leer el
catálogo, si no puede escribir, si una partición falla a medias al copiar o si el cruce interno no cuadra; 2 por uso (incluido un destino que
ya tiene `meta.json`).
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
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

THETA = "theta"
KEY = "confirm_agg_trade_id"
EXTREME_KEY = "extreme_agg_trade_id"
EVENTS = "events"
L3_FAMILIES = ("summaries", "path", "fit", "spectrum")
FAMILIES = (EVENTS, *L3_FAMILIES)

PRICE = pa.decimal128(18, 8)
THETA_TYPE = pa.decimal128(9, 8)
I64 = pa.int64()
F64 = pa.float64()


def column(name: str, type_: pa.DataType, nullable: bool = False):
    return (name, type_, nullable)


def numbered(prefix: str, count: int, type_: pa.DataType, nullable: bool):
    return [column(f"{prefix}_{n}", type_, nullable) for n in range(1, count + 1)]


KEYS = [column(THETA, THETA_TYPE), column(KEY, I64)]

# Cada familia, con sus columnas en el orden del archivo y del contrato de datos
# (`docs/data-contracts.md`): nombre, tipo Arrow y si admite nulos.
FILE_COLUMNS: dict[str, list[tuple[str, pa.DataType, bool]]] = {
    EVENTS: [
        column("reference_price", PRICE),
        column("reference_time", I64),
        column("reference_agg_trade_id", I64),
        column("confirm_price", PRICE),
        column("confirm_time", I64),
        column(KEY, I64),
        column("extreme_price", PRICE),
        column("extreme_time", I64),
        column(EXTREME_KEY, I64),
        column("direction", pa.int8()),
        column(THETA, THETA_TYPE),
    ],
    "summaries": [
        *KEYS,
        column("c_ticks", I64),
        column("c_quantity_buy", PRICE),
        column("c_quantity_sell", PRICE),
        column("c_price_max", PRICE),
        column("c_price_min", PRICE),
        column("c_duration", I64),
        column("c_vwap", PRICE),
        column("os_ticks", I64),
        column("os_quantity_buy", PRICE),
        column("os_quantity_sell", PRICE),
        column("os_price_max", PRICE, True),
        column("os_price_min", PRICE, True),
        column("os_duration", I64, True),
        column("os_vwap", PRICE, True),
        column("confirm_instant_ticks", I64),
        column("confirm_instant_price_best", PRICE),
        column("confirm_instant_price_worst", PRICE),
    ],
    "path": [
        *KEYS,
        column("c_realized_var", F64),
        column("os_realized_var", F64, True),
        column("c_tortuosity", F64),
        column("os_tortuosity", F64, True),
        column("c_sign_autocorr", F64, True),
        column("os_sign_autocorr", F64, True),
        column("c_max_gap", I64),
        column("os_max_gap", I64, True),
        column("c_idle_fraction", F64, True),
        column("os_idle_fraction", F64, True),
        column("c_t25", F64, True),
        column("c_t50", F64, True),
        column("c_t75", F64, True),
    ],
    "fit": [  # el contrato ordena por medida y luego por fase: c_slope, os_slope, ev_slope, c_accel…
        *KEYS,
        *[
            column(f"{phase}_{measure}", F64, True)
            for measure in ("slope", "accel", "jump_share")
            for phase in ("c", "os", "ev")
        ],
    ],
    "spectrum": [
        *KEYS,
        *numbered("c_fourier_band", 7, F64, True),
        *numbered("os_fourier_band", 7, F64, True),
        *numbered("c_haar_level", 7, F64, True),
        *numbered("os_haar_level", 7, F64, True),
        column("c_energy_loc", F64, True),
        column("os_energy_loc", F64, True),
    ],
}
EXPECTED = {name: list(columns) for name, columns in FILE_COLUMNS.items()}
FILE_YEAR, FILE_MONTH = "file_year", "file_month"
# Las 82 columnas de salida: las 11 de events, los datos de cada familia (sin theta ni la clave) y la
# partición.
OUTPUT_COLUMNS = [
    *FILE_COLUMNS[EVENTS],
    *[
        c
        for name in L3_FAMILIES
        for c in FILE_COLUMNS[name]
        if c[0] not in (THETA, KEY)
    ],
    column(FILE_YEAR, pa.int16()),
    column(FILE_MONTH, pa.int8()),
]
OUTPUT_SCHEMA = pa.schema(
    [pa.field(n, t, nullable=nullable) for n, t, nullable in OUTPUT_COLUMNS]
)
DATA_COLUMNS = {
    name: [c[0] for c in FILE_COLUMNS[name] if c[0] not in (THETA, KEY)]
    for name in L3_FAMILIES
}
assert len(OUTPUT_COLUMNS) == 82 == len({c[0] for c in OUTPUT_COLUMNS})

FILE = re.compile(
    r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/"
    r"(events|summaries|path|fit|spectrum)\.parquet$"
)
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")
SAMPLE = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+$")
FILES_SCHEMA = pa.schema(
    [
        ("theta", pa.string()),
        ("year", pa.int32()),
        ("month", pa.int32()),
        ("events", pa.int64()),
        ("no_os", pa.int64()),
    ]
)


class InputError(Exception):
    """No se pudo listar o leer una raíz o el catálogo, o escribir la salida: sale con código 1."""


class PartitionError(Exception):
    """Una partición no cumple la unión: queda como faltante con este motivo."""


class WriteError(Exception):
    """No se pudo escribir una tabla: no es un faltante, es un fallo de la corrida (sale con 1)."""


class PartialPartitionError(Exception):
    """Una lectura falló en la segunda pasada, con filas de la partición ya escritas: sale con 1."""


@dataclass
class ThetaResult:
    """Lo que deja un θ: sus particiones leídas, sus faltantes y las filas que escribió por año."""

    files: list[tuple[int, int, int, int]] = field(default_factory=list)
    missing: list[tuple[str, str]] = field(default_factory=list)
    written: dict[int, int] = field(default_factory=dict)
    no_os: int = 0

    def events(self) -> int:
        return sum(f[2] for f in self.files)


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


def shape_text(shape: list[int]) -> str:
    return f"{len(shape)} row groups y {sum(shape)} filas"


def check_files(files: dict[str, pq.ParquetFile]) -> list[int]:
    """Esquema de cada archivo y mismos row groups y filas que `events`; devuelve las filas por row group."""
    for name, file in files.items():
        got = [(f.name, f.type, f.nullable) for f in file.schema_arrow]
        if got != EXPECTED[name]:
            raise PartitionError(
                f"{name}.parquet con otro esquema: "
                f"{[(n, str(t), 'nulo' if null else 'no nulo') for n, t, null in got]}"
            )
    shapes = {
        name: [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
        for name, file in files.items()
    }
    for name in L3_FAMILIES:
        if shapes[name] != shapes[EVENTS]:
            raise PartitionError(
                f"{name}.parquet no tiene los row groups de events.parquet: "
                f"{shape_text(shapes[name])} contra {shape_text(shapes[EVENTS])}"
            )
    return shapes[EVENTS]


def verify_keys(
    files: dict[str, pq.ParquetFile], shape: list[int], previous: int | None
) -> int | None:
    """La unión por posición: `theta` y la clave de cada familia igualan a las de `events`.

    Lee solo esas dos columnas, un row group a la vez. La clave de `events` crece estrictamente y
    arranca por encima de `previous`, la última del θ. Devuelve la última clave de la partición, o
    `previous` si no tiene filas.
    """
    for index, rows in enumerate(shape):
        if not rows:
            continue
        base = files[EVENTS].read_row_group(index, columns=[THETA, KEY])
        keys = base[KEY]
        if keys.null_count or base[THETA].null_count:
            raise PartitionError(
                f"theta o {KEY} nula en events.parquet (row group {index})"
            )
        first, last = keys[0].as_py(), keys[rows - 1].as_py()
        if previous is not None and first <= previous:
            raise PartitionError(
                f"{KEY} no crece: {first} en el row group {index} no supera {previous}"
            )
        if (
            rows > 1
            and not pc.all(pc.greater(keys.slice(1), keys.slice(0, rows - 1))).as_py()
        ):
            raise PartitionError(
                f"{KEY} no crece dentro del row group {index} de events.parquet"
            )
        previous = last
        for name in L3_FAMILIES:
            other = files[name].read_row_group(index, columns=[THETA, KEY])
            if not (other[KEY].equals(keys) and other[THETA].equals(base[THETA])):
                raise PartitionError(
                    f"{name}.parquet: theta o {KEY} distintas de las de events.parquet "
                    f"en el row group {index}"
                )
        del base, keys
    return previous


class YearWriter:
    """El escritor de `table.parquet` del año en curso de un θ: uno abierto a la vez."""

    def __init__(self, dest: str, theta: str):
        self.dest, self.theta = dest, theta
        self.year: int | None = None
        self.writer: pq.ParquetWriter | None = None
        self.stream = None
        self.rows: dict[int, int] = {}

    def write(self, year: int, table: pa.Table) -> None:
        if year != self.year:
            self.close()
            if year in self.rows:
                raise ValueError(f"el año {year} de θ={self.theta} ya se cerró")
            fs, path = open_fs(
                f"{self.dest}/theta={self.theta}/year={year:04d}/table.parquet"
            )
            if not self.dest.startswith("gs://"):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.stream = fs.open_output_stream(path)
            self.writer = pq.ParquetWriter(
                self.stream, OUTPUT_SCHEMA, compression="zstd"
            )
            self.year = year
            self.rows[year] = 0
        self.writer.write_table(table, row_group_size=len(table))
        self.rows[year] += len(table)

    def close(self) -> None:
        writer, stream = self.writer, self.stream
        self.writer = self.stream = self.year = None
        if writer is not None:
            writer.close()
        if stream is not None:
            stream.close()


def copy_partition(
    files: dict[str, pq.ParquetFile],
    shape: list[int],
    year: int,
    month: int,
    writer: YearWriter,
) -> int:
    """Copia la partición a la tabla de su año, un row group a la vez; devuelve las filas sin overshoot."""
    no_os = 0
    for index, rows in enumerate(shape):
        if not rows:
            continue
        events = files[EVENTS].read_row_group(index)
        arrays = [events[name] for name, _, _ in FILE_COLUMNS[EVENTS]]
        for name in L3_FAMILIES:
            data = files[name].read_row_group(index, columns=DATA_COLUMNS[name])
            arrays += [data[column_name] for column_name in DATA_COLUMNS[name]]
            del data
        arrays += [
            pa.repeat(pa.scalar(year, pa.int16()), rows),
            pa.repeat(pa.scalar(month, pa.int8()), rows),
        ]
        table = pa.Table.from_arrays(arrays, schema=OUTPUT_SCHEMA)
        no_os += pc.sum(
            pc.cast(pc.equal(events[EXTREME_KEY], events[KEY]), pa.int64())
        ).as_py()
        try:
            writer.write(year, table)
        except Exception as exc:
            raise WriteError(f"{type(exc).__name__}: {exc}") from exc
        del events, arrays, table
    return no_os


def build_theta(
    fs: pafs.FileSystem,
    l3_fs: pafs.FileSystem,
    dest: str,
    theta: str,
    months: list[str],
    present: dict[tuple[str, str, str], str],
) -> ThetaResult:
    """Todas las particiones de un θ, en orden de mes; una que falla es un faltante y no deja filas."""
    result = ThetaResult()
    writer = YearWriter(dest, theta)
    previous: int | None = None
    try:
        for month in months:
            paths = {name: present.get((theta, month, name)) for name in FAMILIES}
            if paths[EVENTS] is None:
                result.missing.append((month, "sin events.parquet"))
                continue
            absent = [f"{n}.parquet" for n in L3_FAMILIES if paths[n] is None]
            if absent:
                reason = f"falta {', '.join(absent)}"
                log(f"FALLO θ={theta} {month}: {reason}")
                result.missing.append((month, reason))
                continue
            year, number = int(month[:4]), int(month[5:])
            rows_before = sum(writer.rows.values())
            try:
                with ExitStack() as stack:
                    files = {}
                    for name, path in paths.items():
                        source = path.removeprefix("gs://")
                        files[name] = pq.ParquetFile(
                            stack.enter_context(
                                (fs if name == EVENTS else l3_fs).open_input_file(
                                    source
                                )
                            )
                        )
                    shape = check_files(files)
                    last = verify_keys(files, shape, previous)
                    no_os = copy_partition(files, shape, year, number, writer)
            except WriteError:
                raise
            except Exception as exc:  # una partición ilegible es un faltante
                written = sum(writer.rows.values()) - rows_before
                if written:
                    # La primera pasada ya verificó la partición: esto falló al copiar, con filas
                    # en la tabla que no se pueden retirar. No es un faltante.
                    raise PartialPartitionError(
                        f"θ={theta} {month}: falló a medias tras escribir {written:,} filas "
                        f"({type(exc).__name__}: {exc}); las tablas de este destino no sirven: "
                        "relanza con otro --sample"
                    ) from exc
                reason = (
                    str(exc)
                    if isinstance(exc, PartitionError)
                    else f"{type(exc).__name__}: {exc}"
                )
                log(f"FALLO θ={theta} {month}: {reason}")
                result.missing.append((month, reason))
                continue
            previous = last
            result.files.append((year, number, sum(shape), no_os))
            result.no_os += no_os
    finally:
        writer.close()
    result.written = dict(writer.rows)
    return result


def collect(
    fs: pafs.FileSystem,
    l3_fs: pafs.FileSystem,
    dest: str,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str, str], str],
    readers: int,
):
    """Genera `(θ, ThetaResult)` de cada θ del catálogo al cerrarlo; un θ por lector."""
    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        futures = {
            theta: pool.submit(build_theta, fs, l3_fs, dest, theta, months, present)
            for theta in catalog
        }
        for theta in catalog:
            yield theta, futures.pop(theta).result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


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
        f"/asset={ns.asset}/event-table/{sample}"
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


def files_table(results: dict[str, ThetaResult]) -> pa.Table:
    rows = [
        (theta, year, month, events, no_os)
        for theta, result in results.items()
        for year, month, events, no_os in result.files
    ]
    columns = list(zip(*rows, strict=True)) if rows else [()] * len(FILES_SCHEMA)
    return pa.Table.from_arrays(
        [pa.array(c, f.type) for c, f in zip(columns, FILES_SCHEMA, strict=True)],
        schema=FILES_SCHEMA,
    )


def mismatches(results: dict[str, ThetaResult], files: pa.Table) -> list[str]:
    """El cruce interno: filas de las tablas, `events` de `files.parquet` y filas de la ficha, por θ y en total."""
    problems = []
    in_files = {}
    for theta in results:
        mask = pc.equal(files["theta"], theta)
        in_files[theta] = pc.sum(files["events"].filter(mask)).as_py() or 0
    for theta, result in results.items():
        in_tables = sum(result.written.values())
        in_meta = result.events()
        if not in_tables == in_files[theta] == in_meta:
            problems.append(
                f"θ={theta}: tablas={in_tables} files.parquet={in_files[theta]} ficha={in_meta}"
            )
    return problems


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
    min_theta = parse_min_theta(parser, ns.min_theta)
    if ns.sample is not None and not SAMPLE.match(ns.sample):
        parser.error(f"--sample {ns.sample}: solo letras, cifras, `.`, `_` y `-`")

    started = time.perf_counter()
    try:
        catalog = read_catalog(catalog_uri)
        if min_theta is not None:
            catalog = [t for t in catalog if Decimal(t) > min_theta]
            if not catalog:
                log(
                    f"FALLO ningún θ del catálogo es mayor que --min-theta {ns.min_theta}"
                )
                return 1
        event_files = list_files(series_root(events_root, key))
        l3_files = list_files(series_root(l3_root, key))
    except InputError as exc:
        log(f"FALLO {exc}")
        return 1
    present = listing(event_files, set(catalog), {EVENTS})
    present |= listing(l3_files, set(catalog), set(L3_FAMILIES))
    del event_files, l3_files
    seen = sorted({month for _, month, name in present if name == EVENTS})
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

    results: dict[str, ThetaResult] = {}
    try:
        for theta, result in collect(
            fs, l3_fs, dest, catalog, months, present, ns.readers
        ):
            results[theta] = result
            log(
                f"θ={theta} particiones={len(result.files)} faltantes={len(result.missing)} "
                f"filas={result.events():,} no_os={result.no_os:,} "
                f"tablas={len(result.written)}"
            )
            for year in sorted(result.written):
                log(f"tabla en {dest}/theta={theta}/year={year:04d}/table.parquet")
    except PartialPartitionError as exc:
        log(f"FALLO {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - sin salida completa no hay ficha
        log(f"FALLO no se pudo escribir en {dest}: {type(exc).__name__}: {exc}")
        return 1

    partitions = sum(len(r.files) for r in results.values())
    rows = sum(r.events() for r in results.values())
    missing_files = [
        {"theta": theta, "month": month, "reason": reason}
        for theta, r in results.items()
        for month, reason in r.missing
    ]
    read_thetas = [theta for theta, r in results.items() if r.files]

    def summary() -> None:
        log(
            f"event table: thetas={len(read_thetas)} particiones={partitions} "
            f"faltantes={len(missing_files)} filas={rows} "
            f"pared_s={time.perf_counter() - started:.1f}"
        )

    if not partitions:
        summary()
        return 1
    files = files_table(results)
    problems = mismatches(results, files)
    if problems:
        for line in problems:
            log(f"FALLO {line}")
        log("FALLO las tablas, files.parquet y la ficha no suman lo mismo")
        summary()
        return 1
    meta = {
        "script": "l3_event_table.py",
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
        "min_theta": ns.min_theta if min_theta is not None else None,
        "columns": [{"name": n, "type": str(t)} for n, t, _ in OUTPUT_COLUMNS],
        "partitions_read": partitions,
        "rows": rows,
        "rows_by_theta": {theta: r.events() for theta, r in results.items()},
        "tables": [
            {"theta": theta, "year": year, "rows": count}
            for theta, r in results.items()
            for year, count in sorted(r.written.items())
        ],
        "missing_files": missing_files,
        "wall_s": round(time.perf_counter() - started, 1),
    }
    try:
        write_output(
            dest,
            "files.parquet",
            lambda stream: pq.write_table(files, stream),
        )
        log(f"tabla en {dest}/files.parquet")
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
    parser.add_argument("--min-theta", dest="min_theta", metavar="FRACCIÓN")
    return run(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
