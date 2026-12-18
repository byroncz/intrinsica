"""Censo de salir o entrar al final del overshoot, según lo que se conoce en la confirmación (ITSC-445).

Saber dónde termina el overshoot sirve para dos cosas: salir a tiempo (habiendo entrado en la
confirmación) o entrar ahí, contra el evento. Esta sonda describe, sin entrenar nada, si lo que se
conoce en la confirmación cambia el resultado de cada uso. Agrupa los eventos por tres datos
conocidos en la confirmación y guarda, por grupo, las sumas de los resultados. Solo cuenta y suma: no
ajusta, no predice y no dibuja. Lee solo `events.parquet` de L2: ni ticks ni L3.

Con R, C y E los precios de referencia, confirmación y extremo del evento, d su dirección y θ el
umbral; C′ y E′ la confirmación y el extremo del evento siguiente del mismo θ.

Variables de agrupación (lo que se conoce en la confirmación; tramo = número de bordes menores o
iguales que el valor, decidido en decimal exacto):
  - `excess` (var 1) = |C − R| / (R·θ) − 1. Bordes 0,001; 0,01; 0,02; 0,05; 0,1; 0,25; 0,5; 1:
    tramos 0 a 8.
  - `c_span` (var 2) = `confirm_time − reference_time`, en µs. Tramo 0 si vale exactamente 0; si
    no, 1 más el número de bordes menores o iguales, con los 29 bordes de `l2_event_census.py`:
    tramos 1 a 30.
  - `prev_osv` (var 3), el recorrido del overshoot del evento anterior del mismo θ. Tramo 0 si el
    anterior no tuvo overshoot (`extreme_agg_trade_id` = `confirm_agg_trade_id`); si lo tuvo, 1 más
    el tramo de `l3_overshoot_census.py` (los mismos 24 bordes): tramos 1 a 25. Tramo 26 si no hay
    evento anterior (el primero de la serie de un θ, o el primero tras un mes faltante).
  - `var` 0 es el total sin agrupar, con `bin` 0.

Resultados por evento, en veces umbral del precio de entrada:
  - `osv` = |E − C| / (R·θ), como en la vista `derived` (0 sin overshoot);
  - caso A, salir: `ga` = d·(E − C) / (C·θ) (entrar en C, salir en E) y `follow` = d·(C′ − C) /
    (C·θ) (salir en la confirmación siguiente);
  - caso B, entrar: `b1` = −d·(C′ − E) / (E·θ) (entrar en E contra el evento, salir en C′) y `b2` =
    −d·(E′ − E) / (E·θ) (salir en E′);
  - reglas con k = 0,5, 1 y 2: nivel P = C·(1 + d·k·θ). Se alcanza si d·(E − C) ≥ k·C·θ (decimal
    exacto). `a_k` = k si se alcanza; si no, `follow`. `b_k` = −d·(C′ − P) / (P·θ) si se alcanza; si
    no, no hay operación.
Las sumas van en `float64`. Los costos no existen aquí: se restan al leer, de las sumas y de los
conteos. Son resultados en el papel (precios de confirmación, sin corrimiento): no son una ventaja
operable.

Sin siguiente. El último evento de la serie de un θ cuenta en `events`, `no_os`, `osv` y `ga`, pero no
en `with_next` ni en nada que use C′ o E′. Por eso `a_k` y `b_k` (que el nivel alcanzado ya resuelve
sin C′ en el caso de `a_k`) se suman solo para eventos con siguiente: el promedio de `a_k` es
`a_k_sum / with_next` y el de `b_k`, `b_k_sum / fill_k`.

Tres archivos, en `<analysis-root>/l2/provider=<p>/market=<m>/asset=<a>/exit-entry-census/<sample>/`:
  - `groups.parquet`: una fila por (`theta`, `year`, `direction`, `var`, `bin`) con `events` mayor
    que cero. `year` es el año UTC de `confirm_time` (no el del archivo, ADR-L2-06) y `direction`,
    1 (subida) o −1 (bajada). Columnas: `events`, `no_os`, `with_next`; `<x>_sum` y `<x>_sq_sum` de
    `osv`, `ga`, `follow`, `b1` y `b2`; y por cada k (`k05`, `k1`, `k2`): `fill_<k>` (eventos con
    siguiente que alcanzan el nivel), `a_<k>_sum`, `a_<k>_sq_sum`, `b_<k>_sum` y `b_<k>_sq_sum`;
  - `files.parquet`: una fila por archivo de L2 leído, también con cero eventos: `theta`, `year`,
    `month` (los del archivo), `events`, `no_os` y `chain_pairs` (pares de eventos seguidos del mismo
    θ, contados en el archivo del segundo; el último evento de un mes hace par con el primero del
    siguiente; si falta un mes entre los dos, no hay par);
  - `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ, bordes de las tres
    variables, valores de k, filas y totales de cada tabla y archivos faltantes con su motivo. Se
    escribe de última: su presencia dice que la salida está completa.
Cruces internos (si fallan, no hay ficha y sale con 1): por θ y por (año, dirección), los tramos de
cada variable suman el total (`var` 0) en `events`, `no_os` y `with_next`; `groups` y `files` suman lo
mismo en `events` y `no_os`; y `with_next` es igual a `chain_pairs` (un evento tiene siguiente
exactamente cuando hay un par).

Cruces con otras sondas: `events` y `no_os` por θ, año y dirección igualan a los de
`l3_overshoot_census.py` (su tabla mensual sumada por año); `osv_sum` también, salvo redondeo de coma
flotante. Con `l2_window_daily.py` el cruce es más débil: este script no lee `reference_agg_trade_id`
(empareja aunque la cadena de L2 se rompa), no corta el par en un mes sin eventos y, con `--to`, no lee el
mes siguiente. Solo sin meses vacíos y sin `--to`, `chain_pairs` por θ es igual a `pairs` + `chain_breaks`
de `l2_window_daily.py`, y `follow_sum` coincide únicamente si `chain_breaks` es 0.

Args (los mismos de `l3_overshoot_census.py`, sin `--cost` ni `--fee`):
  --catalog gs://<proyecto>-manifest/l2/thetas.yaml   (el catálogo único de θ; también local)
  --events-root gs://<proyecto>-dc-events/l2          (también una ruta local, disposición hive)
  --l3-root <ruta>    (se acepta por compatibilidad; no se lee L3)
  --analysis-root gs://<proyecto>-viz/analysis        (donde deja la salida; también local)
  --sample <nombre>   (subcarpeta de la salida; por defecto `<desde>_<hasta>`, los meses del rango)
  --provider binance --market spot --asset BTCUSDT
  --from YYYY-MM --to YYYY-MM   (meses, ambos incluidos; por defecto todo el histórico de L2)
  --readers 8      (θ leídos a la vez, uno por lector)
  --min-theta <fracción>   (solo los θ del catálogo estrictamente mayores; 0 <= valor < 1; por defecto todos)
  Sin los de ruta, con OPS_RESULTS_URI, deduce el proyecto y usa los de arriba.

Cada θ es una cadena: sus meses se leen en orden, un row group a la vez, y entre row groups y entre
archivos solo sobreviven el evento anterior (su tramo de `osv`) y el evento que espera a su siguiente.
Los θ van en paralelo. Un `(θ, mes)` del rango sin `events.parquet`, o cuyo archivo no se puede leer
o no cuadra (nulos, precios no positivos, dirección distinta de ±1, extremo antes de la confirmación,
confirmación antes de la referencia, claves que no crecen), es un faltante: no deja ninguna fila y
corta la cadena (el evento anterior al hueco queda sin siguiente y el posterior, sin anterior). Dos
corridas por tramos de meses se pueden sumar; el par de frontera entre tramos no se cuenta.

No pisa: si el destino ya tiene `meta.json`, sale con 2 antes de leer. Con `ops-script`, la cuenta
solo crea objetos bajo `analysis/` de viz: tampoco podría pisar.

No importa ninguna capa ni otro script: una importación cambiaría `uv.lock` (los bordes se copian y
una prueba comprueba que siguen iguales a los de `l2_event_census.py` y `l3_overshoot_census.py`). Lee
cada archivo por su ruta completa (un listado de la raíz y una apertura por archivo), nunca un
dataset sobre un prefijo (runbook de operación de L3, «La trampa del 403 por prefijo»).

Memoria: un row group a la vez, con ocho columnas, más el evento pendiente. El estado de un θ son sus
celdas de salida (año × dirección × tramos), no los eventos.

Salida: una línea por θ en cuanto lo cierra, las rutas escritas y, como última línea,
`exit-entry census: thetas=… archivos=… faltantes=… eventos=… pared_s=…`.

Códigos: 0 si leyó al menos un `(θ, mes)` completo; 1 si ninguno, si no se puede listar o leer el
catálogo, si no puede escribir o si los cruces internos no cuadran; 2 por uso (incluido un destino
que ya tiene `meta.json`).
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
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

KEY = "confirm_agg_trade_id"
COLUMNS = (
    "reference_price",
    "confirm_price",
    "extreme_price",
    "reference_time",
    "confirm_time",
    KEY,
    "extreme_agg_trade_id",
    "direction",
)
PRICES = COLUMNS[:3]
PRICE_TYPE = pa.decimal128(18, 8)
EDGE_TYPE = pa.decimal128(5, 3)
# Bordes de `excess`, en veces umbral por encima del umbral: tramos 0 a 8.
EXCESS_EDGES = ["0.001", "0.01", "0.02", "0.05", "0.1", "0.25", "0.5", "1"]
# Bordes de `c_span`, en segundos (los de `l2_event_census.py`): tramos 1 a 30; el 0 es span = 0.
SPAN_EDGES_S = [
    "0.001", "0.01", "0.1", "1", "2", "5", "10", "20", "30", "60", "120", "180", "300",
    "600", "900", "1800", "3600", "7200", "14400", "28800", "43200", "86400", "172800",
    "259200", "604800", "1209600", "2592000", "5184000", "7776000",
]  # fmt: skip
SPAN_EDGES_US = [int(Decimal(edge) * 1_000_000) for edge in SPAN_EDGES_S]
# Bordes de `osv` (los de `l3_overshoot_census.py`): tramos 0 a 24 del propio evento.
OSV_EDGES = [
    "0.01", "0.02", "0.03", "0.05", "0.075", "0.1", "0.15", "0.2", "0.25", "0.3", "0.4",
    "0.5", "0.6", "0.75", "1", "1.25", "1.5", "2", "2.5", "3", "4", "5", "7.5", "10",
]  # fmt: skip
NO_PREVIOUS_BIN = len(OSV_EDGES) + 2  # 26
KS = (Decimal("0.5"), Decimal(1), Decimal(2))
VARS = (1, 2, 3)
VAR_NAMES = {0: "total", 1: "excess", 2: "c_span", 3: "prev_osv"}
FILE = re.compile(r"/theta=(0\.\d{8})/year=(\d{4})/month=(\d{2})/events\.parquet$")
MONTH = re.compile(r"(\d{4})-(0[1-9]|1[0-2])$")
SAMPLE = re.compile(r"(?!\.+$)[A-Za-z0-9._-]+$")


def edge_scalars(edges: list[str], plus_one: bool = False) -> list[pa.Scalar]:
    return [
        pa.scalar((1 if plus_one else 0) + Decimal(edge), EDGE_TYPE) for edge in edges
    ]


EXCESS_SCALARS = edge_scalars(EXCESS_EDGES, plus_one=True)
OSV_SCALARS = edge_scalars(OSV_EDGES)


def k_name(k: Decimal) -> str:
    """`k05` para 0,5; `k1` para 1; `k2` para 2."""
    return "k" + format(k.normalize(), "f").replace(".", "")


def value_columns(ks: tuple[Decimal, ...]) -> list[str]:
    """Las columnas de valores de una celda, en orden: contadores y luego sumas."""
    names = ["events", "no_os", "with_next"]
    for base in ("osv", "ga", "follow", "b1", "b2"):
        names += [base, f"{base}_sq"]
    for k in ks:
        n = k_name(k)
        names += [f"fill_{n}", f"a_{n}", f"a_{n}_sq", f"b_{n}", f"b_{n}_sq"]
    return names


def is_count(name: str) -> bool:
    return name in ("events", "no_os", "with_next") or name.startswith("fill_")


def out_name(name: str) -> str:
    """El nombre de salida: `<x>` pasa a `<x>_sum` y `<x>_sq` a `<x>_sq_sum`, salvo los conteos."""
    return name if is_count(name) else f"{name}_sum"


def schemas(ks: tuple[Decimal, ...]) -> dict[str, pa.Schema]:
    values = [
        (
            out_name(c),
            pa.int64() if is_count(c) else pa.float64(),
        )
        for c in value_columns(ks)
    ]
    return {
        "groups": pa.schema(
            [
                ("theta", pa.string()),
                ("year", pa.int32()),
                ("direction", pa.int8()),
                ("var", pa.int8()),
                ("bin", pa.int16()),
                *values,
            ]
        ),
        "files": pa.schema(
            [
                ("theta", pa.string()),
                ("year", pa.int32()),
                ("month", pa.int32()),
                ("events", pa.int64()),
                ("no_os", pa.int64()),
                ("chain_pairs", pa.int64()),
            ]
        ),
    }


class InputError(Exception):
    """No se pudo listar o leer una raíz o el catálogo, o escribir la salida: sale con código 1."""


@dataclass
class Params:
    """Los escalares exactos que usan las reglas de un θ."""

    theta: Decimal
    ks: tuple[Decimal, ...] = KS

    def __post_init__(self) -> None:
        self.theta_scalar = pa.scalar(self.theta, pa.decimal128(9, 8))
        self.theta_float = float(self.theta)
        level = pa.decimal128(12, 9)
        self.level_up = {k: pa.scalar(1 + k * self.theta, level) for k in self.ks}
        self.level_down = {k: pa.scalar(1 - k * self.theta, level) for k in self.ks}


Cells = dict[tuple[int, int, int, int], list]


@dataclass
class FileCounts:
    events: int = 0
    no_os: int = 0
    chain_pairs: int = 0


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


def edge_bin(diff, unit, scalars: list[pa.Scalar]):
    """Cuántos bordes alcanza cada evento, en decimal exacto: `diff ≥ borde × unit`."""
    index = None
    for edge in scalars:
        reached = pc.cast(pc.greater_equal(diff, pc.multiply(unit, edge)), pa.int16())
        index = reached if index is None else pc.add(index, reached)
    return index


def own_osv_bin(ev: pa.Table, params: Params) -> pa.Array:
    """El tramo que un evento deja a su siguiente como `prev_osv`: 0 sin overshoot, si no 1 + tramo."""
    ref, conf, ext = (ev[n] for n in PRICES)
    no_os = pc.equal(ev["extreme_agg_trade_id"], ev[KEY])
    unit = pc.multiply(ref, params.theta_scalar)
    diff = pc.abs(pc.subtract(ext, conf))
    with_os = pc.add(edge_bin(diff, unit, OSV_SCALARS), 1)
    return pc.if_else(no_os, 0, with_os)


def row_values(
    cur: pa.Table, nxt: pa.Table | None, prev_bins, params: Params
) -> dict[str, pa.Array]:
    """Los valores de cada evento de `cur`: tramos y resultados, por columna de `value_columns`.

    `nxt` trae, fila a fila, el evento siguiente; sin él (el último de la serie) los resultados que
    usan C′ o E′ valen 0 y `with_next` vale 0. Los tramos y «se alcanza» se deciden en decimal;
    los resultados, en `float64`.
    """
    n = len(cur)
    ref, conf, ext = (cur[name] for name in PRICES)
    theta = params.theta_float
    direction = pc.cast(cur["direction"], pa.float64())
    up = pc.equal(cur["direction"], 1)
    ref_f, conf_f, ext_f = (pc.cast(x, pa.float64()) for x in (ref, conf, ext))
    unit = pc.multiply(ref, params.theta_scalar)
    no_os = pc.equal(cur["extreme_agg_trade_id"], cur[KEY])
    osv = pc.if_else(
        no_os,
        0.0,
        pc.divide(pc.abs(pc.subtract(ext_f, conf_f)), pc.multiply(ref_f, theta)),
    )
    entry = pc.multiply(conf_f, theta)  # C·θ
    ga = pc.divide(pc.multiply(direction, pc.subtract(ext_f, conf_f)), entry)
    span = pc.subtract(cur["confirm_time"], cur["reference_time"])
    span_bin = pc.if_else(pc.equal(span, 0), 0, pc.add(1, _span_count(span)))
    excess_bin = edge_bin(pc.abs(pc.subtract(conf, ref)), unit, EXCESS_SCALARS)
    zeros = pa.array([0.0] * n, pa.float64())
    out: dict[str, pa.Array] = {
        "events": pa.array([1] * n, pa.int64()),
        "no_os": pc.cast(no_os, pa.int64()),
        "with_next": pa.array([0 if nxt is None else 1] * n, pa.int64()),
        "osv": osv,
        "ga": ga,
        "bin1": excess_bin,
        "bin2": span_bin,
        "bin3": prev_bins,
        "year": pc.year(pc.cast(cur["confirm_time"], pa.timestamp("us"))),
        "direction_key": cur["direction"],
    }
    follow = b1 = b2 = zeros
    a_b = {k: (zeros, zeros, pa.array([0] * n, pa.int64())) for k in params.ks}
    if nxt is not None:
        conf_next = pc.cast(nxt["confirm_price"], pa.float64())
        ext_next = pc.cast(nxt["extreme_price"], pa.float64())
        follow = pc.divide(
            pc.multiply(direction, pc.subtract(conf_next, conf_f)), entry
        )
        exit_scale = pc.multiply(ext_f, theta)  # E·θ
        neg = pc.negate(direction)
        b1 = pc.divide(pc.multiply(neg, pc.subtract(conf_next, ext_f)), exit_scale)
        b2 = pc.divide(pc.multiply(neg, pc.subtract(ext_next, ext_f)), exit_scale)
        for k in params.ks:
            reached = pc.if_else(
                up,
                pc.greater_equal(ext, pc.multiply(conf, params.level_up[k])),
                pc.less_equal(ext, pc.multiply(conf, params.level_down[k])),
            )
            k_f = float(k)
            level = pc.multiply(
                conf_f, pc.add(1.0, pc.multiply(direction, k_f * theta))
            )
            b_all = pc.divide(
                pc.multiply(neg, pc.subtract(conf_next, level)),
                pc.multiply(level, theta),
            )
            a_b[k] = (
                pc.if_else(reached, k_f, follow),
                pc.if_else(reached, b_all, 0.0),
                pc.cast(reached, pa.int64()),
            )
    out["follow"], out["b1"], out["b2"] = follow, b1, b2
    for base in ("osv", "ga", "follow", "b1", "b2"):
        out[f"{base}_sq"] = pc.multiply(out[base], out[base])
    for k in params.ks:
        name = k_name(k)
        a_k, b_k, fill = a_b[k]
        out[f"fill_{name}"] = fill
        out[f"a_{name}"], out[f"a_{name}_sq"] = a_k, pc.multiply(a_k, a_k)
        out[f"b_{name}"], out[f"b_{name}_sq"] = b_k, pc.multiply(b_k, b_k)
    return out


def _span_count(span):
    index = None
    for edge in SPAN_EDGES_US:
        reached = pc.cast(pc.greater_equal(span, edge), pa.int16())
        index = reached if index is None else pc.add(index, reached)
    return index


def score(cur: pa.Table, nxt: pa.Table | None, prev_bins, params: Params) -> Cells:
    """Las celdas `{(año, dirección, var, tramo): valores}` de los eventos de `cur`."""
    values = value_columns(params.ks)
    frame = pa.table(row_values(cur, nxt, prev_bins, params))
    cells: Cells = {}
    for var in (0, *VARS):
        keys = ["year", "direction_key"] + ([f"bin{var}"] if var else [])
        grouped = frame.group_by(keys).aggregate([(c, "sum") for c in values])
        key_rows = zip(*(grouped[k].to_pylist() for k in keys), strict=True)
        columns = [grouped[f"{c}_sum"].to_pylist() for c in values]
        for i, key in enumerate(key_rows):
            year, direction = key[0], key[1]
            cells[year, direction, var, key[2] if var else 0] = [
                col[i] for col in columns
            ]
    return cells


def merge_cells(into: Cells, other: Cells) -> None:
    for key, values in other.items():
        mine = into.get(key)
        if mine is None:
            into[key] = list(values)
        else:
            for i, value in enumerate(values):
                mine[i] += value


class Chain:
    """Lo que sobrevive entre row groups y entre archivos de un θ: el evento que espera a su siguiente.

    `pending` es ese evento (una fila) y `prev` el `prev_osv` que le toca. Sin evento anterior,
    `prev` vale `NO_PREVIOUS_BIN`.
    """

    def __init__(self, params: Params) -> None:
        self.params = params
        self.cells: Cells = {}
        self.pending: pa.Table | None = None
        self.prev = NO_PREVIOUS_BIN

    def finish(self) -> None:
        """Cierra la cadena: el evento pendiente no tiene siguiente."""
        if self.pending is not None:
            prev = pa.array([self.prev], pa.int16())
            merge_cells(self.cells, score(self.pending, None, prev, self.params))
        self.pending, self.prev = None, NO_PREVIOUS_BIN


def validate(table: pa.Table) -> None:
    """Rechaza un row group que no cuadra; si no, el archivo entero es un faltante."""
    if any(table[name].null_count for name in COLUMNS):
        raise ValueError("nulos")
    if not len(table):
        return
    if any(pc.min(table[name]).as_py() <= 0 for name in PRICES):
        raise ValueError("precio no positivo")
    if pc.min(table["reference_time"]).as_py() < 0:
        raise ValueError("reference_time negativo")
    if pc.min(pc.subtract(table["confirm_time"], table["reference_time"])).as_py() < 0:
        raise ValueError("confirmación antes de la referencia")
    if pc.min(pc.subtract(table["extreme_agg_trade_id"], table[KEY])).as_py() < 0:
        raise ValueError("extremo antes de la confirmación")
    up_or_down = pc.or_(
        pc.equal(table["direction"], 1), pc.equal(table["direction"], -1)
    )
    if pc.sum(pc.cast(up_or_down, pa.int64())).as_py() != len(table):
        raise ValueError("direction distinta de 1 y -1")
    keys = table[KEY].combine_chunks()
    if len(keys) > 1 and pc.min(pc.subtract(keys[1:], keys[:-1])).as_py() <= 0:
        raise ValueError(f"{KEY} que no crece")


def read_row_group(file: pq.ParquetFile, index: int) -> pa.Table:
    raw = file.read_row_group(index, columns=list(COLUMNS))
    return pa.table(
        {
            name: raw[name].cast(PRICE_TYPE) if name in PRICES else raw[name]
            for name in COLUMNS
        }
    )


def read_file(fs: pafs.FileSystem, events_path: str, chain: Chain) -> FileCounts:
    """Suma a `chain` los eventos de un `(θ, mes)`, un row group a la vez.

    Todo o nada: las celdas del archivo se juntan aparte y solo entran a la cadena si el archivo
    entero se leyó y cuadra. Si falla, la cadena no cambia y quien llama la corta.
    """
    counts = FileCounts()
    local: Cells = {}
    pending, prev = chain.pending, chain.prev
    last_key = pending[KEY][0].as_py() if pending is not None else None
    with fs.open_input_file(events_path) as handle:
        file = pq.ParquetFile(handle)
        for index in range(file.num_row_groups):
            rows = read_row_group(file, index)
            validate(rows)
            if not len(rows):
                continue
            first_key = rows[KEY][0].as_py()
            if last_key is not None and first_key <= last_key:
                raise ValueError(f"{KEY} no crece respecto del evento anterior")
            last_key = rows[KEY][len(rows) - 1].as_py()
            counts.events += len(rows)
            counts.no_os += (
                pc.sum(
                    pc.cast(
                        pc.equal(rows["extreme_agg_trade_id"], rows[KEY]), pa.int64()
                    )
                ).as_py()
                or 0
            )
            ev = rows if pending is None else pa.concat_tables([pending, rows])
            m = len(ev)
            counts.chain_pairs += m - 1
            own = own_osv_bin(ev, chain.params).combine_chunks()
            prevs = pa.concat_arrays(
                [pa.array([prev], pa.int16()), own.cast(pa.int16())]
            )
            if m > 1:
                merge_cells(
                    local,
                    score(
                        ev.slice(0, m - 1),
                        ev.slice(1),
                        prevs.slice(0, m - 1),
                        chain.params,
                    ),
                )
            pending, prev = ev.take([m - 1]), prevs[m - 1].as_py()
            del rows, ev, own, prevs
    merge_cells(chain.cells, local)
    chain.pending, chain.prev = pending, prev
    return counts


def read_theta(
    fs: pafs.FileSystem,
    theta: str,
    months: list[str],
    present: dict[tuple[str, str], str],
    ks: tuple[Decimal, ...],
):
    """La cadena de un θ: `(celdas, por archivo, faltantes)`; sus meses en orden."""
    chain = Chain(Params(Decimal(theta), ks))
    per_file: dict[str, FileCounts] = {}
    missing: list[tuple[str, str]] = []
    for month in months:
        path = present.get((theta, month))
        if path is None:
            missing.append((month, "sin events.parquet"))
            chain.finish()
            continue
        try:
            per_file[month] = read_file(fs, path.removeprefix("gs://"), chain)
        except Exception as exc:  # noqa: BLE001 - un archivo ilegible es un faltante
            reason = f"{type(exc).__name__}: {exc}"
            log(f"FALLO θ={theta} {month}: {reason}")
            missing.append((month, reason))
            chain.finish()
    chain.finish()
    return chain.cells, per_file, missing


def collect(
    fs: pafs.FileSystem,
    catalog: list[str],
    months: list[str],
    present: dict[tuple[str, str], str],
    ks: tuple[Decimal, ...],
    readers: int,
):
    """Genera `(θ, celdas, por archivo, faltantes)` de cada θ del catálogo, en su orden."""
    pool = ThreadPoolExecutor(max_workers=readers)
    try:
        futures = {
            theta: pool.submit(read_theta, fs, theta, months, present, ks)
            for theta in catalog
        }
        for theta in catalog:
            cells, per_file, missing = futures.pop(theta).result()
            yield theta, cells, per_file, missing
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def groups_table(
    theta: str, cells: Cells, ks: tuple[Decimal, ...], schema: pa.Schema
) -> pa.Table:
    """Las filas de `groups.parquet` de un θ, ordenadas por sus llaves."""
    keys = sorted(cells)
    columns = {
        "theta": pa.array([theta] * len(keys), pa.string()),
        "year": pa.array([k[0] for k in keys], pa.int32()),
        "direction": pa.array([k[1] for k in keys], pa.int8()),
        "var": pa.array([k[2] for k in keys], pa.int8()),
        "bin": pa.array([k[3] for k in keys], pa.int16()),
    }
    for position, name in enumerate(value_columns(ks)):
        out = out_name(name)
        columns[out] = pa.array(
            [cells[k][position] for k in keys], schema.field(out).type
        )
    return pa.table(columns, schema=schema)


def files_table(
    theta: str, per_file: dict[str, FileCounts], schema: pa.Schema
) -> pa.Table:
    months = sorted(per_file)
    return pa.Table.from_pydict(
        {
            "theta": [theta] * len(months),
            "year": [int(m[:4]) for m in months],
            "month": [int(m[5:]) for m in months],
            "events": [per_file[m].events for m in months],
            "no_os": [per_file[m].no_os for m in months],
            "chain_pairs": [per_file[m].chain_pairs for m in months],
        },
        schema=schema,
    )


def theta_mismatch(
    cells: Cells, per_file: dict[str, FileCounts], ks: tuple[Decimal, ...]
) -> str | None:
    """Los cruces de un θ: los tramos suman el total y `groups`, `files` y los pares cuadran."""
    values = value_columns(ks)
    where = {name: i for i, name in enumerate(values)}
    counted = [where[c] for c in ("events", "no_os", "with_next")]
    totals = {k: v for k, v in cells.items() if k[2] == 0}
    for year, direction, var, _ in cells:
        if var and (year, direction, 0, 0) not in totals:
            return f"hay tramos de var {var} sin total en {year}, {direction}"
    for (year, direction, _, _), total in totals.items():
        for var in VARS:
            sums = [0, 0, 0]
            for key, row in cells.items():
                if key[:3] == (year, direction, var):
                    for j, i in enumerate(counted):
                        sums[j] += row[i]
            if sums != [total[i] for i in counted]:
                return f"los tramos de {VAR_NAMES[var]} no suman el total en {year}, {direction}"
    events = sum(row[where["events"]] for row in totals.values())
    no_os = sum(row[where["no_os"]] for row in totals.values())
    with_next = sum(row[where["with_next"]] for row in totals.values())
    if events != sum(f.events for f in per_file.values()):
        return "groups y files no suman lo mismo en events"
    if no_os != sum(f.no_os for f in per_file.values()):
        return "groups y files no suman lo mismo en no_os"
    if with_next != sum(f.chain_pairs for f in per_file.values()):
        return "with_next de groups no es igual a los chain_pairs de files"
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
    """Filas y totales de cada tabla, para la ficha. En `groups`, los del total (`var` 0)."""
    groups, files = tables["groups"], tables["files"]
    overall = groups.filter(pc.equal(groups["var"], 0))
    result: dict[str, dict] = {
        "groups": {
            "rows": groups.num_rows,
            "rows_by_var": {
                VAR_NAMES[v]: pc.sum(
                    pc.cast(pc.equal(groups["var"], v), pa.int64())
                ).as_py()
                or 0
                for v in (0, *VARS)
            },
            **{
                column: total(overall, column)
                for column in groups.column_names
                if column not in ("theta", "year", "direction", "var", "bin")
            },
        },
        "files": {
            "rows": files.num_rows,
            **{c: total(files, c) for c in ("events", "no_os", "chain_pairs")},
        },
    }
    return result


def totals_add_up(totals: dict[str, dict]) -> bool:
    groups, files = totals["groups"], totals["files"]
    return (
        groups["events"] == files["events"]
        and groups["no_os"] == files["no_os"]
        and groups["with_next"] == files["chain_pairs"]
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
        f"{analysis_root.rstrip('/')}/l2/provider={ns.provider}/market={ns.market}"
        f"/asset={ns.asset}/exit-entry-census/{sample}"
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


@dataclass
class Run:
    """Lo que acumula la corrida entre θ."""

    tables: dict[str, list[pa.Table]]
    read_thetas: list[str] = field(default_factory=list)
    missing_files: list[dict[str, str]] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)
    files_read: int = 0
    events: int = 0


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

    ks = tuple(KS)
    schema = schemas(ks)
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
    log(
        f"inicio: catálogo={catalog_uri} l2={events_root} destino={dest} "
        f"θ={len(catalog)} meses={months[0]}..{months[-1]} readers={ns.readers}"
    )

    state = Run(tables={name: [] for name in schema})
    for theta, cells, per_file, missing in collect(
        fs, catalog, months, present, ks, ns.readers
    ):
        reason = theta_mismatch(cells, per_file, ks)
        if reason:
            state.mismatches.append(f"θ={theta}: {reason}")
        theta_events = sum(f.events for f in per_file.values())
        log(
            f"θ={theta} archivos={len(per_file)} faltantes={len(missing)} "
            f"events={theta_events:,} no_os={sum(f.no_os for f in per_file.values()):,} "
            f"chain_pairs={sum(f.chain_pairs for f in per_file.values()):,} "
            f"celdas={len(cells):,}"
        )
        state.tables["groups"].append(groups_table(theta, cells, ks, schema["groups"]))
        state.tables["files"].append(files_table(theta, per_file, schema["files"]))
        state.missing_files += [
            {"theta": theta, "month": month, "reason": why} for month, why in missing
        ]
        if per_file:
            state.read_thetas.append(theta)
        state.files_read += len(per_file)
        state.events += theta_events
        del cells, per_file

    def summary() -> None:
        log(
            f"exit-entry census: thetas={len(state.read_thetas)} archivos={state.files_read} "
            f"faltantes={len(state.missing_files)} eventos={state.events} "
            f"pared_s={time.perf_counter() - started:.1f}"
        )

    if not state.files_read:
        summary()
        return 1
    joined = {name: pa.concat_tables(parts) for name, parts in state.tables.items()}
    del state.tables
    totals = table_totals(joined)
    if state.mismatches or not totals_add_up(totals):
        for line in state.mismatches:
            log(f"FALLO {line}")
        log(f"FALLO las tablas no suman lo mismo: filas leídas={state.events} {totals}")
        summary()
        return 1
    meta = {
        "script": "l2_exit_entry_census.py",
        "ops_tools_version": ops_version(),
        "execution": execution_name(),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": ns.provider,
        "market": ns.market,
        "asset": ns.asset,
        "sample": sample,
        "months": {"from": months[0], "to": months[-1]},
        "min_theta": ns.min_theta if min_theta is not None else None,
        "thetas": catalog,
        "thetas_read": state.read_thetas,
        "vars": {str(v): VAR_NAMES[v] for v in (0, *VARS)},
        "excess_edges": [float(e) for e in EXCESS_EDGES],
        "c_span_edges_s": [float(e) for e in SPAN_EDGES_S],
        "prev_osv_edges": [float(e) for e in OSV_EDGES],
        "prev_osv_no_previous_bin": NO_PREVIOUS_BIN,
        "ks": [float(k) for k in ks],
        "files_read": state.files_read,
        "events": state.events,
        "tables": totals,
        "missing_files": state.missing_files,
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
