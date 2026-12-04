"""Sonda de L1: medir los ticks crudos de una lista de horas (ITSC-437).

El censo de L2 (ITSC-436) mostró que unas pocas horas juntan un tercio de los eventos de un umbral.
La tabla por hora no dice si esa ráfaga está en los ticks o la fabrica el dato. Esta sonda mide los
ticks de L1 de cada hora de `--hours`. Es una medición: no dibuja ni concluye.

Para cada hora (UTC, `YYYY-MM-DDTHH`) lee del `consolidated.parquet` de L1 de su mes `agg_trade_id`,
`price`, `is_buyer_maker` y `transact_time`. La hora es `[HH:00:00, HH+1:00:00)`: el borde inferior
entra y el superior no. Con las estadísticas de `transact_time` de cada row group lee solo los que
tocan la hora; un row group sin estadísticas se lee siempre. Todo se mide en el orden del archivo
(`stored`) salvo donde se dice otra cosa. Un par es un tick y el siguiente.

Medidas (los precios, en enteros exactos: el `decimal128(18, 8)` sin escalar):
  - integridad: `ticks`; `id_gaps` (pares con salto de `agg_trade_id` mayor que 1); `id_backward`
    (salto menor o igual que 0); `time_backward` (`transact_time` decreciente); `first_price`,
    `last_price`, `min_price` y `max_price`, exactos; `seconds_with_ticks` (segundos con al menos un
    tick) y `max_ticks_in_second`;
  - pares: `r = (p₂ − p₁) / p₁` en float64. `is_buyer_maker` verdadero es una venta. Clases:
    `bounce` (cambia el lado y el precio va hacia el nuevo agresor), `with_side` (mismo lado y el
    precio sigue al agresor) y `other` (el resto de los pares con `r` distinto de cero). Tamaños de
    `|r|`, con el borde inferior incluido: `lt_0p1` (< 0,001), `0p1_0p3`, `0p3_1` y `ge_1` (≥ 0,01).
    `pairs`, `pairs_flat` (`r` igual a cero), `pairs.<clase>.<tamaño>` y
    `pairs_zero_wait.<clase>.<tamaño>` (los de igual `transact_time`); `bounce_p50`, `bounce_p90`,
    `bounce_p99` (interpolación lineal) y `bounce_max`: cuantiles de `|r|` en `bounce`;
  - instantes: una racha de ticks seguidos con la misma `transact_time`. Su rango es
    `(máximo − mínimo) / mínimo`, que es `máximo / mínimo − 1` sin la resta de dos números casi
    iguales. `instants`, `instants_multi` (2 o más ticks), `instants_range.<ge_0p1|ge_0p3|ge_1>` e
    `instants_range_one_side.<…>` (todos sus ticks del mismo lado);
  - puntas de un tick: el tick `i` es una punta de tamaño `s` si `|r|` del par anterior y del
    siguiente son al menos `s`, con signo contrario, y `|p[i+1] / p[i−1] − 1| < s / 2`. Su lado es
    coherente si sube con agresor comprador o baja con agresor vendedor. `spikes.<ge_0p3|ge_1>` y
    `spikes_side_ok.<…>`;
  - giros: directional change tick a tick, en float64 y sin regla de empates (una medida, no el
    detector de L2), sobre cuatro series de la hora: `stored`; `by_id` (por `agg_trade_id`);
    `per_instant` (el último tick de cada instante) y `per_second` (la mediana del precio de cada
    segundo con ticks; con cantidad par, el elemento `n // 2` de los precios ordenados).
    `turns.<θ>.<serie>`.
Un cuantil sin pares en la clase sale `-` en el log y vacío en el CSV.

Args:
  --hours 2020-03-12T10,2020-03-05T10   (obligatorio; horas UTC YYYY-MM-DDTHH, sin repetidos; se
                                         miden en el orden dado)
  --thetas 0.00098052,0.00307035,0.00961428,0.02057799   (umbrales de los giros; por defecto, esos)
  --landing-root gs://<proyecto>-landing/l1        (por defecto, el del proyecto según
                                                    OPS_RESULTS_URI; también una ruta local con
                                                    la misma disposición hive)
  --provider binance --market spot --asset BTCUSDT
  --out <ruta o gs://…/archivo.csv>   (por defecto, `l1_hour_ticks.csv` bajo OPS_RESULTS_URI o, en
                                       local, en el directorio actual; una ruta que termina en `/`
                                       es un directorio)

No importa ninguna capa: una importación cambiaría `uv.lock`. Abre el `consolidated.parquet` de cada
mes por su ruta completa, nunca un dataset sobre un prefijo, que pide un objeto sin barra y la
condición IAM por prefijo de `ops-script` lo niega con 403 (runbook de operación de L3, «La trampa
del 403 por prefijo»).

Memoria: un row group a la vez más los ticks de la hora (cuatro columnas); la mediana por segundo y
el orden por id necesitan la hora entera. Al cerrar la hora se libera.

Salida: una línea por hora en cuanto la cierra, con todas sus medidas; el CSV (una fila por `hour`,
`measure` y `value`); la ruta del CSV y, como última línea, `hour ticks: hours=… ticks=…
pared_s=…`, con las horas medidas y los ticks de todas ellas. Una hora sin ticks o que no se puede
leer imprime `FALLO …` y la corrida sigue con la siguiente.

Códigos: 0 si midió todas las horas; 1 si alguna falló; 2 por uso. Solo lee; lo único que escribe es
el CSV de `--out`.
"""

import argparse
import calendar
import csv
import datetime
import io
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

COLUMNS = ["agg_trade_id", "price", "is_buyer_maker", "transact_time"]
DEFAULT_THETAS = "0.00098052,0.00307035,0.00961428,0.02057799"
CSV_HEADER = ["hour", "measure", "value"]
HOUR = re.compile(r"(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])T([01]\d|2[0-3])")
MICROS = 1_000_000
HOUR_MICROS = 3600 * MICROS
SCALE = 10**8  # price es decimal128(18, 8): el entero sin escalar lleva 8 decimales

CLASSES = ("bounce", "with_side", "other")
SIZES = ("lt_0p1", "0p1_0p3", "0p3_1", "ge_1")
SIZE_EDGES = (0.001, 0.003, 0.01)  # |r|: el borde inferior de cada tamaño entra
RANGES = {"ge_0p1": 0.001, "ge_0p3": 0.003, "ge_1": 0.01}
SPIKES = {"ge_0p3": 0.003, "ge_1": 0.01}
SERIES = ("stored", "by_id", "per_instant", "per_second")
QUANTILES = (("bounce_p50", 0.5), ("bounce_p90", 0.9), ("bounce_p99", 0.99))


class NoTicks(Exception):
    """La hora no tiene ningún tick en el archivo de su mes."""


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


def parse_hours(text: str) -> list[str]:
    """Las horas en el orden dado; una fecha imposible (31 de febrero) es un error de uso."""
    hours = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        match = HOUR.fullmatch(part)
        if match is None:
            raise ValueError(f"--hours: {part!r} inválido: se espera YYYY-MM-DDTHH")
        year, month, day, _ = map(int, match.groups())
        try:
            datetime.date(year, month, day)
        except ValueError:
            raise ValueError(f"--hours: {part!r} no es una fecha") from None
        hours.append(part)
    if not hours:
        raise ValueError("--hours: falta al menos una hora YYYY-MM-DDTHH")
    if len(set(hours)) != len(hours):
        raise ValueError("--hours: hay horas repetidas")
    return hours


def parse_thetas(text: str) -> list[str]:
    """Los umbrales como texto (así se rotulan las medidas), cada uno en (0, 1)."""
    thetas = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        try:
            value = float(part)
        except ValueError:
            raise ValueError(f"--thetas: {part!r} no es un número") from None
        if not 0 < value < 1:
            raise ValueError(f"--thetas: {part!r} debe estar entre 0 y 1")
        thetas.append(part)
    if not thetas:
        raise ValueError("--thetas: falta al menos un umbral")
    if len({float(t) for t in thetas}) != len(thetas):
        raise ValueError("--thetas: hay umbrales repetidos")
    return thetas


def hour_window(hour: str) -> tuple[int, int]:
    """`[inicio, fin)` de la hora, en µs desde la época."""
    year, month, day, number = map(int, (hour[0:4], hour[5:7], hour[8:10], hour[11:13]))
    start = calendar.timegm((year, month, day, number, 0, 0)) * MICROS
    return start, start + HOUR_MICROS


def hour_path(root: str, ns: argparse.Namespace, hour: str) -> str:
    return (
        f"{root.rstrip('/')}/provider={ns.provider}/market={ns.market}/asset={ns.asset}"
        f"/year={hour[0:4]}/month={hour[5:7]}/consolidated.parquet"
    )


def single(column: pa.ChunkedArray | pa.Array) -> pa.Array:
    if isinstance(column, pa.Array):
        return column
    return column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()


def int64s(table: pa.Table, name: str) -> np.ndarray:
    """Una columna `int64` sin nulos, vista sin copia."""
    array = single(table.column(name))
    if not pa.types.is_int64(array.type) or array.null_count:
        raise ValueError(f"{name} debe ser int64 sin nulos")
    words = np.frombuffer(array.buffers()[1], dtype="<i8")
    return words[array.offset : array.offset + len(array)]


def prices(table: pa.Table) -> np.ndarray:
    """El `decimal128(·, 8)` sin nulos como su entero sin escalar (la palabra baja), sin copia."""
    array = single(table.column("price"))
    if (
        array.null_count
        or not pa.types.is_decimal128(array.type)
        or array.type.scale != 8
        or array.type.precision > 18
    ):
        raise ValueError("price debe ser decimal128(18, 8) sin nulos")
    words = np.frombuffer(array.buffers()[1], dtype="<i8")
    return words[2 * array.offset : 2 * (array.offset + len(array)) : 2]


def sides(table: pa.Table) -> np.ndarray:
    """`is_buyer_maker` como booleanos: verdadero es que el agresor vendió."""
    array = single(table.column("is_buyer_maker"))
    if not pa.types.is_boolean(array.type) or array.null_count:
        raise ValueError("is_buyer_maker debe ser boolean sin nulos")
    return array.to_numpy(zero_copy_only=False)


def touches(parquet: pq.ParquetFile, group: int, column: int, start: int, end: int):
    """Si el row group puede tener ticks de `[start, end)`; sin estadísticas, sí."""
    metadata = parquet.metadata.row_group(group)
    if not metadata.num_rows:
        return False
    stats = metadata.column(column).statistics
    if stats is None or not stats.has_min_max:
        return True
    low, high = stats.min, stats.max
    if not isinstance(low, int) or not isinstance(high, int):
        return True
    return high >= start and low < end


def read_hour(path: str, start: int, end: int) -> tuple[np.ndarray, ...]:
    """Los ticks de `[start, end)` en el orden del archivo: `(ids, price, sold, times)`."""
    fs, resolved = open_fs(path)
    if fs.get_file_info(resolved).type != pafs.FileType.File:
        raise FileNotFoundError(path)
    pieces: list[tuple[np.ndarray, ...]] = []
    with fs.open_input_file(resolved) as source:
        parquet = pq.ParquetFile(source)
        column = parquet.schema_arrow.get_field_index("transact_time")
        if column < 0:
            raise ValueError("falta la columna transact_time")
        for group in range(parquet.num_row_groups):
            if not touches(parquet, group, column, start, end):
                continue
            table = parquet.read_row_group(group, columns=COLUMNS)
            times = int64s(table, "transact_time")
            keep = (times >= start) & (times < end)
            if keep.any():
                # El índice booleano copia: soltar la tabla libera el row group.
                pieces.append(
                    (
                        int64s(table, "agg_trade_id")[keep],
                        prices(table)[keep],
                        sides(table)[keep],
                        times[keep],
                    )
                )
            del table, times, keep
    if not pieces:
        raise NoTicks(path)
    if len(pieces) == 1:
        return pieces[0]
    joined = tuple(np.concatenate(parts) for parts in zip(*pieces, strict=True))
    del pieces
    return joined


def price_text(value: int) -> str:
    """Un precio sin escalar como decimal exacto, sin ceros ni punto de sobra."""
    sign = "-" if value < 0 else ""
    whole, fraction = divmod(abs(int(value)), SCALE)
    text = f"{sign}{whole}.{fraction:08d}".rstrip("0").rstrip(".")
    return text


def turns(series: list[float], theta: float) -> int:
    """Directional change tick a tick, tal como lo define la card: sin regla de empates."""
    if not series:
        return 0
    count = 0
    high = low = series[0]
    direction = 0
    down, up = 1 - theta, 1 + theta
    for x in series:
        if direction >= 0 and x <= high * down:
            count += 1
            direction = -1
            low = x
        elif direction <= 0 and x >= low * up:
            count += 1
            direction = 1
            high = x
        if direction >= 0 and x > high:
            high = x
        if direction <= 0 and x < low:
            low = x
    return count


def ratio(diff: np.ndarray, base: np.ndarray) -> np.ndarray:
    """`diff / base` en float64; `diff` es exacta (enteros) y la división redondea una sola vez."""
    return diff.astype(np.float64) / base.astype(np.float64)


def measure_pairs(price, sold, times, out: dict) -> np.ndarray:
    """Pares de ticks seguidos; devuelve `r` (el cambio relativo de cada par)."""
    count = len(price)
    r = ratio(price[1:] - price[:-1], price[:-1])
    magnitude = np.abs(r)
    moves = r != 0
    toward = np.where(
        sold[1:], r < 0, r > 0
    )  # el precio va hacia el agresor del 2º tick
    bounce = moves & (sold[:-1] != sold[1:]) & toward
    with_side = moves & (sold[:-1] == sold[1:]) & toward
    kind = np.where(bounce, 0, np.where(with_side, 1, 2))
    code = kind * len(SIZES) + np.digitize(magnitude, SIZE_EDGES)
    zero = times[1:] == times[:-1]
    cells = np.bincount(code[moves], minlength=12)
    zero_cells = np.bincount(code[moves & zero], minlength=12)
    out["pairs"] = count - 1
    out["pairs_flat"] = int(np.count_nonzero(~moves))
    for i, kind_name in enumerate(CLASSES):
        for j, size_name in enumerate(SIZES):
            out[f"pairs.{kind_name}.{size_name}"] = int(cells[i * 4 + j])
    for i, kind_name in enumerate(CLASSES):
        for j, size_name in enumerate(SIZES):
            out[f"pairs_zero_wait.{kind_name}.{size_name}"] = int(zero_cells[i * 4 + j])
    bounced = magnitude[bounce]
    for name, q in QUANTILES:
        out[name] = float(np.quantile(bounced, q)) if len(bounced) else None
    out["bounce_max"] = float(bounced.max()) if len(bounced) else None
    return r


def measure_instants(price, sold, times, out: dict) -> np.ndarray:
    """Rachas de la misma `transact_time`; devuelve el índice del último tick de cada una."""
    count = len(price)
    cut = np.flatnonzero(times[1:] != times[:-1]) + 1
    starts = np.concatenate(([0], cut))
    ends = np.append(cut, count)
    size = ends - starts
    spread = ratio(
        np.maximum.reduceat(price, starts) - np.minimum.reduceat(price, starts),
        np.minimum.reduceat(price, starts),
    )
    sells = np.add.reduceat(sold.astype(np.int64), starts)
    one_side = (sells == 0) | (sells == size)
    out["instants"] = len(starts)
    out["instants_multi"] = int(np.count_nonzero(size >= 2))
    for name, edge in RANGES.items():
        out[f"instants_range.{name}"] = int(np.count_nonzero(spread >= edge))
    for name, edge in RANGES.items():
        out[f"instants_range_one_side.{name}"] = int(
            np.count_nonzero((spread >= edge) & one_side)
        )
    return ends - 1


def measure_spikes(price, sold, r, out: dict) -> None:
    """Puntas de un tick: el precio sale y vuelve de un tick a otro."""
    if len(price) >= 3:
        into, away = r[:-1], r[1:]  # el par que llega al tick i y el que sale de él
        net = ratio(price[2:] - price[:-2], price[:-2])
        opposite = ((into > 0) & (away < 0)) | ((into < 0) & (away > 0))
        coherent = ((into > 0) & ~sold[1:-1]) | ((into < 0) & sold[1:-1])
    for name, edge in SPIKES.items():
        if len(price) >= 3:
            spike = (
                opposite
                & (np.abs(into) >= edge)
                & (np.abs(away) >= edge)
                & (np.abs(net) < edge / 2)
            )
            out[f"spikes.{name}"] = int(np.count_nonzero(spike))
            out[f"spikes_side_ok.{name}"] = int(np.count_nonzero(spike & coherent))
        else:
            out[f"spikes.{name}"] = 0
            out[f"spikes_side_ok.{name}"] = 0


def per_second(price, times, out: dict) -> np.ndarray:
    """La mediana (elemento `n // 2` de los ordenados) de cada segundo con ticks, por segundo."""
    seconds = times // MICROS
    order = np.lexsort((price, seconds))
    sorted_seconds = seconds[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_seconds)) + 1))
    size = np.diff(np.append(starts, len(price)))
    out["seconds_with_ticks"] = len(starts)
    out["max_ticks_in_second"] = int(size.max())
    return price[order][starts + size // 2]


def measure_hour(ids, price, sold, times, thetas: list[str]) -> dict:
    """Todas las medidas de una hora, en el orden en que se imprimen."""
    count = len(ids)
    out: dict = {"ticks": count}
    step = np.diff(ids)
    out["id_gaps"] = int(np.count_nonzero(step > 1))
    out["id_backward"] = int(np.count_nonzero(step <= 0))
    out["time_backward"] = int(np.count_nonzero(np.diff(times) < 0))
    out["first_price"] = price_text(price[0])
    out["last_price"] = price_text(price[-1])
    out["min_price"] = price_text(price.min())
    out["max_price"] = price_text(price.max())
    medians = per_second(price, times, out)
    r = measure_pairs(price, sold, times, out)
    last = measure_instants(price, sold, times, out)
    measure_spikes(price, sold, r, out)
    del r

    # Una serie a la vez: se arma, se miden todos los θ y se suelta antes de armar la siguiente,
    # para que el pico extra sea una sola serie y nunca convivan dos copias del mismo dato.
    counted: dict[str, list[int]] = {}
    for name in SERIES:
        if name == "stored":
            source = price
        elif name == "by_id":
            source = price[np.argsort(ids, kind="stable")]
        elif name == "per_instant":
            source = price[last]
        else:
            source = medians
        series = (source.astype(np.float64) / SCALE).tolist()
        del source
        counted[name] = [turns(series, float(theta)) for theta in thetas]
        del series
    for i, theta in enumerate(thetas):
        for name in SERIES:
            out[f"turns.{theta}.{name}"] = counted[name][i]
    return out


def cell_text(value, digits: str = ".6g") -> str:
    if value is None:
        return "-"
    return (
        value
        if isinstance(value, str)
        else str(value)
        if isinstance(value, int)
        else format(value, digits)
    )


def hour_line(hour: str, measures: dict, wall: float) -> str:
    cells = " ".join(f"{name}={cell_text(value)}" for name, value in measures.items())
    return f"hora {hour}: {cells} pared_s={wall:.1f}"


def csv_rows(results: dict[str, dict]) -> list[dict]:
    rows = []
    for hour, measures in results.items():
        for name, value in measures.items():
            rows.append(
                {
                    "hour": hour,
                    "measure": name,
                    "value": "" if value is None else cell_text(value, ".10g"),
                }
            )
    return rows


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
    try:
        hours = parse_hours(ns.hours)
        thetas = parse_thetas(ns.thetas)
    except ValueError as exc:
        parser.error(str(exc))
    name_project = project()
    if not ns.landing_root and name_project is None:
        parser.error(
            "sin --landing-root y sin OPS_RESULTS_URI: no sé de qué proyecto es"
        )
    root = ns.landing_root or f"gs://{name_project}-landing/l1"
    out = ns.out or f"{os.environ.get('OPS_RESULTS_URI', '')}l1_hour_ticks.csv"
    if out.endswith("/"):
        out += "l1_hour_ticks.csv"
    try:
        check_out(out)
    except ValueError as exc:
        parser.error(str(exc))

    started = time.perf_counter()
    results: dict[str, dict] = {}
    failed = 0
    for hour in hours:
        path = hour_path(root, ns, hour)
        start, end = hour_window(hour)
        begun = time.perf_counter()
        try:
            measures = measure_hour(*read_hour(path, start, end), thetas)
        except FileNotFoundError:
            log(f"FALLO hora {hour}: falta el archivo {path}")
            failed += 1
        except NoTicks:
            log(f"FALLO hora {hour}: sin ticks en {path}")
            failed += 1
        except (OSError, ValueError, pa.ArrowException) as exc:
            log(
                f"FALLO hora {hour}: no se pudo leer {path}: {type(exc).__name__}: {exc}"
            )
            failed += 1
        else:
            results[hour] = measures
            log(hour_line(hour, measures, time.perf_counter() - begun))

    if results:
        try:
            write_csv(csv_rows(results), out)
            log(f"tabla en {out}")
        except Exception as exc:  # noqa: BLE001 - la sonda no falla por no poder guardar el CSV
            log(f"no se guardó la tabla en {out}: {type(exc).__name__}: {exc}")
    ticks = sum(measures["ticks"] for measures in results.values())
    log(
        f"hour ticks: hours={len(results)} ticks={ticks} "
        f"pared_s={time.perf_counter() - started:.1f}"
    )
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", required=True)
    parser.add_argument("--thetas", default=DEFAULT_THETAS)
    parser.add_argument("--landing-root")
    parser.add_argument("--provider", default="binance")
    parser.add_argument("--market", default="spot")
    parser.add_argument("--asset", default="BTCUSDT")
    parser.add_argument("--out")
    return run(parser, parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
