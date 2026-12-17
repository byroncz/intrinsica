"""El resumidor: de L1 y L2 de un mes a `summaries.parquet` de cada θ (TRD-L3 §8.1).

Una pasada por mes y por lista de θ, sin estado entre meses (ADR-L3-12). Este módulo es el
orquestador de la pasada (ITSC-363, ADR-L3-16): Python lee, escribe y mide; **no calcula**.
La aritmética, las posiciones de las fronteras y los siete invariantes de §7.2 viven en el
motor nativo (`dc_pyo3.Engine`, crate `dc_descriptors`), que tiene sus propios hilos.

```text
  L2 (50 events.parquet) ─ pool de E/S ─► BoundaryFeed ─┐ fronteras, por delante de cada row group
       └─ tap: huella de las claves de cada row group (el esqueleto)
  L1 (consolidated) ─ read_row_groups(R) ─► push ───────┤
                                                        ▼
                                                  motor nativo (hilos, ítems (row group, θ))
                                                        │ pop_sealed
                                            Collector ──┴─► SealedWriters (W hilos, cola por θ)
                                                                   ▼
                                                        FamilyWriter de cada θ ─► commit
```

Un row group de L1 se empuja cuando hay lugar: a lo más `inflight` (K) row groups anclan sus
ticks en el motor, los que esperan escribirse no pasan de un tope y los eventos entregados que
aún no cerraron no pasan de `inflight_bytes` (ITSC-372: la memoria crece con los eventos en
vuelo, no con los row groups); el lector trae `readers` (R) row groups por delante.

**El lote es un tramo, no un row group (ITSC-373).** El tope de bytes se mira antes de empujar
y no acota lo que entra de a uno: un row group de un mes denso trae más eventos que el tope.
Cada row group de L1 se parte en tramos contiguos de a lo más `lot_ticks` ticks, con
`lot_ticks = L3_LOT_EVENTS / densidad` y la densidad del mes (eventos de los θ por tick de L1)
sacada de los pies de L2 y de L1; el motor recibe cada tramo como un row group más, con
`ids[a:b]` y `column.slice(a, b - a)` sobre los mismos buffers (sin copia). Un mes poco denso
no se parte. Antes de cada `push`, `BoundaryFeed.cover(high)` entrega al motor
las fronteras de L2 que ese tramo toca, y no más: el motor suelta cada lote cuando sus
eventos cierran, así que lo retenido es O(lote + eventos abiertos), no O(mes). El orden de
los θ y de los tramos no cambia un bit de la salida: el motor deja cada fila en la casilla
de su evento y sella los row groups de salida de cada θ en orden.

**Entrada de los θ en dos tramos (ITSC-365).** El primer tramo, una tarea por θ en el pool de
metadatos (ITSC-369), abre `events.parquet` (si falta, `l2_missing`), comprueba sus tipos y arranca la lectura
anticipada de sus fronteras; de ahí salen el pie del archivo y, con él, los tamaños de row
group que el constructor del motor pide de los 50 θ. El segundo tramo (la compuerta de
carry-over del mes y del anterior, con la huella del mes, y la apertura del `FamilyWriter` con
el esqueleto en RAM que deja `L2Events`) corre en el mismo pool mientras el hilo principal
construye el motor y espera el pie de L1. La compuerta lee también la huella que L2 publicó
(`content_hash.json`): el linaje no se calcula aquí (ITSC-368). El orquestador espera los
carry-overs antes del primer `push` (la conciliación anota con ellos los ids que va a contar)
y los escritores solo
cuando necesita el primero: los row groups sellados los esperan (`_LateWriter`) y el
orquestador los reúne todos antes de conciliar y publicar. Un fallo al abrir un escritor
detiene la unidad en el siguiente `push`, no al final.

Cada archivo de L2 se lee una vez: los mismos lotes alimentan al motor y a la comprobación de
las claves del esqueleto. El carry-over se lee una vez. El linaje (`l2_events_content_hash` y
`l2_carry_over_content_hash`) es el que L2 publicó en `content_hash.json`: se lee, no se
recalcula, y si falta la unidad falla con `l2_lineage_missing`.

**El pool de metadatos (ITSC-369).** Abrir `events.parquet`, el carry-over y la huella, abrir los
escritores, pedir el pie de L1 y publicar son esperas de red de un viaje por archivo: con 50 θ son
≈ 200 viajes antes del primer row group y 50 después. Corren en un pool propio (`L3_META_WORKERS`,
`DEFAULT_META_WORKERS`), de ancho fijo y sin relación con los vCPU, que no comparte hilos con las
lecturas de datos de L2 (`BatchStream`, en el pool de E/S): la compuerta no hace cola detrás de
ellas. Se descartó arrancar la lectura del primer row group de L1 durante la compuerta (TRD-L3
§8.1).

Atómico por archivo: nada se publica hasta que todo el mes se resumió y concilió. Con
`threads=1` no hay pool de E/S ni de metadatos: la compuerta, la apertura, la conciliación y la
publicación van en serie en el hilo principal (los hilos del motor y del lector no se apagan).
"""

import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, ExitStack, closing, nullcontext
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import dc_pyo3
import numpy as np
import pyarrow as pa
from dc_frames import (
    FamilySkeletonMismatch,
    FamilyWriter,
    FrameBoundaryError,
    FramesInputError,
    family_path,
    l2_path,
)
from dc_frames.lake import (
    L1,
    EventFile,
    Month,
    month_of,
    month_ordinal,
    open_parquet,
)

from l3_dc_descriptors import native
from l3_dc_descriptors.boundaries import (
    BOUNDARY_ROW_BYTES,
    EVENT_FILE_COLUMNS,
    BatchStream,
    L2Events,
    check_types,
)
from l3_dc_descriptors.cpu import cpu_limit
from l3_dc_descriptors.errors import L2StateInconsistent, SkeletonMismatch, month_text
from l3_dc_descriptors.extended import (
    BREAKEVEN_VERIFY_BYTES,
    BreakevenEvents,
    breakeven_path,
)
from l3_dc_descriptors.frontier import row_group_sizes
from l3_dc_descriptors.l2 import (
    EVENTS,
    read_carry_over,
    read_lineage,
    require,
)
from l3_dc_descriptors.outputs import POLL_S, Collector, SealedWriters
from l3_dc_descriptors.reconcile import (
    L1Month,
    Reconciliation,
    first_reference_bound,
    reconcile,
)
from l3_dc_descriptors.schema import (
    BREAKEVEN_FAMILY,
    BREAKEVEN_SCHEMA,
    BREAKEVEN_STATE_VERSION,
    FAMILY,
    FIT_FAMILY,
    FIT_SCHEMA,
    FIT_STATE_VERSION,
    PATH_FAMILY,
    PATH_SCHEMA,
    PATH_STATE_VERSION,
    SILENCE_US,
    SPECTRUM_BANDS,
    SPECTRUM_BUDGET_TICKS,
    SPECTRUM_FAMILY,
    SPECTRUM_N_MIN,
    SPECTRUM_SCHEMA,
    SPECTRUM_STATE_VERSION,
    SPECTRUM_WINDOW,
    STATE_VERSION,
    SUMMARIES_SCHEMA,
    cost_scaled,
    cost_text,
)
from l3_dc_descriptors.timing import Phases, Stage

logger = logging.getLogger(__name__)

DEFAULT_KEY = ("binance", "spot", "BTCUSDT")
_THETA_SCALE = Decimal("1e-8")
# Hilos del pool de E/S por vCPU efectivo: la espera de red de la lectura de las fronteras de L2
# y de la conciliación de cada θ se solapa con la de otros (ITSC-360). La entrada, los escritores
# y la publicación van en el pool de metadatos (ITSC-369).
THREADS_PER_CORE = 3
# Hilos del pool de metadatos (ITSC-369): abrir `events.parquet`, `carry_over.parquet` y la huella,
# abrir los escritores, el pie de L1 y publicar son esperas de red de un viaje cada una, no CPU, así
# que su ancho no depende de los vCPU. Un θ de la compuerta cuesta cuatro viajes (los `events`,
# el carry-over del mes y del anterior, la huella): con 50 θ son 200 por unidad y con un viaje de
# 50 ms 10 s en serie, 1,3 s con 8 hilos y 0,7 s con 16. El tope acota los hilos y las conexiones
# abiertas a la vez contra GCS.
DEFAULT_META_WORKERS = 16
MAX_META_WORKERS = 64
# Lectores de L1 (R), row groups en vuelo en el motor (K) y escritores (W). Ley de Little
# (ITSC-363): con el motor al 95 % la unidad consume ≈ 1 row group por segundo y con
# `pre_buffer` una lectura tarda ≈ 0,6 s, así que dos lectores bastan; K = 4 deja uno en
# cómputo, dos por terminar y uno por empezar.
DEFAULT_READERS = 2
DEFAULT_INFLIGHT = 4
DEFAULT_WRITERS = 12
# Row groups de salida sellados que esperan escribirse, por escritor, antes de dejar de
# empujar row groups nuevos: acota lo sellado que se acumula en RAM si escribir se atrasa. El
# tope total es `PENDING_PER_WRITER × W` y cada row group sellado pesa ≈ 8 MiB (256 B por
# evento × ≈ 34 000 eventos): con W = 12 y 3 son 36 ≈ 290 MiB, lo mismo que 8 con W = 4 (32 ≈
# 260 MiB). Con 8 y W = 12 serían 96 ≈ 770 MiB, y T4b (W = 12) ya pagó +467 MiB sobre T4
# (2 331 contra 1 864).
PENDING_PER_WRITER = 3
# Bytes que cuesta un evento abierto, por familia (ITSC-407): el estado que el motor guarda de él
# más sus diez columnas de fronteras de L2, que retiene hasta cerrarlo (`BOUNDARY_ROW_BYTES`, 97 B).
# Una sola cifra para todas cobraba a A y a T lo que cuesta S. La fuente de verdad de A y T son los
# `size_of` del test de `shared/dc_descriptors/src/engine.rs`; la de S es `ENGINE_SCHEMA`, que no es
# un `size_of` (`Partial<EventAcc>`, el almacén de S, mide 272 B). `test_l3_event_bytes.py` comprueba
# que estas constantes coinciden con ellos.
#  - `summaries` (S): la fila de salida (las 18 columnas de `ENGINE_SCHEMA`, 240 B): 337 B.
#  - `fit` (A): `Partial<FitAcc>`, 672 B: 769 B.
#  - `path` (T): una `Run` de `Runs`, 272 B: 369 B. T guarda una `Run` por cada tramo suelto de un
#    evento que cruza row groups (fusión ordenada, ADR-L3-17), así que su estado no es fijo: la
#    cifra toma una corrida por evento y es una cota inferior declarada.
#  - `spectrum` (F): una `SpectrumRun` (120 B) más las fronteras: 217 B por evento abierto, y además
#    `SPECTRUM_RETURN_BYTES` (4 B, un `f32`) por cada retorno guardado en sus búferes
#    (ADR-L3-19). Esa parte no es una constante: es `Engine.buffered_ticks()` y `_unclosed` la suma
#    aparte; `EVENT_BYTES[spectrum]` es solo el costo fijo.
#  - `breakeven` (L2e): una `BreakevenRun` (80 B: los 64 B de `BreakevenAcc` más los ordinales de la
#    corrida), 177 B por evento abierto. Como T, guarda una por cada tramo suelto de un evento que cruza
#    row groups: la cifra toma una por evento y es una cota inferior declarada. No crece con los ticks
#    del evento: el estado es fijo por tramo. `_unclosed` suma aparte `BREAKEVEN_VERIFY_BYTES` (49 B) por
#    evento, lo que la verificación anota de L2; `EVENT_BYTES[breakeven]` es solo el costo del motor.
FIT_STATE_BYTES = 672
PATH_STATE_BYTES = 272
SPECTRUM_STATE_BYTES = 120
SPECTRUM_RETURN_BYTES = 4
BREAKEVEN_STATE_BYTES = 80
EVENT_BYTES = MappingProxyType(
    {
        FAMILY: sum(width for _, width, _ in native.ENGINE_SCHEMA) + BOUNDARY_ROW_BYTES,
        FIT_FAMILY: FIT_STATE_BYTES + BOUNDARY_ROW_BYTES,
        PATH_FAMILY: PATH_STATE_BYTES + BOUNDARY_ROW_BYTES,
        SPECTRUM_FAMILY: SPECTRUM_STATE_BYTES + BOUNDARY_ROW_BYTES,
        BREAKEVEN_FAMILY: BREAKEVEN_STATE_BYTES + BOUNDARY_ROW_BYTES,
    }
)
# Tope de bytes de eventos entregados al motor que aún no cerraron (ITSC-372): lo que la unidad
# retiene crece con los eventos en vuelo, no con los row groups, y un mes denso (2017-12:
# 4,5 M de eventos por row group) llena el motor con K = 4 aunque solo haya tres. 768 MiB son
# ≈ 2,4 M de eventos de S (337 B), ≈ 1,0 M de A (769 B) y ≈ 2,2 M de T (369 B): cabe el row group de
# un mes normal (≈ 0,6 M de eventos) con varios por delante, y un mes denso entra de a uno.
DEFAULT_INFLIGHT_BYTES = 768 << 20
# Eventos que cabe en un tramo (ITSC-373). El tope de arriba no acota lo que entra de a uno: un
# row group de L1 de un mes denso (2017-12: 5,76 M de eventos en ≈ 0,94 M de ticks) pasa solo
# del tope. Cada row group se parte en tramos de a lo más N ticks, con N = LOT_EVENTS / densidad
# del mes (eventos por tick), así que un tramo trae ≈ LOT_EVENTS eventos con cualquier densidad.
# 1 M de eventos de S son ≈ 337 MB de casillas abiertas y fronteras (EVENT_BYTES[family]), bajo el tope por
# defecto con holgura. ITSC-375 probó 2,5 M para ahorrar CPU y midió lo contrario: 2017-12 subió de
# 2 681 a 2 802 MiB de pico y 2018-01 de 2 987 a 3 272 MiB con la misma CPU (55,9 contra 56,5 s;
# 103,6 contra 104,3 s), porque con 2,5 M conviven dos tramos en el motor y los eventos abiertos
# suben de 3,3 M a 4,4 M. Vuelve a 1 M (ITSC-376). Si el corte en tramos cuesta CPU lo dice el A/B
# de ITSC-376 (misma corrida con `L3_LOT_EVENTS=0`); el +38 % de ITSC-373 no está atribuido.
DEFAULT_LOT_EVENTS = 1_000_000

type Lot = tuple[
    np.ndarray, Sequence[pa.Array], int, bool
]  # ids, columnas, high, before_month

# Por familia: su esquema, su `state_version` y los metadatos del archivo además de ella.
_OUTPUT = MappingProxyType(
    {
        FAMILY: (SUMMARIES_SCHEMA, STATE_VERSION, None),
        PATH_FAMILY: (
            PATH_SCHEMA,
            PATH_STATE_VERSION,
            MappingProxyType({"silence_us": str(SILENCE_US)}),
        ),
        FIT_FAMILY: (FIT_SCHEMA, FIT_STATE_VERSION, None),
        SPECTRUM_FAMILY: (
            SPECTRUM_SCHEMA,
            SPECTRUM_STATE_VERSION,
            MappingProxyType(
                {
                    "n_min": str(SPECTRUM_N_MIN),
                    "bands": str(SPECTRUM_BANDS),
                    "window": SPECTRUM_WINDOW,
                    "budget_ticks": str(SPECTRUM_BUDGET_TICKS),
                }
            ),
        ),
        # El `cost` de cada unidad se agrega al abrir el escritor: no es una constante.
        BREAKEVEN_FAMILY: (BREAKEVEN_SCHEMA, BREAKEVEN_STATE_VERSION, None),
    }
)


@dataclass(frozen=True, slots=True)
class ThetaResult:
    """Lo que la unidad dejó de un θ: su archivo, sus filas, su hash, su conciliación y el
    `content_hash` de las dos entradas de L2 que usó (el linaje de `summaries_summary`, tal
    como L2 lo publicó).
    """

    path: str
    rows: int
    content_hash: str
    reconciliation: Reconciliation | None
    l2_events_content_hash: str
    l2_carry_over_content_hash: str
    # Ticks de los eventos cerrados y los que eran de meses anteriores, del motor.
    closed: int = 0
    before_month: int = 0
    # `spectrum`: los eventos de este θ sobre el presupuesto, `(confirm_agg_trade_id, ticks)` en
    # orden de evento (ADR-L3-19); vacío en las demás familias.
    over_budget: tuple[tuple[int, int], ...] = ()


def ordered[T, R](
    pool: ThreadPoolExecutor | None, fn: Callable[[T], R], items: Iterable[T]
) -> list[R]:
    """`fn` de cada item, en el pool y devuelto en el orden de `items`.

    Sin `pool`, en serie en este hilo y se detiene en el primer error. Con `pool`, espera
    a todas las tareas y relanza el error del primer item que falló en el orden de
    `items`: el mismo que lanzaría el bucle en serie.
    """
    if pool is None:
        return [fn(item) for item in items]
    futures = [pool.submit(fn, item) for item in items]
    wait(futures)
    return [future.result() for future in futures]


def _workers(requested: int | None, thetas: int) -> int:
    """Hilos del pool de E/S: lo pedido o, por defecto, `THREADS_PER_CORE` por vCPU efectivo
    (redondeado hacia arriba); nunca más que θ.
    """
    if requested is None:
        requested = max(1, math.ceil(THREADS_PER_CORE * cpu_limit().cores))
    return min(requested, thetas)


def _meta_workers(requested: int | None, thetas: int) -> int:
    """Hilos del pool de metadatos: lo pedido o `DEFAULT_META_WORKERS`; nunca más que θ.

    Cada tramo de la entrada y de la salida es una tarea por θ, así que más hilos que θ no
    solapan nada.
    """
    return min(DEFAULT_META_WORKERS if requested is None else requested, thetas)


def _engine_threads(requested: int | None) -> int:
    """Hilos del motor: lo pedido o, por defecto, los vCPU efectivos (redondeado al entero
    más cercano: con 3,95 vCPU medidos son 4, no un hilo más que cores).
    """
    if requested is None:
        requested = max(1, round(cpu_limit().cores))
    return requested


def theta_pool(threads: int) -> AbstractContextManager[ThreadPoolExecutor | None]:
    """El pool de E/S de `threads` hilos para un `with`, o `None` (todo en serie) con uno."""
    if threads <= 1:
        return nullcontext()
    return ThreadPoolExecutor(threads, thread_name_prefix="l3-theta")


def meta_pool(workers: int) -> ThreadPoolExecutor:
    """El pool de metadatos de `workers` hilos para un `with`: solo esperas de red."""
    return ThreadPoolExecutor(workers, thread_name_prefix="l3-meta")


def _theta(value: Decimal | str) -> Decimal:
    theta = Decimal(value).quantize(_THETA_SCALE)
    if theta != Decimal(value):
        raise ValueError(f"θ {value} no cabe en 8 decimales, que es la partición de L2")
    return theta


def _inconsistent(error: FrameBoundaryError, month: Month) -> L2StateInconsistent:
    """El `FrameBoundaryError` del lector como `l2_state_inconsistent` (§9.2).

    El θ, el campo y los dos valores salen de los atributos del error; el mensaje
    completo viaja en `details["message"]`.
    """
    result = L2StateInconsistent.mismatch(
        error.theta, month, error.field, error.got, error.wanted
    )
    result.details["message"] = str(error)
    return result


def _open_all[T: AbstractContextManager](
    pool: ThreadPoolExecutor | None,
    stack: ExitStack,
    make: Callable[[int], T],
    positions: Sequence[int],
) -> list[T]:
    """Abre `make(posición)` de cada θ en el pool y registra el `__exit__` de cada uno en
    `stack`, para que se cierren con la excepción que los alcance.

    `make` devuelve el objeto ya abierto. Si alguno falla, los que sí se abrieron se
    cierran antes de relanzar el primer error.
    """
    opened: list[T] = []

    def one(position: int) -> T:
        item = make(position)
        opened.append(item)
        return item

    try:
        items = ordered(pool, one, positions)
    except BaseException as error:
        for item in reversed(opened):
            item.__exit__(type(error), error, error.__traceback__)
        raise
    for item in items:
        stack.push(item)
    return items


def _submit[T](
    pool: ThreadPoolExecutor | None, fn: Callable[..., T], *args
) -> Future[T]:
    """`fn(*args)` en el pool; sin pool, ahora mismo y en este hilo, ya resuelto."""
    if pool is not None:
        return pool.submit(fn, *args)
    future: Future[T] = Future()
    try:
        future.set_result(fn(*args))
    except BaseException as error:  # noqa: BLE001 - sale en `result()`, como con pool
        future.set_exception(error)
    return future


class _Input:
    """Lo que la entrada de un θ deja abierto y leído.

    `file` es su `events.parquet`; `events`, lo que se sacó de él al leerlo (el esqueleto);
    `stream`, sus lotes de fronteras, ya en lectura anticipada. Esos tres salen del primer
    tramo. El segundo los deja en dos futuros: `gate`, la compuerta de entrada (§9.2), cuyo
    resultado el orquestador vuelca en `carry`, `lineage` y
    `previous_direction`, y `writer`, el `FamilyWriter` abierto. Como context manager cierra,
    en este orden, la lectura anticipada, el escritor (que descarta el temporal si no hubo
    `commit`) y el archivo.
    """

    __slots__ = (
        "carry",
        "events",
        "file",
        "gate",
        "lineage",
        "previous_direction",
        "stream",
        "writer",
    )

    def __init__(self) -> None:
        self.gate: Future | None = None
        self.writer: Future[FamilyWriter] | None = None

    def __exit__(self, *exc) -> None:
        try:
            self.stream.close()
        finally:
            try:
                _close_writer(self.writer, exc)
            finally:
                self.file.close()


def _close_writer(opening: Future[FamilyWriter] | None, exc: tuple) -> None:
    """Cierra el `FamilyWriter` que se abre en el pool: lo cancela si no empezó, y si no, espera
    a que termine y lo cierra (si no se abrió, `_open_writer` ya limpió).
    """
    if opening is None or opening.cancel():
        return
    if opening.exception() is None:
        opening.result().__exit__(*exc)


class _LateWriter:
    """El escritor de un θ cuya apertura puede no haber terminado: espera a que termine.

    `SealedWriters` solo pide `write_row_group`; el primer row group sellado de un θ llega
    mucho después de que su archivo se abrió, así que la espera casi nunca existe.
    """

    __slots__ = ("_opening",)

    def __init__(self, opening: Future[FamilyWriter]) -> None:
        self._opening = opening

    def write_row_group(self, batch) -> None:
        self._opening.result().write_row_group(batch)


def _open_events(l2_root: str, key, month: Month, text: str) -> EventFile:
    """`events.parquet` del θ con las columnas que se usan; si falta, `l2_missing` (§9.2)."""
    path = l2_path(l2_root, key, text, month)
    try:
        return EventFile(
            path, f"L2 del θ {text} en {month_text(month)}", EVENT_FILE_COLUMNS
        )
    except FramesInputError:
        require(path, text, month, EVENTS)  # lanza `L2InputMissing` si el archivo falta
        raise


def _open_writer(
    l3_root: str,
    key,
    month: Month,
    text: str,
    skeleton: L2Events,
    family: str,
    budget_ticks: int = SPECTRUM_BUDGET_TICKS,
    extended_root: str | None = None,
    cost: str | None = None,
):
    """El `FamilyWriter` de la familia del θ, ya abierto (su temporal creado).

    `breakeven` escribe en su raíz propia, bajo `cost=<c>`, y declara `cost` en el pie.

    El esqueleto en RAM es el mismo en las tres familias: `path.parquet` y `fit.parquet` repiten
    el de `summaries.parquet`, que repitió el de `events.parquet` al escribirse (la compuerta
    comprueba sus filas por row group, `_skeleton_gate`).
    """
    schema, version, metadata = _OUTPUT[family]
    if family == SPECTRUM_FAMILY:
        # El presupuesto con que corre la unidad, que es el del archivo (decisión 7).
        metadata = MappingProxyType({**metadata, "budget_ticks": str(budget_ticks)})
    if family == BREAKEVEN_FAMILY:
        path = breakeven_path(str(extended_root), key, str(cost), text, month)
        metadata = MappingProxyType({"cost": str(cost)})
    else:
        path = family_path(l3_root, key, text, month, family)
    writer = FamilyWriter(
        path,
        schema,
        version,
        skeleton,
        metadata=metadata,
    )
    try:
        return writer.__enter__()
    except BaseException as error:
        writer.__exit__(type(error), error, error.__traceback__)
        raise


def _enter_theta(
    pool: ThreadPoolExecutor | None,
    phases: Phases,
    l2_root: str,
    key: tuple[str, str, str],
    month: Month,
    theta: Decimal,
    text: str,
    cost: int | None = None,
) -> _Input:
    """El primer tramo de la entrada de un θ: su `events.parquet`, abierto y en lectura.

    En orden: abrir `events.parquet` (si falta, `l2_missing`), comprobar los tipos de L2,
    preparar lo que se saca de él al leerlo (`L2Events`) y arrancar la lectura anticipada de
    las fronteras. Un fallo cierra el archivo y se relanza. La compuerta de carry-over y el
    escritor son el segundo tramo (`_read_gate`, `_open_writer`).
    """
    item = _Input()
    with phases.events_open.task():
        item.file = _open_events(l2_root, key, month, text)
    try:
        with phases.frontier.task():
            check_types(item.file)
            item.events = (
                L2Events(item.file, theta)
                if cost is None
                else BreakevenEvents(item.file, theta, cost)
            )
            item.stream = BatchStream(item.file, pool, phases.read, tap=item.events.tap)
    except BaseException:
        item.file.close()
        raise
    return item


def _read_gate(
    l2_root: str,
    key: tuple[str, str, str],
    month: Month,
    series_start: Month,
    text: str,
):
    """La compuerta de entrada de un θ (§9.2): el carry-over del mes, la dirección del
    anterior (0 en el primer mes de la serie, que no tiene anterior) y la huella que L2
    publicó del mes. La huella va al final: un archivo que falta se reporta antes que ella.
    """
    carry = read_carry_over(l2_root, key, text, month)
    previous = (
        0
        if month == series_start
        else read_carry_over(
            l2_root, key, text, month_of(month_ordinal(month) - 1)
        ).direction
    )
    return carry, read_lineage(l2_root, key, text, month), previous


def _skeleton_gate(
    l2_root: str,
    l3_root: str,
    key: tuple[str, str, str],
    month: Month,
    text: str,
    row_groups: list[int],
    family: str,
):
    """La compuerta de entrada de las familias T y A de un θ (§7.3, §9.2): `summaries.parquet`
    del mes existe y sus filas por row group son las de `events.parquet`, y la huella de L2.

    Devuelve lo mismo que `_read_gate`; T y A no concilian ticks, así que no leen carry-overs
    (`carry` es `None` y la dirección previa, 0). Sin `summaries.parquet` falla con
    `FramesInputError`: la CLI no lanza el mes sin él, así que solo ocurre si desaparece
    entre el listado y la unidad.
    """
    path = family_path(l3_root, key, text, month, FAMILY)
    with closing(open_parquet(path, f"{FAMILY}.parquet del θ {text}")) as skeleton:
        sizes = row_group_sizes(skeleton)
    if sizes != row_groups:
        raise SkeletonMismatch(
            text,
            month,
            family,
            f"sus filas por row group no son las de events.parquet: {FAMILY}.parquet "
            f"tiene {len(sizes)} row groups con {sum(sizes)} filas y events.parquet "
            f"{len(row_groups)} con {sum(row_groups)}",
            source=f"{FAMILY}.parquet",
        )
    return None, read_lineage(l2_root, key, text, month), 0


def _await_gates(inputs: Sequence[_Input]) -> None:
    """Espera la compuerta de todos los θ y deja su resultado en cada uno.

    Si alguno falló, relanza el error del primero en el orden de `inputs`, como `ordered`.
    """
    wait([item.gate for item in inputs])
    for item in inputs:
        item.carry, item.lineage, item.previous_direction = item.gate.result()
        item.gate = None


def _require_statistics(file: EventFile, name: str) -> tuple[int, int] | None:
    """El rango de `name` del archivo, o `None` si no tiene filas; sin estadísticas falla."""
    if not any(file.rows):
        return None
    found = file.id_range(name)
    if found is None:
        raise FramesInputError(
            f"{file.path}: el archivo no trae estadísticas de {name}"
        )
    return found


def _check(collector: Collector, sink: SealedWriters, inputs: Sequence[_Input]) -> None:
    """Relanza el error de quien recoge o escribe lo sellado, o de un escritor que no logró
    abrirse, si lo hubo.
    """
    for error in (collector.error, sink.error):
        if error is not None:
            raise error
    for item in inputs:
        if item.writer.done() and (error := item.writer.exception()) is not None:
            raise error


def _unclosed(
    engine: dc_pyo3.Engine, feeds: Sequence[native.BoundaryFeed], family: str
) -> tuple[int, int]:
    """Eventos cuyas fronteras el motor tiene y que aún no cerraron, y los bytes que cuestan.

    Los eventos son los entregados menos el índice del primero que no cerró
    (`Engine.needed`), por θ. Los que `cover` entregó por delante del último row group
    empujado (`BoundaryFeed.ahead`) no tienen casilla todavía y cuestan solo sus fronteras
    (`BOUNDARY_ROW_BYTES`, 97 B); el resto, `EVENT_BYTES[family]` (337 B en S, 769 B en A, 369 B en T,
    que es cota inferior, y 217 B en F: ver `EVENT_BYTES`). En L2e (177 B) se suman además 49 B por evento,
    con casilla o `ahead` (`BREAKEVEN_VERIFY_BYTES`: lo que anota la verificación). En F se suman además los retornos que el
    motor tiene en sus búferes, 4 B cada uno (`Engine.buffered_ticks`, ADR-L3-19). Cota superior de
    lo abierto en S y A.
    """
    events = ahead = 0
    for feed in feeds:
        events += feed.delivered - engine.needed(feed.position)
        ahead += feed.ahead
    ahead = min(ahead, events)
    held = (events - ahead) * EVENT_BYTES[family] + ahead * BOUNDARY_ROW_BYTES
    if family == SPECTRUM_FAMILY:
        held += engine.buffered_ticks() * SPECTRUM_RETURN_BYTES
    elif family == BREAKEVEN_FAMILY:
        # `BreakevenEvents.tap` anota 49 B por evento (también los `ahead`) hasta que se sella.
        held += events * BREAKEVEN_VERIFY_BYTES
    return events, held


def _lot_ticks(lot_events: int, events: int, ticks: int) -> int | None:
    """Ticks de un tramo: `lot_events` entre la densidad del mes (`events / ticks`), al menos 1.

    `None` si el corte está desactivado (`lot_events` 0) o el mes no tiene eventos que
    midan la densidad.
    """
    if lot_events <= 0 or events <= 0 or ticks <= 0:
        return None
    return max(1, lot_events * ticks // events)


def _cut(rg, month: Month, lot_ticks: int | None) -> list[Lot]:
    """Los tramos de un row group de L1, en orden y sin copiar: `ids[a:b]` es una vista de
    NumPy y `column.slice(a, b - a)`, un array de Arrow sobre el mismo buffer.

    Un row group de a lo más `lot_ticks` ticks es un solo tramo. Si no, se parte en
    `ceil(ticks / lot_ticks)` tramos de tamaño casi igual (ninguno pasa de `lot_ticks` y no
    queda una cola diminuta que pague ítems de los 50 θ por pocos ticks).
    """
    before_month = rg.month < month
    ticks = None if lot_ticks is None else len(rg.ids)
    if ticks is None or ticks <= lot_ticks:
        return [(rg.ids, rg.columns, rg.high, before_month)]
    count = -(-ticks // lot_ticks)
    size = -(-ticks // count)
    cuts = [(start, min(start + size, ticks)) for start in range(0, ticks, size)]
    return [
        (
            rg.ids[start:stop],
            tuple(column.slice(start, stop - start) for column in rg.columns),
            int(rg.ids[stop - 1]),
            before_month,
        )
        for start, stop in cuts
    ]


def _push_all(
    engine: dc_pyo3.Engine,
    row_groups,
    feeds: Sequence[native.BoundaryFeed],
    collector: Collector,
    sink: SealedWriters,
    inputs: Sequence[_Input],
    month: Month,
    phases: Phases,
    l1: L1Month,
    family: str = FAMILY,
) -> int:
    """Empuja al motor los tramos de los row groups de L1, cada uno con las fronteras que toca.

    Un tramo es un row group de L1 o una parte contigua de uno (`phases.lot_ticks`, ITSC-373):
    para el motor es un row group más, con su ordinal, su `cover(high)` y la bandera del row
    group de origen. Un row group solo se pide al lector cuando no quedan tramos del anterior
    y hay menos de `inflight` en el motor, pocos sellados sin escribir y menos de
    `inflight_bytes` de eventos abiertos (contrapresión; cada tramo la espera): el lector trae
    por delante a lo más `readers`, así que en RAM hay a lo más `inflight + readers + 1`
    tramos o row groups de L1. Los bytes de eventos son lo que de verdad crece con la densidad
    (ITSC-372): `_unclosed`, con las fronteras que `cover` trae por delante a 97 B (ITSC-376; 81 B antes de ITSC-399), y
    el tramo acota lo que entra de a uno. Con ningún tramo en el motor siempre avanza, y si ese
    solo tramo pasa del tope avisa una vez y sigue.
    `read_s` suma lo que este hilo esperó al lector y a las fronteras de L2. Cada row group
    del mes pasa por `l1.observe` una sola vez, entero y antes de partirse: la conciliación
    cuenta de ahí los ticks hasta sus extremos sin decodificar de nuevo. Devuelve cuántos
    tramos empujó.
    """
    limit = PENDING_PER_WRITER * phases.writers
    source = iter(row_groups)
    lots: deque[Lot] = deque()
    pushed = 0
    warned = False

    def note_returns() -> None:
        # Los retornos guardados suben y bajan entre empujes: se miran tras cada empuje y cada vez
        # que el orquestador pregunta si espera (`unit_timing.inflight_ticks_max`, F).
        if family == SPECTRUM_FAMILY:
            phases.inflight_ticks_max = max(
                phases.inflight_ticks_max or 0, engine.buffered_ticks()
            )

    def held(open_groups: int) -> bool:
        note_returns()
        return (
            open_groups >= phases.inflight
            or sink.pending >= limit
            or (
                open_groups > 0
                and _unclosed(engine, feeds, family)[1] > phases.inflight_bytes
            )
        )

    while True:
        while held(engine.inflight()):
            _check(collector, sink, inputs)
            time.sleep(POLL_S)
        _check(collector, sink, inputs)
        started = time.perf_counter()
        if not lots:
            rg = next(source, None)
            if rg is None:
                phases.read_s += time.perf_counter() - started
                return pushed
            if rg.month == month:
                l1.observe(rg.ids)
            lots.extend(_cut(rg, month, phases.lot_ticks))
            del rg  # los tramos retienen sus buffers hasta que el motor los termine
        ids, columns, high, before_month = lots.popleft()
        for feed in feeds:
            feed.cover(high)
        phases.read_s += time.perf_counter() - started
        alone = engine.inflight() == 0  # el tramo entra a un motor vacío
        native.push(engine, pushed, ids, columns, before_month)
        del ids, columns  # el motor retiene sus buffers hasta terminarlo
        pushed += 1
        phases.lots = pushed
        phases.inflight_max = max(phases.inflight_max, engine.inflight())
        note_returns()
        events, held_bytes = _unclosed(engine, feeds, family)
        phases.inflight_events_max = max(phases.inflight_events_max, events)
        phases.inflight_bytes_max = max(phases.inflight_bytes_max, held_bytes)
        if alone:
            phases.inflight_alone_bytes_max = max(
                phases.inflight_alone_bytes_max, held_bytes
            )
        if alone and held_bytes > phases.inflight_bytes and not warned:
            warned = True
            logger.warning(
                "mes %s: el tramo %d trajo %d eventos abiertos (%d MiB) y pasa solo del tope de "
                "%d MiB (L3_INFLIGHT_BYTES); la unidad avanza",
                month_text(month),
                pushed - 1,
                events,
                held_bytes >> 20,
                phases.inflight_bytes >> 20,
            )


def summarize_month(
    l1_root: str | Path,
    l2_root: str | Path,
    l3_root: str | Path,
    month: Month,
    thetas: Iterable[Decimal | str],
    *,
    series_start: Month,
    provider: str = DEFAULT_KEY[0],
    market: str = DEFAULT_KEY[1],
    asset: str = DEFAULT_KEY[2],
    phases: Phases | None = None,
    threads: int | None = None,
    readers: int | None = None,
    inflight: int | None = None,
    writers: int | None = None,
    engine_threads: int | None = None,
    inflight_bytes: int | None = None,
    lot_events: int | None = None,
    meta_workers: int | None = None,
    family: str = FAMILY,
    extended_root: str | Path | None = None,
    cost: Decimal | str | None = None,
) -> dict[Decimal, ThetaResult]:
    """Escribe el archivo de la `family` del mes para cada θ y devuelve lo que dejó de cada uno.

    `family` es `summaries` (S, `summaries.parquet`), `path` (T, `path.parquet`), `fit` (A,
    `fit.parquet`), `spectrum` (F, `spectrum.parquet`) o `breakeven` (L2e, `breakeven.parquet`).
    `breakeven` exige `cost` (`0 < cost < 1`, exacto a 8 decimales) y `extended_root`, su raíz propia
    (`<raíz>/.../asset=<a>/cost=<c>/theta=<t>/...`); antes de leer nada se validan y se declara `cost`
    en el pie del archivo. Cada row group sellado se verifica contra L2 antes de escribirse
    (`BreakevenEvents.verify`): si falla, la unidad termina con `BreakevenMismatch` y no publica nada.
    T, A, F y L2e corren la misma pasada con su motor
    (T con `SILENCE_US`; F con `SPECTRUM_BUDGET_TICKS`, que declara en los metadatos del archivo y
    cuyos eventos sobre el presupuesto deja en `ThetaResult.over_budget`; A, sin parámetros), repiten el esqueleto de `summaries.parquet` del mes, que debe existir (§7.3),
    y no concilian ticks: ya los conciliaba S.

    Los eventos son los que cierran en `month` (la partición de L2); sus ticks pueden
    estar en meses anteriores de L1, que el lector relee. `series_start` es el primer mes
    de la serie: el único cuyo mes anterior no tiene carry-over de L2.

    Los hilos y los topes son del orquestador y no cambian el resultado: `threads` es el
    pool de E/S (lectura de las fronteras de L2 y conciliación; por defecto
    `THREADS_PER_CORE` × vCPU efectivos, nunca más que θ; con 1 no hay pool y todo
    va en serie), `readers` los row groups de L1 que se leen a la vez (R), `inflight` los
    que pueden anclar sus ticks en el motor (K), `writers` los escritores (W) y
    `engine_threads` los hilos del motor (por defecto los vCPU efectivos) e `inflight_bytes`
    el tope de bytes de eventos abiertos (`DEFAULT_INFLIGHT_BYTES`). `lot_events` es el lote
    en eventos (`DEFAULT_LOT_EVENTS`): cada row group de L1 se parte en tramos que traen a lo
    más esos eventos según la densidad del mes, y 0 desactiva el corte. `meta_workers` es el
    pool de metadatos (compuerta, apertura, pie de L1, escritores y publicación;
    `DEFAULT_META_WORKERS`, nunca más que θ, tope `MAX_META_WORKERS`; sin pool de E/S
    tampoco hay pool de metadatos). Ver el módulo para la cuenta de memoria.

    Atómico por archivo: la unidad comprueba la entrada de L2, resume todos los θ y concilia
    los ticks de cada uno antes de publicar el primero; un error de entrada, de resumen o de
    conciliación (todos son `SummarizeError` o `FramesError`) no deja ningún archivo y borra
    los temporales. Un error del motor en cualquier ítem se convierte en la misma excepción
    tipada que lanzaba el resumidor de Python (`native.to_summarize_error`). Si la
    publicación misma falla en un θ (por ejemplo, el `move` a GCS), los θ ya publicados
    quedan: re-ejecutar el mes los reescribe con el mismo contenido.

    Sin estado: todo lo que la unidad acumula (el motor, los escritores, los tiempos) es
    suyo y muere con ella. `phases`, si se pasa, recibe los segundos de cada fase y la
    configuración con que corrió (ver `timing`).
    """
    phases = phases if phases is not None else Phases()
    started = time.perf_counter()
    l1_root, l2_root, l3_root = str(l1_root), str(l2_root), str(l3_root)
    key = (provider, market, asset)
    values = [_theta(t) for t in thetas]
    if not values or len(set(values)) != len(values):
        raise ValueError("thetas debe traer al menos un θ y sin repetidos")
    if month < series_start:
        raise ValueError(
            f"el mes {month_text(month)} es anterior al inicio de la serie "
            f"{month_text(series_start)}"
        )
    for name, value in (
        ("threads", threads),
        ("readers", readers),
        ("inflight", inflight),
        ("writers", writers),
        ("engine_threads", engine_threads),
        ("inflight_bytes", inflight_bytes),
        ("meta_workers", meta_workers),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} {value} debe ser al menos 1")
    if meta_workers is not None and meta_workers > MAX_META_WORKERS:
        raise ValueError(
            f"meta_workers {meta_workers} pasa del tope {MAX_META_WORKERS}"
        )
    if family not in _OUTPUT:
        raise ValueError(f"familia {family!r}: debe ser una de {sorted(_OUTPUT)}")
    if lot_events is not None and lot_events < 0:
        raise ValueError(f"lot_events {lot_events} debe ser al menos 0")
    if family == BREAKEVEN_FAMILY:
        if cost is None or extended_root is None:
            raise ValueError("breakeven exige cost y extended_root")
        cost_units, cost_label = cost_scaled(cost), cost_text(cost)
    elif cost is not None or extended_root is not None:
        raise ValueError(f"cost y extended_root son solo de {BREAKEVEN_FAMILY!r}")
    else:
        cost_units = cost_label = None
    # T y A no concilian y su esqueleto es el de `summaries.parquet`; solo T lleva silencio.
    follows_summaries = family != FAMILY
    threads = _workers(threads, len(values))
    phases.threads = threads
    # Sin pool de E/S (`threads` 1) todo va en serie: tampoco hay pool de metadatos.
    meta_threads = _meta_workers(meta_workers, len(values)) if threads > 1 else 0
    phases.meta_workers = meta_threads
    phases.readers = DEFAULT_READERS if readers is None else readers
    phases.inflight = DEFAULT_INFLIGHT if inflight is None else inflight
    phases.writers = DEFAULT_WRITERS if writers is None else writers
    phases.engine_threads = _engine_threads(engine_threads)
    phases.inflight_bytes = (
        DEFAULT_INFLIGHT_BYTES if inflight_bytes is None else inflight_bytes
    )
    phases.lot_events = DEFAULT_LOT_EVENTS if lot_events is None else lot_events
    # Se lee aquí y no al importar: el presupuesto es de la unidad y el archivo lo declara.
    budget_ticks = SPECTRUM_BUDGET_TICKS
    if family == SPECTRUM_FAMILY:
        phases.budget_ticks = budget_ticks
        phases.inflight_ticks_max = 0
    texts = [f"{theta:.8f}" for theta in values]

    with ExitStack() as stack:
        pool = stack.enter_context(theta_pool(threads))
        meta = stack.enter_context(meta_pool(meta_threads)) if meta_threads else None
        # El pie de L1 se lee mientras los θ pasan su entrada. Si algún θ falla, el error
        # de L2 sale primero, como cuando la compuerta iba antes que L1: su resultado
        # se pide después de esperar la compuerta de carry-over.
        pending = meta.submit(_open_l1, phases, l1_root, key, month) if meta else None
        if pending is not None:
            stack.callback(_close_l1, pending)

        # Primer tramo de la entrada: el `events.parquet` de los 50 θ abiertos y en lectura,
        # todos en el pool a la vez; si alguno falla se lanza el primero en el orden de
        # `texts`. El orden de entrada es el inverso del cierre: lo último que se abre
        # (hilos, motor) se cierra primero.
        inputs = _open_all(
            meta,
            stack,
            lambda i: _enter_theta(
                pool, phases, l2_root, key, month, values[i], texts[i], cost_units
            ),
            range(len(texts)),
        )
        phases.gate_s += time.perf_counter() - started
        began = time.perf_counter()
        # Segundo tramo, en el pool mientras este hilo construye el motor: la compuerta de
        # carry-over de todos primero, que se espera antes del primer `push`, y después los
        # escritores, que se esperan al escribir el primer row group sellado de cada θ.
        for item, text in zip(inputs, texts, strict=True):
            gate = (
                (
                    _skeleton_gate,
                    l2_root,
                    l3_root,
                    key,
                    month,
                    text,
                    item.events.row_groups,
                    family,
                )
                if follows_summaries
                else (_read_gate, l2_root, key, month, series_start, text)
            )
            item.gate = _submit(meta, _timed, phases.carry_gate, *gate)
        for item, text in zip(inputs, texts, strict=True):
            item.writer = _submit(
                meta,
                _timed,
                phases.writer_open,
                _open_writer,
                l3_root,
                key,
                month,
                text,
                item.events,
                family,
                budget_ticks,
                None if extended_root is None else str(extended_root),
                cost_label,
            )
        # El motor pide los tamaños de row group de los 50 θ, que están en el pie de sus
        # `events.parquet`: no necesita los escritores abiertos.
        built = time.perf_counter()
        engine = native.new_engine(
            values,
            [item.events.row_groups for item in inputs],
            phases.engine_threads,
            family,
            SILENCE_US if family == PATH_FAMILY else 0,
            budget_ticks,
            cost_units or 0,
        )
        stack.callback(engine.close)
        phases.engine_build_s += time.perf_counter() - built
        if phases.sampler is not None:
            # Se registra después de cerrar el motor, así que al salir se suelta antes.
            phases.sampler.inflight = engine.inflight
            stack.callback(setattr, phases.sampler, "inflight", None)
        # La compuerta de carry-over se espera antes que el pie de L1: con L1 ilegible y un
        # carry-over ausente sale el `l2_input_missing` de la compuerta, no el error de L1.
        waited = time.perf_counter()
        _await_gates(inputs)
        phases.carry_wait_s += time.perf_counter() - waited
        waited = time.perf_counter()
        if pending is not None:
            l1 = pending.result()
        else:
            l1 = stack.enter_context(closing(_open_l1(phases, l1_root, key, month)))
        phases.l1_wait_s += time.perf_counter() - waited

        # Dónde empiezan y terminan los eventos de todos los θ, con las estadísticas del
        # pie de L2 (sin leer datos): el primer row group de L1 que se lee es el que
        # contiene la primera referencia y el último, el que contiene el último extremo.
        files = [item.file for item in inputs]
        references = [_require_statistics(f, "reference_agg_trade_id") for f in files]
        extremes = [_require_statistics(f, "extreme_agg_trade_id") for f in files]
        # Los ids hasta los que la conciliación cuenta ticks, con lo que se sabe antes de
        # leer L1; si el motor encuentra otros, `count_up_to` decodifica como siempre.
        if not follows_summaries:
            l1.watch(_reconciliation_targets(inputs, references, extremes))
        # La densidad del mes (eventos de los θ por tick de L1) fija el tramo: con los pies de
        # L2 y de L1, sin leer datos.
        phases.lot_ticks = _lot_ticks(
            phases.lot_events,
            sum(sum(item.events.row_groups) for item in inputs),
            l1.rows,
        )
        feeds = [
            native.BoundaryFeed(engine, position, item.stream, phases.retained)
            for position, item in enumerate(inputs)
        ]
        sink = SealedWriters(
            stack.enter_context(
                ThreadPoolExecutor(phases.writers, thread_name_prefix="l3-write")
            ),
            [_LateWriter(item.writer) for item in inputs],
            values,
            texts,
            month,
            phases.write,
            family,
            [item.events if family == BREAKEVEN_FAMILY else None for item in inputs],
        )
        stack.callback(sink.stop)
        collector = stack.enter_context(Collector(engine, sink))
        phases.setup_s += time.perf_counter() - began

        begun = time.perf_counter()
        try:
            if any(references):
                first = min(r[0] for r in references if r)
                last = max(e[1] for e in extremes if e)
                row_groups = stack.enter_context(
                    closing(
                        L1(l1_root, key, {month: l1.footer}).row_groups(
                            month,
                            month,
                            first,
                            lambda low, high: high >= first and low <= last,
                            readers=phases.readers,
                        )
                    )
                )
                pushed = _push_all(
                    engine,
                    row_groups,
                    feeds,
                    collector,
                    sink,
                    inputs,
                    month,
                    phases,
                    l1,
                    family,
                )
                phases.items = pushed * sum(1 for f in files if any(f.rows))
            # Completa la lectura de L2: el esqueleto de cada archivo cubre todos sus row
            # groups, también los que el motor no pidió. En este hilo y no en el pool: una
            # tarea que espera a `BatchStream` ocuparía el hilo que la lectura necesita.
            for item in inputs:
                _drain(item.stream)
            stats = engine.finish()
            phases.aggregate_s += time.perf_counter() - begun
            phases.engine_busy = engine.busy()
            collector.stop()
            _check(collector, sink, inputs)
            sink.join()
        except dc_pyo3.DescriptorError as error:
            converted = native.to_summarize_error(error, texts, month)
            if converted is error:
                raise
            raise converted from error

        wait([item.writer for item in inputs])
        files = [item.writer.result() for item in inputs]

        begun = time.perf_counter()
        reconciled = ordered(
            pool,
            lambda i: (
                None
                if follows_summaries
                else reconcile(
                    l1,
                    theta=texts[i],
                    month=month,
                    closed=stats[i][1],
                    before_month=stats[i][2],
                    last_extreme=stats[i][4],
                    first_reference=stats[i][3],
                    previous_direction=inputs[i].previous_direction,
                    carry=inputs[i].carry,
                )
            ),
            range(len(values)),
        )
        phases.reconcile_s += time.perf_counter() - begun

        begun = time.perf_counter()
        digests = ordered(
            meta,
            lambda i: _commit(phases, files[i], texts[i], month, family),
            range(len(values)),
        )
        phases.publish_s += time.perf_counter() - begun
        return {
            theta: ThetaResult(
                files[i].path,
                stats[i][0],
                digests[i],
                reconciled[i],
                inputs[i].lineage.events,
                inputs[i].lineage.carry_over,
                stats[i][1],
                stats[i][2],
                sink.over_budget(i),
            )
            for i, theta in enumerate(values)
        }


def _close_l1(pending: Future[L1Month]) -> None:
    """Cierra el `L1Month` que se abrió en el pool, si llegó a abrirse."""
    if pending.exception() is None:  # espera a que termine
        pending.result().close()


def _drain(stream: BatchStream) -> None:
    """Lee los lotes de L2 que el motor no pidió (los que no traen eventos que cierren)."""
    for _ in stream:
        pass


def _reconciliation_targets(inputs, references, extremes) -> list[int]:
    """Los ids hasta los que `reconcile` va a contar ticks: `τ` y la frontera de cada θ.

    Se calculan con las estadísticas del pie de L2 (primera referencia y mayor extremo) en
    lugar de las del motor, que aún no existen. Son los mismos si los extremos de L2 crecen
    con los eventos, como el detector los escribe.
    """
    targets = []
    for item, reference, extreme in zip(inputs, references, extremes, strict=True):
        tau = first_reference_bound(
            item.previous_direction, item.carry, reference[0] if reference else None
        )
        targets.append(tau)
        targets.append(tau if extreme is None else max(tau, extreme[1]))
    return targets


def _commit(
    phases: Phases, writer: FamilyWriter, text: str, month: Month, family: str
) -> str:
    """Publica el archivo del θ y devuelve su `content_hash`."""
    try:
        with phases.commit.task():
            return writer.commit()
    except FamilySkeletonMismatch as error:
        raise SkeletonMismatch(text, month, family, error.detail) from error


def _timed[R](stage: Stage, fn: Callable[..., R], *args) -> R:
    """`fn(*args)` como una ejecución de `stage`."""
    with stage.task():
        return fn(*args)


def _open_l1(phases: Phases, l1_root: str, key, month: Month) -> L1Month:
    """El pie de L1 del mes, como una ejecución de `phases.l1_footer`."""
    with phases.l1_footer.task():
        return L1Month(l1_root, key, month)
