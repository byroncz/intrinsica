# Contratos de datos

Índice de los contratos de interfaz entre capas. El contenido de cada
sección lo escriben E1 y E2; por ahora cada una solo enlaza al TRD.

## Salida Parquet de L1

Contrato hacia L2: el Parquet conformado de L1, una partición por mes.
Fuente de diseño: [TRD-L1 §7.2](TRD/l1.md#72-salida--parquet-conformado-de-l1-contrato-hacia-l2).
Fuente en código: `OUTPUT_SCHEMA` en
[`layers/l1_ingest/src/l1_ingest/schema.py`](../layers/l1_ingest/src/l1_ingest/schema.py)
y `write_partition` en
[`layers/l1_ingest/src/l1_ingest/write.py`](../layers/l1_ingest/src/l1_ingest/write.py).
La sobrescritura atómica (`PartitionWriter`) y el hash de contenido
(`ContentHasher`, `content_hash`) viven en
[`shared/pyutils`](../shared/pyutils/src/pyutils/) y son los mismos para L1 y L2.
Una prueba (`layers/l1_ingest/tests/test_output_contract_doc.py`) rompe el CI si esta
tabla se desvía del código.

### Esquema

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `agg_trade_id` | int64 | no | Id del trade agregado; clave de orden secundaria |
| `price` | decimal128(18, 8) | no | Precio exacto, escala 8 (ADR-L1-03) |
| `quantity` | decimal128(18, 8) | no | Cantidad exacta, escala 8 (ADR-L1-03) |
| `first_trade_id` | int64 | no | Primer trade individual del agregado |
| `last_trade_id` | int64 | no | Último trade individual del agregado |
| `transact_time` | int64 | no | Momento del trade en microsegundos desde la época (UTC); clave de orden primaria |
| `is_buyer_maker` | bool | no | Si el comprador fue el maker |
| `is_best_match` | bool | no | Si el precio fue el mejor del libro; se conserva del proveedor |

### Invariante de valores

Toda fila del Parquet cumple `price > 0`, `quantity > 0`,
`first_trade_id >= 0` y `last_trade_id >= first_trade_id`. Binance marcó como
inválidos los agg trades duplicados que detectó al auditar su histórico Spot
en abril de 2022, con `price = 0`, `quantity = 0`, `first_trade_id = -1` y
`last_trade_id = -1`, y conservó su `agg_trade_id` y `transact_time`
([changelog de la API Spot, entrada 2022-04-12](https://github.com/binance/binance-spot-api-docs/blob/master/CHANGELOG_CN.md)). No son
transacciones: L1 las descarta antes de escribir y emite
`provider_invalid_marker`. Cualquier otra fila con `price <= 0`,
`quantity <= 0`, `first_trade_id < 0` o `last_trade_id < first_trade_id` hace
fallar la unidad (`price_out_of_range`). Por eso el
Parquet puede tener huecos de `agg_trade_id` solo donde el proveedor los
tenga, nunca por las marcas. Detalle en el runbook
[Marcas de Binance](runbooks/operacion-l1.md#marcas-de-binance).

Además, `agg_trade_id` es único dentro de la partición (TRD-L1 §9.2): L2 (por
posición) y L3 (por valor de id) lo asumen.

### Disposición física

- **Raíz**: una ruta local o `gs://<bucket landing>/l1`. El stack `l1` solo
  tiene acceso bajo el prefijo `l1/`; la ruta hive va debajo.
- **Partición**:
  `<raíz>/provider=<p>/market=<m>/asset=<a>/year=YYYY/month=MM/`, con el mes
  a dos dígitos.
- **Archivo**: `consolidated.parquet` para un mes cerrado;
  `provisional-day=DD.parquet` para un día del mes en curso. El lector
  prefiere `consolidated.parquet` si existe.
- **Formato**: Parquet con compresión ZSTD nivel 3, estadísticas (min/max) por
  columna, un row group por bloque de CSV de 64 MiB (~800k filas) y `sorting_columns`
  (`transact_time`, `agg_trade_id`) en los metadatos. `write_partition`
  rechaza una tabla que no llegue ordenada por esas claves.
- **Sobrescritura atómica**: `pyutils.PartitionWriter` (código en
  [`shared/pyutils`](../shared/pyutils/src/pyutils/parquet.py)) escribe a un temporal
  `.<nombre>.<uuid>.tmp` del mismo directorio (o del mismo prefijo en GCS) y
  `commit` lo renombra sobre el destino: nunca queda un archivo a medias ni
  se toca el anterior si algo falla. En local es `os.replace`; en GCS,
  `fs.move` (copia más borrado). Con el bucket versionado, cada `.tmp`
  borrado por `fs.move` queda como versión no vigente hasta que la regla de
  lifecycle de `landing` lo elimina (`matches_suffix = [".tmp"]`,
  `days_since_noncurrent_time = 1`), en vez de esperar a
  `num_newer_versions`. Esa regla es la mitigación definitiva, no una
  provisional (decisión del arquitecto en ITSC-234): en GCS se acepta que
  cada `commit` deje un `.tmp` no vigente durante un día, más el retraso con
  que GCS ejecuta las acciones de lifecycle, porque la copia dentro del
  mismo bucket no cobra red y el duplicado de un día cuesta centavos.
  Escribir directo sobre el destino en GCS no es alternativa: abortar sin
  llamar a `close()` no basta, porque `ParquetWriter.__del__` y los
  destructores de `GcsOutputStream`/`ObjectWriteStream` finalizan la subida
  igual, y un aborto podía sustituir la partición vigente por un Parquet con
  solo las filas ya escritas. Por eso se mantiene el temporal en ambos
  filesystems. Si
  el proceso muere sin pasar por `__exit__` (SIGKILL por OOM), el temporal
  queda huérfano: los lectores lo ignoran porque su nombre empieza por `.` y
  no es un `.parquet` de la partición, pero sigue vigente (LIVE) y la regla
  de lifecycle nueva solo actúa sobre versiones no vigentes
  (`with_state = "ARCHIVED"`): nunca lo alcanza. Solo una limpieza a mano con
  `gsutil rm` lo retira.
- **Idempotencia**: es contenido idéntico, no bytes idénticos. Se mide con
  `pyutils.content_hash(table)` (o `pyutils.ContentHasher`, que lo calcula lote a lote;
  código en [`shared/pyutils`](../shared/pyutils/src/pyutils/hashing.py)): el
  SHA-256 del esquema más un SHA-256 por columna sobre los bytes de sus
  valores en orden, sin importar el chunking. Se hashea el contenido lógico y
  no el archivo porque el Parquet puede diferir en bytes entre versiones de
  la librería sin que cambien los datos. `ContentHasher` también hashea columnas
  `float64` (camino vectorizado, por los bits de cada valor); `HASHER_VERSION` no sube
  porque ninguna huella publicada tiene columnas `float64`.

### Escribir

```python
from l1_ingest.write import (
    CONSOLIDATED,
    day_filename,
    partition_path,
    write_partition,
)

path = partition_path(
    "gs://<bucket landing>/l1",
    "binance",
    "spot",
    "BTCUSDT",
    2024,
    3,
    CONSOLIDATED,  # o day_filename(15)
)
write_partition(table, path)  # table.schema debe ser OUTPUT_SCHEMA
```

En GCS usa Application Default Credentials; no hay credenciales en código.

## Salida Parquet de L2

Contrato hacia L3: los eventos Directional Change de cada θ, una partición por
θ y mes, el carry-over que encadena un mes con el siguiente y la huella
(`content_hash.json`) de los dos.
Fuente de diseño: [TRD-L2 §7.2](TRD/l2.md#72-salida--eventsparquet-contrato-hacia-l3),
[§7.4](TRD/l2.md#74-carry-over--contrato-y-disposición-física) y
[§7.5](TRD/l2.md#75-content_hashjson--la-huella-publicada-contrato-hacia-l3).
Fuente en código: `EVENTS_SCHEMA` y `CARRY_OVER_SCHEMA` en
[`layers/l2_dc_events/src/l2_dc_events/schema.py`](../layers/l2_dc_events/src/l2_dc_events/schema.py)
y el escritor en
[`layers/l2_dc_events/src/l2_dc_events/write.py`](../layers/l2_dc_events/src/l2_dc_events/write.py).
Una prueba (`layers/l2_dc_events/tests/test_l2_output_contract_doc.py`) rompe el
CI si alguna de las dos tablas se desvía del código.

Todo precio es el entero sin escalar de un `DECIMAL(18,8)` (escala `10⁸`, la
misma que L1) y todo tiempo son microsegundos UTC. Un punto es el trío
precio, tiempo y `agg_trade_id`.

### Esquema de `events.parquet`

Una fila por evento DC confirmado, con sus tres puntos completos.

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `reference_price` | decimal128(18, 8) | no | Precio del extremo que define el arranque del evento (el extremo del evento anterior) |
| `reference_time` | int64 | no | Tiempo de la referencia |
| `reference_agg_trade_id` | int64 | no | `agg_trade_id` de la referencia |
| `confirm_price` | decimal128(18, 8) | no | Precio de confirmación (DCC) según la regla conservadora de empates (ADR-L2-03) |
| `confirm_time` | int64 | no | Tiempo del último tick del grupo de empate; clave de orden del archivo |
| `confirm_agg_trade_id` | int64 | no | `agg_trade_id` del último tick del grupo de empate |
| `extreme_price` | decimal128(18, 8) | no | Precio que cierra el Overshoot; es la `reference_price` del evento siguiente |
| `extreme_time` | int64 | no | Tiempo del extremo; nunca anterior a `confirm_time` |
| `extreme_agg_trade_id` | int64 | no | `agg_trade_id` del extremo; nunca anterior a `confirm_agg_trade_id` |
| `direction` | int8 | no | `1` upturn, `-1` downturn |
| `theta` | decimal128(9, 8) | no | θ del evento; redundante con la partición, para leer sin `hive_partitioning` |

Un Overshoot vacío tiene `extreme_*` igual a `confirm_*`: L3 debe tratar su
duración como cero, no como un dato inválido.

### Esquema de `carry_over.parquet`

Una fila por `(theta, year, month)`: el estado del detector de ese θ al cierre
del mes. El mes siguiente la lee para continuar sin reprocesar ticks.

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `provider` | string | no | Proveedor del dato, redundante con la partición |
| `market` | string | no | Mercado del dato, redundante con la partición |
| `asset` | string | no | Activo del dato, redundante con la partición |
| `theta` | decimal128(9, 8) | no | θ de esta cadena |
| `year` | int32 | no | Año del mes que produjo este estado (se consume desde el mes siguiente) |
| `month` | int32 | no | Mes que produjo este estado (1 a 12) |
| `state_version` | string | no | Versión semver del esquema del estado; si no coincide con la que la imagen sabe leer, el mes siguiente aborta (ADR-L2-08) |
| `direction` | int8 | no | `0` indefinida (aún sin ninguna reversión), `1` upturn, `-1` downturn |
| `ext_high_price` | decimal128(18, 8) | no | Precio del extremo alto vigente |
| `ext_high_time` | int64 | no | Tiempo del extremo alto vigente |
| `ext_high_agg_trade_id` | int64 | no | `agg_trade_id` del extremo alto vigente |
| `ext_low_price` | decimal128(18, 8) | no | Precio del extremo bajo vigente |
| `ext_low_time` | int64 | no | Tiempo del extremo bajo vigente |
| `ext_low_agg_trade_id` | int64 | no | `agg_trade_id` del extremo bajo vigente |
| `has_pending_event` | bool | no | `true` si hay un evento confirmado cuyo extremo aún no se conoce (el caso normal al cierre de un mes) |
| `pending_reference_price` | decimal128(18, 8) | sí | Precio de la referencia del evento pendiente; nulo sin evento pendiente |
| `pending_reference_time` | int64 | sí | Tiempo de esa referencia; nulo sin evento pendiente |
| `pending_reference_agg_trade_id` | int64 | sí | `agg_trade_id` de esa referencia; nulo sin evento pendiente |
| `pending_confirm_price` | decimal128(18, 8) | sí | Precio de la confirmación del evento pendiente; nulo sin evento pendiente |
| `pending_confirm_time` | int64 | sí | Tiempo de esa confirmación; nulo sin evento pendiente |
| `pending_confirm_agg_trade_id` | int64 | sí | `agg_trade_id` de esa confirmación; nulo sin evento pendiente |

### `content_hash.json` (huella publicada)

Un objeto JSON pequeño por `(theta, year, month)`, en la partición de los dos
Parquet, con el `content_hash` lógico de cada uno (ITSC-368,
[ADR-L2-11](TRD/l2.md#611-adr-l2-11--el-productor-publica-su-huella-content_hashjson-junto-a-los-parquet)).
L3 lo lee y lo registra como linaje; no lo recalcula.

| Clave | Tipo | Descripción |
|---|---|---|
| `events_content_hash` | string (SHA-256 hex) | `ContentHasher` sobre `events.parquet`; es el `events_content_hash` de `events_summary` |
| `carry_over_content_hash` | string (SHA-256 hex) | Ídem sobre `carry_over.parquet`; es el `carry_over_content_hash` de `events_summary` |
| `hasher_version` | string | Versión del algoritmo de `ContentHasher` (`pyutils.HASHER_VERSION`); hoy `"1"` |
| `written_at` | string | Momento de escritura, ISO 8601 en UTC (`2026-10-21T15:04:05+00:00`) |

Las cuatro claves son obligatorias, de texto no vacío y no admite otras: si no
se cumple, L3 lo trata como ausente (`l2_lineage_missing`). Si el objeto falta,
la partición no tiene linaje publicado. Fuente en código: `pyutils.lineage`.

### Disposición física

- **Raíz**: una ruta local o `gs://<bucket>/<prefijo>` de eventos.
- **Partición**:
  `<raíz>/provider=<p>/market=<m>/asset=<a>/theta=<t>/year=YYYY/month=MM/`.
  `theta=<t>` es de ancho fijo, `0.` más ocho decimales sin recortar ceros
  (`theta=0.00010000`, `theta=0.05000000`): ordena bien como texto y deja a la
  vista la escala que comparte con el precio.
- **Archivos**: `events.parquet`, `carry_over.parquet` y `content_hash.json`,
  juntos en la partición del mes que los produce. Un evento se escribe en el mes que
  confirma el **evento siguiente**, el que conoce su extremo (ADR-L2-06), no en
  el de su referencia ni necesariamente en el de `extreme_time`. El evento
  que sigue abierto al cierre del mes va al carry-over como
  `has_pending_event` y lo completa el mes que lo resuelve.
- **Formato**: Parquet con compresión ZSTD nivel 3 y estadísticas (min/max) por
  columna. `events.parquet` va ordenado por `confirm_time`
  (`sorting_columns` en los metadatos), en row groups de hasta 32 768 filas:
  se escriben a medida que los eventos cierran, para que la RAM no dependa
  del tamaño del mes. Un θ sin eventos en el mes publica igual un
  `events.parquet` válido con cero filas.
- **Codificación física** (ITSC-290): sin diccionario; las columnas enteras en
  `DELTA_BINARY_PACKED` y los decimales y el texto en `PLAIN`
  (`PartitionWriter(compact_encoding=True)`). Es un detalle físico sin efecto
  en el contrato: ni los tipos, ni los valores, ni el `content_hash` cambian, y
  pyarrow, DuckDB y Polars leen el archivo igual. Solo cambian los bytes (los
  `events.parquet` de 2020-01 pasan de 442 a 258 MB) y lo que cuesta
  codificarlos y decodificarlos. L1 no lo usa.
- **Sobrescritura atómica**: L2 usa el mismo `pyutils.PartitionWriter` que L1 (temporal
  `.<nombre>.<uuid>.tmp` en el mismo directorio o prefijo, y `commit` lo
  renombra sobre el destino). Nunca queda un archivo a medias ni se toca el
  anterior si algo falla; los detalles de GCS están en "Salida Parquet de L1".
  Por θ se publica primero `events.parquet`, luego `carry_over.parquet` y al
  final `content_hash.json`, así que un carry-over presente significa que el
  mes de ese θ está completo y una huella presente, que describe los dos
  archivos. Antes de reescribir una partición se retira su `content_hash.json`:
  si la corrida muere a medias, la partición queda sin linaje y no con uno viejo.
- **Idempotencia**: es contenido idéntico, no bytes idénticos. `pyutils.ContentHasher`
  calcula un SHA-256 del esquema más uno por columna sobre sus valores en orden,
  sin importar cómo se parta la serie en lotes ni en row groups. Re-ejecutar un
  mes con el mismo carry-over de entrada da el mismo `content_hash` en ambos
  archivos de cada θ; el de cada θ queda en el hallazgo `events_summary` y en
  `content_hash.json` (de ahí solo cambia `written_at` al re-ejecutar).
- **Fail-closed**: para un mes que no es el primero de la serie, si falta el
  carry-over del mes anterior o su `state_version` no es la de la imagen, la
  unidad aborta sin escribir ningún evento y emite un hallazgo por θ
  ([ADR-L2-08](TRD/l2.md#68-adr-l2-08--carry-over-faltante-o-de-otra-versión-fail-closed-no-log-and-continue)).
  El primer mes de la serie se declara (`--series-start`), no se infiere.

### Leer

```python
import pyarrow.parquet as pq

events = pq.read_table(
    "<raíz>/provider=binance/market=spot/asset=BTCUSDT"
    "/theta=0.00010000/year=2020/month=01/events.parquet"
)
```

## Salida Parquet de L3

Contrato hacia L4: el resumen por fase de cada evento de L2 (`summaries.parquet`) y,
sobre el mismo esqueleto, la trayectoria de cada fase (`path.parquet`), su forma
(`fit.parquet`) y la energía por banda de sus retornos (`spectrum.parquet`), una fila por evento y θ
en cada archivo, en la misma partición que su fila de L2. Aparte de esas cuatro, una tabla del punto de
equilibrio de cada evento para un costo dado (`breakeven.parquet`, L2e, ITSC-440) que se une con L2. Fuente de diseño:
[TRD-L3 §7.2](TRD/l3.md#72-salida--summariesparquet-contrato-hacia-l4),
[§7.2.1](TRD/l3.md#721-salida--pathparquet-familia-t),
[§7.2.2](TRD/l3.md#722-salida--fitparquet-familia-a),
[§7.2.3](TRD/l3.md#723-salida--spectrumparquet-familia-f),
[§7.2.4](TRD/l3.md#724-salida--breakevenparquet-familia-l2e) y
[§7.3](TRD/l3.md#73-directorio-de-la-capa-y-esqueleto-común). Fuente en código:
`SUMMARIES_SCHEMA`, `PATH_SCHEMA`, `FIT_SCHEMA`, `SPECTRUM_SCHEMA` y `BREAKEVEN_SCHEMA` en
[`layers/l3_dc_descriptors/src/l3_dc_descriptors/schema.py`](../layers/l3_dc_descriptors/src/l3_dc_descriptors/schema.py).
Una prueba (`layers/l3_dc_descriptors/tests/test_l3_contract_doc.py`) rompe el CI
si las tablas se desvían del código.

La fase de confirmación es `(R, C]` y el overshoot, `(C, E]`, con `R`, `C` y `E`
los `agg_trade_id` de referencia, confirmación y extremo de la fila de L2. Las
cantidades y los precios son el entero sin escalar de un `DECIMAL(18,8)`; los
tiempos y las duraciones, microsegundos. `is_buyer_maker = false` suma en
`*_quantity_buy` y `true`, en `*_quantity_sell`.

### Esquema de `summaries.parquet`

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `theta` | decimal128(9, 8) | no | θ del evento; clave, redundante con la partición |
| `confirm_agg_trade_id` | int64 | no | Clave: con `theta` identifica al evento y une con su fila de L2 |
| `c_ticks` | int64 | no | Ticks de la fase de confirmación; al menos 1 |
| `c_quantity_buy` | decimal128(18, 8) | no | Cantidad con agresor comprador en la confirmación |
| `c_quantity_sell` | decimal128(18, 8) | no | Cantidad con agresor vendedor en la confirmación |
| `c_price_max` | decimal128(18, 8) | no | Precio máximo real de la confirmación |
| `c_price_min` | decimal128(18, 8) | no | Precio mínimo real de la confirmación |
| `c_duration` | int64 | no | Último menos primer `transact_time` de la confirmación; 0 si todos comparten el instante |
| `c_vwap` | decimal128(18, 8) | no | `Σ price·quantity / Σ quantity` de la confirmación, half-even a 10⁻⁸ |
| `os_ticks` | int64 | no | Ticks del overshoot; 0 si el overshoot es vacío (`E = C`) |
| `os_quantity_buy` | decimal128(18, 8) | no | Como `c_quantity_buy`, en el overshoot; 0 si está vacío |
| `os_quantity_sell` | decimal128(18, 8) | no | Como `c_quantity_sell`, en el overshoot; 0 si está vacío |
| `os_price_max` | decimal128(18, 8) | sí | Precio máximo del overshoot; nulo si está vacío |
| `os_price_min` | decimal128(18, 8) | sí | Precio mínimo del overshoot; nulo si está vacío |
| `os_duration` | int64 | sí | Duración del overshoot; nula si está vacío |
| `os_vwap` | decimal128(18, 8) | sí | VWAP del overshoot; nulo si está vacío |
| `confirm_instant_ticks` | int64 | no | Ticks de la confirmación con `transact_time = confirm_time`; al menos 1 |
| `confirm_instant_price_best` | decimal128(18, 8) | no | Precio más favorable del instante de confirmación: el máximo en un upturn, el mínimo en un downturn |
| `confirm_instant_price_worst` | decimal128(18, 8) | no | Precio menos favorable del instante: el mínimo en un upturn, el máximo en un downturn |

La cantidad total de una fase no es columna: es `buy + sell` y el resumidor
comprueba al escribir que iguala la suma de `quantity` de sus ticks.

### Disposición física

- **Raíz**: una ruta local o `gs://<bucket>/<prefijo>` de L3.
- **Partición**: la de L2,
  `<raíz>/provider=<p>/market=<m>/asset=<a>/theta=<t>/year=YYYY/month=MM/`, con
  `summaries.parquet` dentro. Una fila va en la partición del mes que cierra su
  evento, la misma de su fila de `events.parquet`.
- **Esqueleto**: las mismas filas que `events.parquet` de la partición, en el
  mismo orden (`confirm_agg_trade_id` ascendente) y con los mismos límites de row
  group: la fila `i` de un archivo es la fila `i` del otro, también por row
  group. Lo exige el escritor de familias de `shared/dc_frames`, que aborta con
  `family_skeleton_mismatch` si no coincide.
- **Formato**: Parquet con ZSTD nivel 3, estadísticas por columna,
  `sorting_columns` por `confirm_agg_trade_id` y sin diccionario (las columnas
  enteras en `DELTA_BINARY_PACKED` y las demás en `PLAIN`). La `state_version`
  del archivo (semver) va en los metadatos del esquema.
- **Sobrescritura atómica e idempotencia**: igual que en L2 (temporal y
  `commit`; `content_hash` de `pyutils` sobre el contenido lógico). Re-ejecutar
  un mes de un θ con las mismas entradas da el mismo `content_hash`.
- **Fail-closed**: la unidad no publica ningún archivo si falta una entrada de
  L2, si L2 contradice a L1 o si no cuadra la conciliación de ticks del mes. La
  publicación es atómica por archivo y secuencial por θ: si falla en uno, los θ ya
  publicados quedan y re-ejecutar el mes los reescribe igual.

### Quién lo escribe y hasta dónde llegó

Lo escribe la imagen `l3_dc_descriptors` (`python -m l3_dc_descriptors --mode
backfill|monthly`, [TRD-L3 §8](TRD/l3.md#8-pipeline-interno-y-modos-de-ejecución)),
con `--family summaries` (la predeterminada), `--family path` (la familia T, ITSC-394), `--family fit` (la familia A, ITSC-400) o `--family spectrum` (la familia F, ITSC-413; el motor es de ITSC-412). La pasada mensual de F es el job `l3-monthly-spectrum` (32 GiB y 8 vCPU, último eslabón de la cadena mensual, ITSC-415). Lee `L3_LANDING_ROOT` (L1) y
`L3_EVENTS_ROOT` (L2), escribe bajo `L3_SUMMARIES_ROOT` y deja sus hallazgos en
`L3_DQ_ROOT`. El catálogo de θ no es de L3: `L3_THETAS_URI` (o `--thetas-uri`) apunta al
mismo objeto `l2/thetas.yaml` que usa L2, y sin él la corrida termina con código 2.

La cadena mensual (workflow de `monthly-close`) corre las cuatro familias en jobs propios y en
este orden: `l3-monthly` (S, `summaries.parquet`), `l3-monthly-path` (T, `path.parquet`,
ITSC-396), `l3-monthly-fit` (A, `fit.parquet`, ITSC-402) y `l3-monthly-spectrum` (F,
`spectrum.parquet`, ITSC-415), cada uno solo si el anterior terminó con código 0. T, A y F repiten
el esqueleto de S, así que S va primero; A y F no leen `path.parquet`, pero la cadena es lineal.
`l3-monthly-spectrum` es el único que no se espera: su fallo no afecta a S, T ni A.

No hay manifiesto de L3: la **frontera** de un θ y una familia, hasta qué mes llegó, sale
del lago. Es el último mes de su serie de `<familia>.parquet` contigua desde `--series-start`
cuyo archivo es válido, es decir, que:

- existe y se lee;
- su esquema es el de la familia (`SUMMARIES_SCHEMA` o `PATH_SCHEMA`), su `state_version` es el
  de la familia en la imagen y la
  estadística de `theta` de cada row group es el θ de la partición;
- tiene las mismas filas por row group que `events.parquet` de L2 del mismo mes.

Se calcula con un listado recursivo de la raíz de L3 y la lectura del pie del archivo de la
frontera; si ese archivo no cumple, la frontera retrocede al mes anterior. Nunca supera la de
L2: un mes sin `events.parquet` y `carry_over.parquet` de L2 no se procesa
(`l2_input_missing`). Por eso cambiar `STATE_VERSION` o el esquema hace que el siguiente
`backfill` reescriba la serie del θ sin `--force`.

La frontera es **por familia**: `path.parquet`, `fit.parquet` y `spectrum.parquet` tienen la suya, y la de una
familia distinta de `summaries` **nunca supera la de `summaries`** del mismo θ, porque repite su
esqueleto. Una corrida de `--family path`, `--family fit` o `--family spectrum` no toca `summaries.parquet` ni el archivo
de la otra familia, y la frontera de `summaries` no mira los de las demás. `--family path`,
`--family fit` y `--family spectrum` solo escriben un mes si `summaries.parquet` de ese `(θ, mes)` existe; si no, el θ sale del rango con `family_skeleton_missing` y la corrida termina con
código 1. La compuerta lee además el pie de `summaries.parquet`: sus filas por row group deben
ser las de `events.parquet` (si no, `family_skeleton_mismatch`). `path`, `fit` y `spectrum` no concilian
ticks ni leen carry-overs: ya lo hizo la pasada de `summaries`.

### Leer

```python
import pyarrow.parquet as pq

summaries = pq.read_table(
    "<raíz>/provider=binance/market=spot/asset=BTCUSDT"
    "/theta=0.00010000/year=2020/month=01/summaries.parquet"
)
```

### Esquema de `path.parquet`

Familia T ([TRD-L3 §7.2.1](TRD/l3.md#721-salida--pathparquet-familia-t)): la
trayectoria de precios, lados y tiempos de cada fase. Tiene las mismas filas, en
el mismo orden y con los mismos row groups que `summaries.parquet` de la
partición, así que se une 1:1 por `(theta, confirm_agg_trade_id)`. Si falta el
`summaries.parquet` del mes, `path.parquet` no se escribe.

Una **fase** es la confirmación `(R, C]` o el overshoot `(C, E]`. En una fase de
`n` ticks, `p_i` es el precio del tick `i`, `t_i` su `transact_time` (µs) y `s_i`
su lado: `+1` si el agresor compró (`is_buyer_maker = false`) y `−1` si vendió.
`p_0` es el **ancla** de la fase y no es un tick de ella: `p_R = reference_price`
de la fila de L2 en la confirmación, y `p_C = confirm_price` en el overshoot;
`p_E = extreme_price`. Los precios son el entero sin escalar de un `DECIMAL(18,8)`.

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `theta` | decimal128(9, 8) | no | θ del evento; clave, redundante con la partición |
| `confirm_agg_trade_id` | int64 | no | Clave: con `theta` identifica al evento y une con su fila de `summaries.parquet` |
| `c_realized_var` | double | no | T-01. `Σ (ln(p_i / p_{i−1}))²` de la confirmación, con el paso del ancla al primer tick; no negativo |
| `os_realized_var` | double | sí | T-02. Lo mismo en el overshoot; nulo si `os_ticks = 0` |
| `c_tortuosity` | double | no | T-03. `Σ\|p_i − p_{i−1}\|` de la confirmación (con el paso del ancla `p_R`) entre `\|p_C − p_R\|`; al menos 1 |
| `os_tortuosity` | double | sí | T-04. `Σ\|p_i − p_{i−1}\|` del overshoot (con el paso del ancla `p_C`) entre `\|p_E − p_C\|`; nulo si `os_ticks = 0` o `p_E = p_C` |
| `c_sign_autocorr` | double | sí | T-05. Autocorrelación de rezago 1 de los lados de la confirmación, centrada con la media de la fase; nula con menos de dos ticks o con todos del mismo lado |
| `os_sign_autocorr` | double | sí | T-06. Lo mismo en el overshoot; nula si `os_ticks = 0`, con un solo tick o con todos del mismo lado |
| `c_max_gap` | int64 | no | T-07. Mayor diferencia de `transact_time` entre ticks consecutivos de la confirmación, en µs; 0 con un solo tick; no pasa de `c_duration` |
| `os_max_gap` | int64 | sí | T-08. Lo mismo en el overshoot, en µs; nulo si `os_ticks = 0` |
| `c_idle_fraction` | double | sí | T-09. Suma de los huecos de la confirmación estrictamente mayores que `silence_us`, entre `c_duration`; nula si `c_duration = 0` |
| `os_idle_fraction` | double | sí | T-10. Lo mismo en el overshoot, entre `os_duration`; nula si `os_ticks = 0` o `os_duration = 0` |
| `c_t25` | double | sí | T-11. `(t* − t_1) / c_duration`, con `t_1` el tiempo del primer tick de la confirmación y `t*` el del primero que alcanza el 25 % del camino de `p_R` a `p_C`; nula si `c_duration = 0` |
| `c_t50` | double | sí | T-12. Lo mismo con el 50 %; nula si `c_duration = 0` |
| `c_t75` | double | sí | T-13. Lo mismo con el 75 %; nula si `c_duration = 0` |

La **regla de nulos** es exacta, nada más es nulo: todas las `os_*` con
`os_ticks = 0`; además `os_tortuosity` con `p_E = p_C`; `c_sign_autocorr` y
`os_sign_autocorr` con menos de dos ticks en la fase o con todos sus ticks del mismo
lado; `c_idle_fraction`, `c_t25`, `c_t50` y `c_t75` con `c_duration = 0` (todos los
ticks de la confirmación en el mismo instante); `os_idle_fraction` con
`os_duration = 0`. Las columnas nunca guardan `±inf` ni `NaN`.

### Fórmulas de `path.parquet`

- **`*_realized_var`.** Cada término es `ln_1p((p_i − p_{i−1}) / p_{i−1})` al
  cuadrado, calculado en `f64`; se cuantiza **una sola vez** a un entero de punto
  fijo (escala 2⁻⁹⁶, `i128`, redondeo al más cercano) y los enteros se suman
  exactos; el `f64` sale una vez, al cerrar (`× 2⁻⁹⁶`). El resultado no depende de
  cómo se partan los ticks en tramos ni del número de hilos. Error absoluto por
  término ≤ 2⁻⁹⁷; error relativo < 10⁻¹⁵ con 10⁷ términos si cada paso es de al
  menos un tick mínimo de precio. Una suma que no cabe en 128 bits es un error de
  fase, nunca un valor truncado.
- **`*_tortuosity`.** El camino `Σ|p_i − p_{i−1}|` (con el paso del ancla) y el
  desplazamiento neto son enteros; hay una sola división `f64`. Siempre vale al menos 1:
  el camino incluye el paso desde el ancla y vale la desigualdad triangular.
- **`*_sign_autocorr`.** Con `S = Σ s_i`, `P = Σ_{i=2..n} s_i·s_{i−1}` y `s_1`, `s_n` el
  primer y el último lado:
  `r = [n²·P − n·S·(2S − s_1 − s_n) + (n − 1)·S²] / [n·(n² − S²)]`. Son enteros
  `i128` y una división `f64`. Alternancia estricta de 4 ticks da −0,75; dos rachas de
  dos ticks dan 0,25; `|r| ≤ 1`. Solo usa los lados de los ticks de la fase.
- **`*_max_gap` y `*_idle_fraction`.** Los huecos son las diferencias de
  `transact_time` entre ticks consecutivos **de la fase** (no incluyen el ancla ni
  ticks de otras fases), así que `c_max_gap ≤ c_duration` y `os_max_gap ≤ os_duration`,
  las de `summaries.parquet`. La fracción es la suma de los huecos mayores que
  `silence_us` entre la duración de la fase, en `[0, 1]`; con `silence_us` mayor que
  `c_duration`, `c_idle_fraction = 0`.
- **`c_t25`, `c_t50`, `c_t75`.** `t*` es el menor `transact_time` de un tick de la
  confirmación que alcanza el `k`·25 % del camino de `p_R` a `p_C`, comparado en
  enteros. Upturn (`direction = 1`): `4·(p − p_R) ≥ k·(p_C − p_R)`, con `k = 1, 2, 3`;
  downturn, el espejo: `4·(p_R − p) ≥ k·(p_R − p_C)`. Valen
  `0 ≤ c_t25 ≤ c_t50 ≤ c_t75 ≤ 1`.

### Metadatos y lectura de `path.parquet`

- **Metadatos del archivo**: `state_version = "1.0.0"` y `silence_us = "10000000"` (10 s
  en µs; los metadatos de Parquet son texto). Cambiar `silence_us` exige una
  `state_version` nueva. No entran en el `content_hash`.
- **Disposición física**: la de `summaries.parquet` (misma partición, ZSTD nivel 3, sin
  diccionario, `sorting_columns` por `confirm_agg_trade_id`, mismos row groups). El
  `content_hash` lo calcula `pyutils.ContentHasher`, que hashea las columnas `double`
  por los bits de cada valor (sin `NaN` ni `inf`, porque L3 no los produce).
- **Quién lo escribe**: la CLI de L3 con `--family path` (ITSC-394), después de la de
  `summaries`: el motor de agregación (`Config.family = path`) calcula las filas y el
  `FamilyWriter` las repite sobre el esqueleto de `summaries.parquet` de la partición, con los
  metadatos de arriba. Su frontera por θ es la de «Quién lo escribe y hasta dónde llegó».
- **Leer**: se une con `summaries.parquet` por `(theta, confirm_agg_trade_id)`; la unión
  es 1:1 y también por posición.

```python
import duckdb

partition = (
    "<raíz L3>/provider=binance/market=spot/asset=BTCUSDT"
    "/theta=0.00010000/year=2020/month=01"
)
con = duckdb.connect()
wide = con.execute(
    f"SELECT * FROM read_parquet('{partition}/summaries.parquet') AS s "
    f"JOIN read_parquet('{partition}/path.parquet') AS p "
    "USING (theta, confirm_agg_trade_id)"
).to_arrow_table()
```

### Esquema de `fit.parquet`

Familia A ([TRD-L3 §7.2.2](TRD/l3.md#722-salida--fitparquet-familia-a)): la forma
de cada fase, en coordenadas normalizadas por los extremos de L2. Tiene las mismas
filas, en el mismo orden y con los mismos row groups que `summaries.parquet` de la
partición, así que se une 1:1 por `(theta, confirm_agg_trade_id)`. Si falta el
`summaries.parquet` del mes, `fit.parquet` no se escribe.

Se miden tres fases: la confirmación `c` (ticks de `(R, C]`), el overshoot `os`
(ticks de `(C, E]`) y el evento `ev` (todos los ticks de `(R, E]`). Cada una tiene un
**ancla** `(t_0, p_0)` y un **cierre** `(t_fin, p_fin)` que salen de la fila de L2:

| Fase | Ancla `(t_0, p_0)` | Cierre `(t_fin, p_fin)` | Instante de `p_prev` |
|---|---|---|---|
| `c` | `(reference_time, p_R)` | `(confirm_time, p_C)` | `confirm_time` |
| `os` | `(confirm_time, p_C)` | `(extreme_time, p_E)` | `extreme_time` |
| `ev` | `(reference_time, p_R)` | `(extreme_time, p_E)` | `extreme_time` |

`p_R = reference_price`, `p_C = confirm_price` y `p_E = extreme_price` (el entero sin
escalar de un `DECIMAL(18,8)`). Un tick `(t, p)` de la fase es el punto
`τ = (t − t_0) / (t_fin − t_0)`, `y = (p − p_0) / (p_fin − p_0)`.

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `theta` | decimal128(9, 8) | no | θ del evento; clave, redundante con la partición |
| `confirm_agg_trade_id` | int64 | no | Clave: con `theta` identifica al evento y une con su fila de `summaries.parquet` |
| `c_slope` | double | sí | A-01. Pendiente de mínimos cuadrados con intercepto de `y` sobre `τ` en la confirmación, en fracción de `p_R` por segundo |
| `os_slope` | double | sí | A-02. Lo mismo en el overshoot; nula si `os_ticks = 0` |
| `ev_slope` | double | sí | A-03. Lo mismo en el evento entero |
| `c_accel` | double | sí | A-04. Coeficiente `a` del ajuste `y = a·τ² + b·τ` sin intercepto en la confirmación |
| `os_accel` | double | sí | A-05. Lo mismo en el overshoot; nula si `os_ticks = 0` |
| `ev_accel` | double | sí | A-06. Lo mismo en el evento entero |
| `c_jump_share` | double | sí | A-07. `(p_fin − p_prev) / (p_fin − p_0)` de la confirmación; vale 1 si ningún tick es anterior a `confirm_time` |
| `os_jump_share` | double | sí | A-08. Lo mismo en el overshoot; nula si `os_ticks = 0` |
| `ev_jump_share` | double | sí | A-09. Lo mismo en el evento entero |

La **regla de nulos** es exacta, nada más es nulo: todas las `os_*` con `os_ticks = 0`;
las `*_slope` con menos de dos ticks en la fase o con todos en el mismo
`transact_time` (o `t_fin = t_0`); las `*_accel`, además, con `t_fin = t_0`, con
`p_fin = p_0`, cuando todos los ticks con `t > t_0` comparten el mismo `t` (la
regresión de dos parámetros no tiene solución) y cuando el sistema normal es
numéricamente singular tras cuantizar (`det ≤ 0`); las `*_jump_share` con `p_fin = p_0`.
Las columnas nunca guardan `±inf` ni `NaN`.

### Fórmulas de `fit.parquet`

- **Momentos.** Por fase: `n`, `Σ τ^k` (k = 1..4), `Σ τ^k·y` (k = 0..2) y `p_prev`.
  Cada término se calcula en `f64`, se cuantiza **una sola vez** a un entero de punto
  fijo (escala 2⁻⁸⁰, `i128`, redondeo al más cercano) y los enteros se suman exactos.
  El resultado no depende de cómo se partan los ticks en tramos ni del número de
  hilos. Error absoluto por término ≤ 2⁻⁸¹. La escala es 2⁻⁸⁰ y no 2⁻⁹⁶ porque en el
  overshoot `|y|` puede llegar a miles. Un término o una suma que no cabe es un error
  de fase (`fit_overflow`), nunca un valor truncado.
- **`p_prev`.** El precio del tick de mayor `(transact_time, agg_trade_id)` entre los
  de la fase con `transact_time` estrictamente anterior al instante de la tabla de
  arriba; `p_0` si no hay ninguno.
- **`*_slope`.** Con `S₁ = Στ`, `S₂ = Στ²`, `Sy = Σy` y `S₁y = Στ·y`:
  `b = (n·S₁y − S₁·Sy) / (n·S₂ − S₁²)`; `slope = b · s · 10⁶ / (p_R · (t_fin − t_0))`
  con `s = p_fin − p_0` y `t_fin − t_0` en µs. Es la pendiente de `p / p_R` contra
  `t` en segundos. Si `p_fin = p_0` se usa `s = p_0` solo en esta cuenta.
- **`*_accel`.** Con `S₃ = Στ³`, `S₄ = Στ⁴` y `S₂y = Στ²·y`:
  `a = (S₂y·S₂ − S₁y·S₃) / (S₄·S₂ − S₃²)`.
- **`*_jump_share`.** `(p_fin − p_prev) / (p_fin − p_0)`.

Los productos de momentos se hacen en enteros de 256 bits exactos; en `f64` quedan
solo la conversión y la división final.

### Metadatos y lectura de `fit.parquet`

- **Metadatos del archivo**: `state_version = "1.0.0"` y ningún otro: la familia no
  tiene parámetros. No entran en el `content_hash`.
- **Disposición física**: la de `summaries.parquet` (misma partición, ZSTD nivel 3, sin
  diccionario, `sorting_columns` por `confirm_agg_trade_id`, mismos row groups). El
  `content_hash` lo calcula `pyutils.ContentHasher`, que hashea las columnas `double`
  por los bits de cada valor (sin `NaN` ni `inf`, porque L3 no los produce).
- **Quién lo escribe**: la CLI de L3 con `--family fit` (ITSC-400), después de la de
  `summaries`: el motor de agregación (`Config.family = fit`) calcula las filas y el
  `FamilyWriter` las repite sobre el esqueleto de `summaries.parquet` de la partición, con
  `state_version` como único metadato. Su frontera por θ es la de «Quién lo escribe y hasta
  dónde llegó».
- **Leer**: se une con `summaries.parquet` por `(theta, confirm_agg_trade_id)`; la unión
  es 1:1 y también por posición.

```python
import duckdb

partition = (
    "<raíz L3>/provider=binance/market=spot/asset=BTCUSDT"
    "/theta=0.00010000/year=2020/month=01"
)
con = duckdb.connect()
wide = con.execute(
    f"SELECT * FROM read_parquet('{partition}/summaries.parquet') AS s "
    f"JOIN read_parquet('{partition}/fit.parquet') AS f "
    "USING (theta, confirm_agg_trade_id)"
).to_arrow_table()
```

### Esquema de `spectrum.parquet`

Familia F ([TRD-L3 §7.2.3](TRD/l3.md#723-salida--spectrumparquet-familia-f)): la energía de los
retornos de cada fase repartida por banda de período (Fourier) y por nivel (Haar). Tiene las
mismas filas, en el mismo orden y con los mismos row groups que `summaries.parquet` de la
partición, así que se une 1:1 por `(theta, confirm_agg_trade_id)`. Si falta el
`summaries.parquet` del mes, `spectrum.parquet` no se escribe.

Las dos fases son la confirmación `c` (ticks de `(R, C]`) y el overshoot `os` (ticks de `(C, E]`).
La serie de una fase de `n` ticks son sus **`n` retornos** `r_k = ln(p_k / p_{k−1})`, con `p_k` el
precio del tick `k` y el primer paso desde el **ancla** `p_0`: `p_R = reference_price` en la
confirmación y `p_C = confirm_price` en el overshoot. Cada registro de F-01 a F-04 trae **siete**
columnas, una por banda o nivel, numeradas de 1 a 7. Al final van dos columnas más, una por fase,
con la ubicación de la energía total (desde `state_version = "1.1.0"`, ITSC-417): F dice cuánta
energía hay en cada ritmo y `c_energy_loc` y `os_energy_loc` dicen en qué parte de la fase se
concentra. Son **30 columnas de datos**.

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `theta` | decimal128(9, 8) | no | θ del evento; clave, redundante con la partición |
| `confirm_agg_trade_id` | int64 | no | Clave: con `theta` identifica al evento y une con su fila de `summaries.parquet` |
| `c_fourier_band_1` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 1 (2 a menos de 4 ticks); nula con menos de 16 retornos en la fase |
| `c_fourier_band_2` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 2 (4 a menos de 8) |
| `c_fourier_band_3` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 3 (8 a menos de 16) |
| `c_fourier_band_4` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 4 (16 a menos de 32) |
| `c_fourier_band_5` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 5 (32 a menos de 64); nula con menos de 32 retornos |
| `c_fourier_band_6` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 6 (64 a menos de 128); nula con menos de 64 retornos |
| `c_fourier_band_7` | double | sí | F-01. Fracción de la energía de los retornos de la confirmación en la banda de período 7 (128 o más); nula con menos de 128 retornos |
| `os_fourier_band_1` | double | sí | F-02. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (banda 1) |
| `os_fourier_band_2` | double | sí | F-02. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (banda 2) |
| `os_fourier_band_3` | double | sí | F-02. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (banda 3) |
| `os_fourier_band_4` | double | sí | F-02. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (banda 4) |
| `os_fourier_band_5` | double | sí | F-02. Lo mismo en el overshoot; nula si `os_ticks = 0` (banda 5); nula con menos de 32 retornos |
| `os_fourier_band_6` | double | sí | F-02. Lo mismo en el overshoot; nula si `os_ticks = 0` (banda 6); nula con menos de 64 retornos |
| `os_fourier_band_7` | double | sí | F-02. Lo mismo en el overshoot; nula si `os_ticks = 0` (banda 7); nula con menos de 128 retornos |
| `c_haar_level_1` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 1; nula con menos de 16 retornos en la fase |
| `c_haar_level_2` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 2 |
| `c_haar_level_3` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 3 |
| `c_haar_level_4` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 4 |
| `c_haar_level_5` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 5; nula con menos de 32 retornos |
| `c_haar_level_6` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 6; nula con menos de 64 retornos |
| `c_haar_level_7` | double | sí | F-03. Fracción de la energía de los retornos de la confirmación en el nivel de Haar 7; nula con menos de 128 retornos |
| `os_haar_level_1` | double | sí | F-04. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (nivel 1) |
| `os_haar_level_2` | double | sí | F-04. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (nivel 2) |
| `os_haar_level_3` | double | sí | F-04. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (nivel 3) |
| `os_haar_level_4` | double | sí | F-04. Lo mismo en el overshoot; nula con menos de 16 retornos en el overshoot (también con `os_ticks = 0`) (nivel 4) |
| `os_haar_level_5` | double | sí | F-04. Lo mismo en el overshoot; nula si `os_ticks = 0` (nivel 5); nula con menos de 32 retornos |
| `os_haar_level_6` | double | sí | F-04. Lo mismo en el overshoot; nula si `os_ticks = 0` (nivel 6); nula con menos de 64 retornos |
| `os_haar_level_7` | double | sí | F-04. Lo mismo en el overshoot; nula si `os_ticks = 0` (nivel 7); nula con menos de 128 retornos |
| `c_energy_loc` | double | sí | Ubicación en el tiempo de la energía total de los retornos de la confirmación, en (0, 1): 0,5 si se reparte pareja, menos si se concentra al inicio de la fase, más si al final; nula con menos de 16 retornos o si todos son cero |
| `os_energy_loc` | double | sí | Lo mismo en el overshoot; nula si `os_ticks = 0`, con menos de 16 retornos o si todos son cero |

Las bandas de período `n/k` (en ticks) son: 1 = [2, 4), 2 = [4, 8), 3 = [8, 16), 4 = [16, 32),
5 = [32, 64), 6 = [64, 128) y 7 = 128 o más.

La **regla de nulos** es exacta, nada más es nulo: todas las columnas de una fase con **menos de 16
retornos** (`n_min = 16`); todas las `os_*` con `os_ticks = 0`; una banda o nivel **sin bins**
(la 5 con menos de 32 retornos, la 6 con menos de 64 y la 7 con menos de 128; es nulo, no cero);
las siete columnas de Fourier de una fase cuyos retornos son todos iguales (energía total 0), y las
siete de Haar si lo son los últimos `2^⌊log₂ n⌋`; la ubicación de una fase solo es nula, además de
las dos primeras reglas, si **todos sus retornos son cero** (`Σ r² = 0`): una fase de retornos
iguales y no nulos deja Fourier y Haar nulos pero sí tiene ubicación, 0,5; y las **30 columnas de
datos** de un evento sobre el presupuesto de ticks (`extreme_agg_trade_id −
reference_agg_trade_id` mayor que `budget_ticks`, 130 000 000), que se decide con la fila de L2
antes de leer un tick y se avisa con `event_over_budget`. Las columnas nunca guardan `±inf` ni
`NaN`; cada fracción está en `[0, 1]`, las bandas no nulas de un registro de una fase suman 1 y
cada ubicación no nula está en `(0, 1)`.

### Fórmulas de `spectrum.parquet`

- **Retornos.** `r = ln(1 + (p − p_ant) / p_ant)` entre ticks consecutivos de la fase (el
  cociente de enteros y `ln_1p`), con el primer paso desde el ancla. Se guardan en `f32` y todo lo
  que sigue se calcula en `f64` sobre los `f32` convertidos.
- **Fourier (F-01, F-02).** La serie se centra (resta de la media), se multiplica por la ventana
  de Hann periódica `0,5 − 0,5·cos(2π·j/n)`, `j = 0..n−1`, y pasa por una FFT exacta de longitud
  `n`. La energía es `|X_k|²` de los bins `k = 1..⌊n/2⌋` (el bin 0 queda fuera) y cada columna es
  la energía de los bins cuyo período `n/k` cae en la banda, entre la energía total de esos bins.
- **Haar (F-03, F-04).** Sobre los últimos `2^⌊log₂ n⌋` retornos de la fase, centrados, la
  transformada de Haar ortonormal (`a' = (x₂ᵢ + x₂ᵢ₊₁)/√2`, `d = (x₂ᵢ − x₂ᵢ₊₁)/√2`). La energía del
  nivel `j` es `Σ d²` en la pasada `j`; los niveles 1 a 6 son las escalas de 2, 4, 8, 16, 32 y 64
  ticks y el séptimo junta las de 128 en adelante. Cada columna es la energía del nivel entre la
  suma de las de todos los niveles.
- **Ubicación de la energía (`c_energy_loc`, `os_energy_loc`).** `Σ t_k·r_k² / Σ r_k²` con
  `t_k = (k − 0,5)/n`, `k = 1..n`, sobre los mismos `n` retornos de la fase, **sin centrar y sin
  ventana**: el centro de masa de `r²` a lo largo de la fase. Con la energía en el primer retorno
  vale `1/(2n)` y en el último, `1 − 1/(2n)`. Se calcula al cerrar la fase, antes de la FFT, con
  dos acumuladores `f64` de suma compensada, sin copiar la serie.
- **Determinismo.** La FFT corre al cerrar el evento, sobre el búfer completo y en un solo hilo
  (`rustfft` con el planificador escalar, sin instrucciones SIMD): el mismo archivo con cualquier
  número de hilos, tamaño de tramo u orden de entrada.

### Metadatos y lectura de `spectrum.parquet`

- **Metadatos del archivo**: `state_version = "1.2.0"`, `n_min = "16"`, `bands = "7"`,
  `window = "hann"` y `budget_ticks = "130000000"` (los metadatos de Parquet son texto). Cambiar
  cualquiera de los cuatro parámetros exige una `state_version` nueva: la `1.1.0` (columnas nuevas:
  las dos ubicaciones) no cambió ninguno, y la `1.2.0` (ITSC-418) sube el presupuesto de 20 M a
  130 M de ticks sin cambiar ningún valor calculado: solo dejan de ser nulos los eventos entre 20 M
  y 130 M de ticks. No entran en el `content_hash`. Un `spectrum.parquet` `1.1.0` o `1.0.0` (28
  columnas de datos) queda detrás de la frontera de F por versión (el `1.0.0`, también por
  esquema), y el backfill lo reescribe.
- **Disposición física**: la de `summaries.parquet` (misma partición, ZSTD nivel 3, sin
  diccionario, `sorting_columns` por `confirm_agg_trade_id`, mismos row groups). El
  `content_hash` lo calcula `pyutils.ContentHasher`, que hashea las columnas `double`
  por los bits de cada valor (sin `NaN` ni `inf`, porque L3 no los produce).
- **Quién lo escribe**: el motor de agregación (`Config.family = spectrum`) calcula las filas y el
  `FamilyWriter` las repite sobre el esqueleto de `summaries.parquet` de la partición, con los
  metadatos de arriba. La CLI de L3 con `--family spectrum` (ITSC-413), después de la de
  `summaries`, corre la unidad y escribe el archivo; `budget_ticks` es el presupuesto con que
  corrió esa unidad. Cada evento sobre el presupuesto deja su fila nula y un hallazgo
  `event_over_budget` (TRD-L3 §9.3), sin fallar la unidad. Su frontera por θ es la de «Quién lo
  escribe y hasta dónde llegó». La pasada mensual de F es el job `l3-monthly-spectrum` (32 GiB y 8 vCPU, último eslabón de la cadena mensual, ITSC-415).
- **Leer**: se une con `summaries.parquet` por `(theta, confirm_agg_trade_id)`; la unión
  es 1:1 y también por posición.

```python
import duckdb

partition = (
    "<raíz L3>/provider=binance/market=spot/asset=BTCUSDT"
    "/theta=0.00010000/year=2020/month=01"
)
con = duckdb.connect()
wide = con.execute(
    f"SELECT * FROM read_parquet('{partition}/summaries.parquet') AS s "
    f"JOIN read_parquet('{partition}/spectrum.parquet') AS f "
    "USING (theta, confirm_agg_trade_id)"
).to_arrow_table()
```

### Esquema de `breakeven.parquet`

Familia L2e ([TRD-L3 §7.2.4](TRD/l3.md#724-salida--breakevenparquet-familia-l2e), ADR-L3-20): para cada
evento, el **punto de equilibrio**, es decir, el primer tick del overshoot que cubre el costo de
operar. No es una propiedad del evento sino de un `cost` (una comisión, externa a L2 y a L3), así que
no entra en `events.parquet` ni en `summaries.parquet`: vive en una tabla aparte que se une con L2 por
`(theta, confirm_agg_trade_id)`. Una fila por evento, en el mismo orden y con los mismos row groups
que `events.parquet` de L2 del `(θ, mes)`. Los archivos de L2 y de L3 no cambian. **Estado:** el motor
y este contrato existen (ITSC-440) y la capa escribe el archivo desde ITSC-441
(`--family breakeven --cost`; ruta y frontera abajo, en «Ruta y frontera de `breakeven.parquet`»). El stack,
`run-job` y el runbook son la card siguiente de la Épica.

| Columna | Tipo | Nulable | Descripción |
|---|---|---|---|
| `theta` | decimal128(9, 8) | no | Umbral DC de la partición. Clave. |
| `confirm_agg_trade_id` | int64 | no | `agg_trade_id` del tick de confirmación del evento. Clave. |
| `be_reached` | bool | no | Si algún tick del overshoot cumple el nivel. |
| `be_price` | decimal128(18, 8) | sí | Precio del cruce. Nulo si `be_reached` es falso. |
| `be_time` | int64 | sí | `transact_time` del cruce, en µs UTC. Nulo si `be_reached` es falso. |
| `be_agg_trade_id` | int64 | sí | Último tick del instante del cruce. Nulo si `be_reached` es falso. |

**Definiciones.** `cost` es una fracción del precio de confirmación (por ejemplo `0.002`); es un
parámetro de la corrida y debe cumplir `0 < cost < 1` con 8 decimales como máximo. El **nivel** de un
evento es `confirm_price × (1 + cost)` en un upturn (`direction = 1`) y `confirm_price × (1 − cost)` en
un downturn. Los **candidatos** son los ticks del overshoot, `confirm_agg_trade_id < agg_trade_id ≤
extreme_agg_trade_id`. Un candidato **cumple** si su precio es mayor o igual que el nivel (upturn) o
menor o igual (downturn). Se compara en enteros, sin redondear: con `cost` y los precios en escala
10⁸, `price · 10⁸ ≥ confirm_price · (10⁸ + cost · 10⁸)` y el espejo en un downturn. Un tick a `10⁻⁸`
del nivel no cumple.

**Regla del cruce** (la misma de la confirmación, ADR-L2-03):

1. `be_time` es el `transact_time` del primer candidato que cumple.
2. El **grupo** son los candidatos con ese mismo `transact_time`, cumplan o no. El grupo nunca pasa del
   extremo: un tick del mismo instante con id mayor que `extreme_agg_trade_id` es del evento siguiente.
3. `be_price` es, entre los del grupo que cumplen, el precio **mínimo** (upturn) o **máximo**
   (downturn): el menos favorable, el más cercano al nivel.
4. `be_agg_trade_id` es el id **más alto del grupo**, aunque ese tick no cumpla.

Si ningún candidato cumple, `be_reached` es falso y las otras tres columnas son nulas. También con el
overshoot vacío (`extreme_agg_trade_id = confirm_agg_trade_id`).

**Regla de nulos.** Las tres columnas `be_*` nulables son nulas **si y solo si** `be_reached` es
falso. Nunca hay un valor centinela, `NaN` ni infinitos.

**Invariantes.** `be_reached` es verdadero exactamente cuando `extreme_price` cumple el nivel. Si
llegó: `confirm_agg_trade_id < be_agg_trade_id ≤ extreme_agg_trade_id`, `confirm_time < be_time ≤
extreme_time` y `be_price` cumple el nivel sin pasar de `extreme_price`.

**Ejemplo a mano** (`cost = 0.002`, confirmación en 100 con id 10; nivel 100,2 en un upturn). Cada
tick es `(id, tiempo, precio)`:

| Ticks del overshoot | Resultado |
|---|---|
| (11, 2000, 100.1) (12, 3000, 100.25) (13, 4000, 100.6) | llegó; 100.25; 3000; 12 |
| (11, 2000, 100.5) (12, 2000, 100.21) (13, 2000, 100.1) (14, 3000, 100.9) | llegó; 100.21; 2000; 13 (el 13 no cumple, pero es del grupo) |
| (11, 2000, 100.19999999) | no llegó |

Los ocho casos del criterio de aceptación de ITSC-440 están en
`shared/dc_descriptors/tests/breakeven.rs` y en
`layers/l3_dc_descriptors/tests/test_l3_breakeven.py` (con la referencia `beref.py`).

### Metadatos y lectura de `breakeven.parquet`

- **Metadatos del archivo**: `state_version = "1.0.0"` y `cost = "0.00200000"` (el costo con que
  corrió la unidad, como **texto de 8 decimales**; los metadatos de Parquet son texto). Cambiar la regla
  del cruce exige una `state_version` nueva. Un archivo con otro `cost` es otro archivo, no una
  actualización del anterior. No entran en el `content_hash`.
- **Motor**: `Config.family = breakeven` y `Config.cost`, un entero en escala 10⁸ (`0.002` es
  `200000`); el motor rechaza un valor fuera de `0 < cost < 10⁸`. Recorre solo el overshoot de cada
  evento con un estado de 64 B por tramo, que no crece con los ticks del evento, y une los tramos
  de un evento que cruza row groups solo entre vecinos (corridas de row groups, como T y F), así que el
  orden de llegada no cambia los bytes. `be_reached` sale del motor como un `int64` de
  0 o 1 y la capa lo convierte al booleano de Arrow (`native.to_batch`).
- **Disposición física**: la de L2 (ZSTD nivel 3, sin diccionario, ordenado por
  `confirm_agg_trade_id`, mismos row groups que `events.parquet`). El `content_hash` lo calcula
  `pyutils.ContentHasher`.
- **Leer**: se une con L2 por `(theta, confirm_agg_trade_id)`; la unión es 1:1.

```python
import duckdb

con = duckdb.connect()
wide = con.execute(
    f"SELECT e.*, b.be_reached, b.be_price, b.be_time, b.be_agg_trade_id "
    f"FROM read_parquet('{events}') AS e "
    f"JOIN read_parquet('{breakeven}') AS b USING (theta, confirm_agg_trade_id)"
).to_arrow_table()
```

### Ruta y frontera de `breakeven.parquet`

`breakeven.parquet` no vive en el lago de L3: cuelga de una **raíz propia** (`--extended-root` o la variable
`L2E_ROOT`; ruta local o `gs://`) con un directorio `cost=<c>` entre el activo y el θ:

```text
<extended-root>/provider=<p>/market=<m>/asset=<a>/cost=<c>/theta=<t>/year=YYYY/month=MM/breakeven.parquet
```

`<c>` es el costo con **8 decimales** (`cost=0.00200000`; `cost_text`). Otro `cost` escribe en otro
directorio: dos comisiones conviven y ninguna pisa a la otra. `--cost` es obligatorio con esta familia, no
tiene valor por defecto y se rechaza con otra; debe cumplir `0 < cost < 1` y ser exacto a 8 decimales. Un valor
inválido, o la falta de raíz, termina con código 2 antes de leer datos.

- **Esqueleto (ADR-L3-11)**: se escribe con `FamilyWriter`, con las filas, el orden y los row groups de
  `summaries.parquet` de la partición. Si el mes no tiene `summaries.parquet`, el θ sale del rango con
  `family_skeleton_missing`, como en `path`, `fit` y `spectrum`.
- **Frontera por `(cost, θ)`**: la de las demás familias (el fin del prefijo contiguo de meses válidos
  desde `--series-start`, ITSC-419), pero contada solo sobre los archivos del directorio `cost=<c>` de la
  corrida; su techo es la frontera de `summaries` del θ. Un archivo es válido si su esquema, `theta`,
  `state_version` y filas por row group son los de la imagen y su pie declara el mismo `cost` de la corrida.
  Otra `state_version`, otro esquema u otro `cost` en el pie lo vuelven inválido y hacen retroceder la frontera.
- **Verificación al escribir**: contra las columnas de L2 del mismo row group, antes de escribirlo. Si
  `be_reached` no es verdadero exactamente cuando `extreme_price` cumple el nivel, si un cruce sale de
  `(confirm, extreme]` en id o en tiempo, si `be_price` no cumple el nivel o pasa de `extreme_price`, o si
  las columnas `be_*` nulables no son nulas exactamente cuando `be_reached` es falso, la unidad termina con
  error (`BreakevenMismatch`) y no publica el mes.
- **Linaje y tiempos**: `summaries_summary` y `unit_timing` llevan `family` y `cost` (`"0.00200000"`).

### Vista `derived`

Primera familia en forma de vista ([TRD-L3 §7.3](TRD/l3.md#73-directorio-de-la-capa-y-esqueleto-común)):
no es un archivo, sino `derived.sql`, que une `summaries` con `events` de L2 por
`(theta, confirm_agg_trade_id)` y calcula 23 columnas por fila: las 19 de la familia D y 4 del evento (M y N). Fuente en
código: [`shared/dc_views/src/dc_views/derived.sql`](../shared/dc_views/src/dc_views/derived.sql).
Una prueba (`shared/dc_views/tests/test_dc_views_contract_doc.py`) rompe el CI si
esta tabla se desvía de las columnas y los tipos de la vista.

`derived_version` es `DERIVED_VERSION` de `dc_views` (hoy `1.1.0`), igual a la
primera línea del `.sql`. Cuando `summaries` es un directorio (raíz hive), `year` y
`month` (`INTEGER`) llegan entre las claves y estas columnas, sea cual sea la
forma de `events`; con `summaries` como archivo, no.

`R`, `C` y `E` son los `agg_trade_id` de referencia, confirmación y extremo;
`ref`, `conf` y `ext` los precios de esos tres puntos; `d` la `direction` del
evento. Los precios y las cantidades se castean a `DOUBLE` y las duraciones, en
microsegundos, se pasan a segundos (`/ 1e6`). «Cero» en la regla de nulos
significa división por cero: da nulo con `NULLIF`, nunca `±inf`.

| Columna | Tipo DuckDB | Fórmula | Nulos |
|---|---|---|---|
| `theta` | DECIMAL(9,8) | clave, la de `summaries` | nunca |
| `confirm_agg_trade_id` | BIGINT | clave, la de `summaries` | nunca |
| `c_instant_bias` | DOUBLE | `d · (confirm_instant_price_best − conf) / ref` | nunca |
| `c_flow_imbalance` | DOUBLE | `(c_quantity_buy − c_quantity_sell) / (c_quantity_buy + c_quantity_sell)` | nunca |
| `os_flow_imbalance` | DOUBLE | `(os_quantity_buy − os_quantity_sell) / (os_quantity_buy + os_quantity_sell)` | overshoot vacío |
| `c_tick_rate` | DOUBLE | `c_ticks / (c_duration / 1e6)` | `c_duration = 0` |
| `os_tick_rate` | DOUBLE | `os_ticks / (os_duration / 1e6)` | overshoot vacío o `os_duration = 0` |
| `c_quantity_rate` | DOUBLE | `(c_quantity_buy + c_quantity_sell) / (c_duration / 1e6)` | `c_duration = 0` |
| `os_quantity_rate` | DOUBLE | `(os_quantity_buy + os_quantity_sell) / (os_duration / 1e6)` | overshoot vacío o `os_duration = 0` |
| `c_mean_trade` | DOUBLE | `(c_quantity_buy + c_quantity_sell) / c_ticks` | nunca |
| `os_mean_trade` | DOUBLE | `(os_quantity_buy + os_quantity_sell) / os_ticks` | overshoot vacío |
| `c_range` | DOUBLE | `(c_price_max − c_price_min) / ref` | nunca |
| `os_range` | DOUBLE | `(os_price_max − os_price_min) / ref` | overshoot vacío |
| `c_vwap_distance` | DOUBLE | `(c_vwap − conf) / ref` | nunca |
| `os_vwap_distance` | DOUBLE | `(os_vwap − conf) / ref` | overshoot vacío |
| `c_speed` | DOUBLE | `(conf − ref) / (ref · c_duration / 1e6)` | `c_duration = 0` |
| `os_speed` | DOUBLE | `(ext − conf) / (ref · os_duration / 1e6)` | overshoot vacío o `os_duration = 0` |
| `ev_speed` | DOUBLE | `(ext − ref) / (ref · (extreme_time − reference_time) / 1e6)` | `extreme_time = reference_time` |
| `atomic_sweep` | BOOLEAN | `c_duration = 0` | nunca |
| `empty_overshoot` | BOOLEAN | `os_ticks = 0` | nunca |
| `provider_gap` | BOOLEAN | `c_ticks < C − R` o `os_ticks < E − C` | nunca |
| `tmv` | DOUBLE | `\|ext − ref\| / (ref · θ)` | nunca |
| `osv` | DOUBLE | `\|ext − conf\| / (ref · θ)` | nunca |
| `duration` | BIGINT | `extreme_time − reference_time`, en µs | nunca |
| `net_duration` | DOUBLE | `duration` menos cuatro silencios, en µs (abajo) | sin `path` o sin fila de `path` para el evento |

`tmv`, `osv` y `duration` son M: usan solo los datos de un evento. Con overshoot
vacío `extreme_*` es igual a `confirm_*` (contrato de L2), así que `osv` vale 0.

`net_duration` es N. Descuenta de `duration` el tiempo sin ticks:

1. Dentro de la confirmación: `c_idle_fraction · c_duration`.
2. Dentro del overshoot: `os_idle_fraction · os_duration`.
3. Entre `R` y el primer tick de la confirmación: `confirm_time − c_duration −
   reference_time`, si es mayor que `SILENCE_US`.
4. Entre `C` y el primer tick del overshoot: `extreme_time − os_duration −
   confirm_time`, si es mayor que `SILENCE_US`.

Un término nulo cuenta 0. Los dos últimos existen porque las fases son `(R, C]` y
`(C, E]` y `c_duration` y `os_duration` van del primer al último tick de cada fase:
T-07 a T-10 solo miran dentro de la fase y un silencio pegado a `R` o a `C` no está
en ninguna columna de `path`. De ahí que `duration` = hueco de `R` + `c_duration` +
hueco de `C` + `os_duration`. `SILENCE_US` (10 000 000 µs) es el de
[`silence_us`](#metadatos-y-lectura-de-pathparquet) de `path.parquet`; `dc_views` lo repite
y una prueba en L3 exige que sean iguales. `path` es opcional en `load_derived`: la
vista lo une por `(theta, confirm_agg_trade_id)` y solo lee `c_idle_fraction` y
`os_idle_fraction`.

Cargar una partición (un θ y un mes):

```python
import duckdb
from dc_views import DERIVED_VERSION, load_derived

con = duckdb.connect()
partition = (
    "provider=binance/market=spot/asset=BTCUSDT/theta=0.00098052/year=2026/month=09"
)
load_derived(
    con,
    f"<raíz L3>/{partition}/summaries.parquet",
    f"<raíz L2>/{partition}/events.parquet",
)
derived = con.execute("SELECT * FROM derived").to_arrow_table()
```

`load_derived` acepta rutas locales o `gs://` y tablas de Arrow; el detalle de
sus tres formas de entrada y la advertencia sobre las raíces hive están en
[`shared/dc_views/README.md`](../shared/dc_views/README.md).

### Vista `extended`

Medidas del punto de equilibrio por evento (L2e). `breakeven.parquet` guarda solo si el overshoot
alcanzó el nivel y en qué tick; las medidas que usa el análisis son restas entre esas columnas y las
de L2. No se guardan: la vista las calcula al leer, igual que `osv` en `derived`, y cambiar una
fórmula no obliga a volver a correr nada. Une `events` de L2 con `breakeven` por `(theta,
confirm_agg_trade_id)`, una fila por evento. Versión: `EXTENDED_VERSION` de `dc_views` (hoy `1.0.0`),
igual a la primera línea del `.sql`. Fuente en código:
[`shared/dc_views/src/dc_views/extended.sql`](../shared/dc_views/src/dc_views/extended.sql). Una
prueba (`shared/dc_views/tests/test_dc_views_contract_doc.py`) rompe el CI si esta tabla se desvía de
las columnas y los tipos de la vista.

`ref`, `conf` y `ext` son `reference_price`, `confirm_price` y `extreme_price`; `d` la `direction`;
`nivel` es `conf × (1 + d × cost)` (`be_level`). `be_reached` falso solo anula cuatro columnas:
`ceiling`, `be_duration`, `ceiling_duration` y `be_excess`.

| Columna | Tipo DuckDB | Fórmula | Nulos |
|---|---|---|---|
| `theta` | DECIMAL(9,8) | clave, la de `events` | nunca |
| `confirm_agg_trade_id` | BIGINT | clave, la de `events` | nunca |
| `cost` | DECIMAL(9,8) | el de los metadatos de `breakeven.parquet` (o el argumento, con tablas en memoria) | nunca |
| `be_reached` | BOOLEAN | el de `breakeven` | nunca |
| `be_level` | DECIMAL(38,24) | `conf × (1 + d × cost)` | nunca |
| `net_osv` | DOUBLE | `(\|ext − conf\| − conf × cost) / (ref · θ)` | nunca |
| `ceiling` | DOUBLE | `net_osv` si `be_reached` | `be_reached` falso |
| `be_duration` | BIGINT | `be_time − confirm_time`, en µs | `be_reached` falso |
| `ceiling_duration` | BIGINT | `extreme_time − be_time`, en µs | `be_reached` falso |
| `be_excess` | DOUBLE | `\|be_price − nivel\| / (ref · θ)` | `be_reached` falso |

**Unidades.** `net_osv`, `ceiling` y `be_excess` van en veces umbral, con el mismo divisor de `osv`
(`ref · θ`). `net_osv` es lo que sobra del overshoot tras pagar el costo: negativo si el extremo no
llegó al nivel. `ceiling` es lo que sobra en el mejor punto, y `ceiling_duration`, cuánto se tarda en
llegar a él desde el cruce.

**Aritmética exacta.** `be_level` y el numerador de `net_osv` se calculan en `DECIMAL`; solo la
división final es `DOUBLE`. `confirm_price` y `extreme_price` se pasan a `DECIMAL(38,8)` antes de
multiplicar: sin eso DuckDB falla con «Overflow in multiplication of DECIMAL(18)». Así el signo de
`net_osv` es exacto: `net_osv ≥ 0` cuando y solo cuando el extremo cumple el nivel, es decir, cuando
`be_reached` es verdadero (con confirmación en 65432.10987654 y `cost = 0.002` el nivel es
65562.97409629308: un extremo en 65562.97409629 da `net_osv < 0` y uno en 65562.97409630, `> 0`).

**Regla de nulos.** `ceiling`, `be_duration`, `ceiling_duration` y `be_excess` son nulas si y solo si
`be_reached` es falso. Nunca hay `NaN` ni infinitos: el divisor `ref · θ` es positivo.

**Unión 1:1.** La vista tiene las mismas filas que `events`. Un evento sin fila en `breakeven` no da
una fila con nulos: `be_reached` falla con un error que nombra `theta` y `confirm_agg_trade_id`. El
error salta al leer una columna que viene de `breakeven` (`SELECT *` siempre la lee), no al crear la
vista. Con `events` como raíz hive, `year` y `month` pasan entre las claves y `cost`, como en `derived`.

**De dónde sale `cost`.** `load_extended(con, events, breakeven, cost=None)` lo lee del metadato
`cost` de los archivos `breakeven.parquet` cuando `breakeven` es una ruta (un archivo o una raíz); falla
con `ValueError` si un archivo no lo trae o si dos traen valores distintos, y si se pasa `cost` junto
con una ruta, debe ser el mismo. Con una tabla en memoria, `cost` es obligatorio. En todos los casos
debe cumplir `0 < cost < 1` con 8 decimales como máximo.

**Raíz de `breakeven`.** Un costo por raíz: la ruta L2e lleva `cost=<c>` entre `asset=` y `theta=`
(ver [Ruta y frontera de `breakeven.parquet`](#ruta-y-frontera-de-breakevenparquet)), así que la raíz que se
pasa a `load_extended` es `.../asset=<a>/cost=<c>` o una más alta que contenga un solo directorio
`cost=<c>`. Una raíz con dos directorios `cost=` falla con `ValueError` (`cost distinto`), porque
los archivos traen costos distintos.

```python
import duckdb
from dc_views import EXTENDED_VERSION, load_extended

con = duckdb.connect()
asset = "provider=binance/market=spot/asset=BTCUSDT"
theta_month = "theta=0.00098052/year=2026/month=09"
load_extended(
    con,
    f"<raíz L2>/{asset}/{theta_month}/events.parquet",
    f"<raíz L2e>/{asset}/cost=0.00200000/{theta_month}/breakeven.parquet",
)
extended = con.execute("SELECT * FROM extended").to_arrow_table()
```

**Casos a mano** (`cost = 0.002`, `θ = 0.01`, confirmación en 100 en el tiempo 1000; las pruebas están
en `shared/dc_views/tests/test_dc_views_extended.py`):

| Caso | `ref` | Extremo (precio, tiempo) | Cruce (precio, tiempo) | Resultado |
|---|---|---|---|---|
| Cruce simple | 99 | 100.6, 4000 | 100.25, 3000 | `net_osv` = `ceiling` = 0.4/0.99; `be_duration` 2000; `ceiling_duration` 1000; `be_excess` 0.05/0.99 |
| No llega | 99 | 100.19, 3000 | no | `net_osv` = −0.01/0.99; lo demás nulo |
| Overshoot vacío | 99 | 100, 1000 | no | `net_osv` = −0.2/0.99; lo demás nulo |
| Extremo exacto en el nivel | 99 | 100.2, 2000 | 100.2, 2000 | `net_osv` = `ceiling` = 0; `be_duration` 1000; `ceiling_duration` 0; `be_excess` 0 |
| Downturn | 101 | 99.0, 4000 | 99.8, 3000 | `net_osv` = `ceiling` = 0.8/1.01; `be_duration` 2000; `ceiling_duration` 1000; `be_excess` 0 |
| A 10⁻⁸ del nivel | 99 | 100.19999999, 2000 | no | `net_osv` negativo; lo demás nulo |

### Vista `compare`

Un número por evento que compara el overshoot con la confirmación, para cada medida
que existe en las dos fases. La vista no lista las medidas: las genera con una regla,
de modo que agregar o quitar un indicador no obliga a tocarla. Hoy da 37 columnas.
Versión: `COMPARE_VERSION` de `dc_views` (hoy `1.0.0`). Fuente en código:
[`shared/dc_views/src/dc_views/compare.py`](../shared/dc_views/src/dc_views/compare.py).

**Regla de parejas.** `phase_pairs(names)` recibe los nombres de columna de **una**
relación y devuelve las medidas `X` que tienen `c_X` y `os_X`, y aparte las columnas
que tienen solo una de las dos. Las columnas sin prefijo `c_` ni `os_` (claves,
`ev_*`, banderas, M y N) no son de ninguna fase. Nunca cruza relaciones: cada familia
(`summaries`, `derived`, `path`, `fit`, `spectrum`) se lee por separado.

**Columnas.** `theta`, `confirm_agg_trade_id` y una `cmp_<X>` `DOUBLE` por pareja:

| Etiqueta | Fórmula | Nulos |
|---|---|---|
| `ratio` | `os_X / c_X` | `c_X = 0`, o cualquiera de las dos nula (overshoot vacío) |
| `diff` | `os_X − c_X` | cualquiera de las dos nula (overshoot vacío) |

**Etiquetas** (`COMPARE_OPS`, por relación y por medida). Criterio: `ratio` para
magnitudes que nunca son negativas y no tienen techo; `diff` para las que tienen
signo o viven entre 0 y 1.

| Relación | `ratio` | `diff` |
|---|---|---|
| `summaries` | `ticks`, `duration`, `quantity_buy`, `quantity_sell`, `price_max`, `price_min`, `vwap` | |
| `derived` | `tick_rate`, `quantity_rate`, `mean_trade`, `range`, `speed` | `flow_imbalance`, `vwap_distance` |
| `path` | `realized_var`, `tortuosity`, `max_gap` | `sign_autocorr`, `idle_fraction` |
| `fit` | | `slope`, `accel`, `jump_share` |
| `spectrum` | | `fourier_band_1` a `fourier_band_7`, `haar_level_1` a `haar_level_7`, `energy_loc` |

Cuatro columnas existen solo para `c_`: `c_t25`, `c_t50`, `c_t75` (en `path`) y
`c_instant_bias` (en `derived`); no entran. Con overshoot vacío (`os_ticks = 0`),
`cmp_ticks` vale 0 y las medidas con `os_*` nulo salen nulas.

**Entrada.** `load_compare(con, summaries, events, path=None, fit=None, spectrum=None)`
crea `derived` con `load_derived`, registra las demás relaciones entregadas, lee las
columnas de cada una con `DESCRIBE` y une todo `LEFT JOIN` desde `summaries` por
`(theta, confirm_agg_trade_id)`. Una familia no entregada no aporta columnas:
`spectrum` es opcional porque la cadena aún no la escribe en el lago. Falla con
`ValueError`, nombrando la medida, si una pareja no tiene etiqueta, una etiqueta no
tiene pareja o una medida aparece en dos relaciones.

## Lago de hallazgos de calidad de datos

Contrato del lago donde toda capa deja sus hallazgos de calidad de datos (DQ).
Fuente de diseño: [TRD-L1 §7.3](TRD/l1.md#73-lago-de-hallazgos-de-calidad-de-datos).
Fuente en código: `FINDING_SCHEMA` en
[`shared/dq/src/dq/schema.py`](../shared/dq/src/dq/schema.py). Las tres
listas de columnas (TRD, código y esta tabla) van en el mismo orden; una
prueba (`shared/dq/tests/test_contract_doc.py`) rompe el CI si esta tabla se
desvía del código.

### Esquema

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `finding_id` | string (UUID) | no | Identidad del hallazgo; se repite en todos los eventos del mismo hallazgo |
| `detected_at` | int64 | no | Marca del evento, en microsegundos desde la época (UTC) |
| `layer` | string | no | Capa que emite el hallazgo, p. ej. `l1` |
| `mode` | string | no | Modo de ejecución: `backfill`, `daily`, `monthly-close`, `seam-check` o `monthly` (L2 y L3, [TRD-L2 §8.3](TRD/l2.md#83-modo-monthly-incremental) y [TRD-L3 §8.3](TRD/l3.md#83-modo-monthly-incremental)); `tiles` o `render` (viz, [TRD-viz §8](TRD/viz.md#8-pipeline-interno-y-modos-de-ejecución)) |
| `check_type` | string | no | Chequeo que lo generó (ver TRD-L1 §9) |
| `severity` | string | no | `info`, `warning` o `error` |
| `stage` | string | no | `provisional` o `canonical` |
| `status` | string | no | `pass`, `fail` o `corrected` |
| `provider` | string | no | Proveedor del dato afectado, p. ej. `binance` |
| `market` | string | no | Mercado del dato afectado, p. ej. `spot` |
| `asset` | string | no | Activo del dato afectado, p. ej. `BTCUSDT` |
| `year` | int32 | no | Año del dato afectado |
| `month` | int32 | no | Mes del dato afectado (1 a 12) |
| `metric_value` | float64 | sí | Medida del chequeo, p. ej. número de huecos; nulo si no aplica |
| `details` | string (JSON) | no | Payload libre de cada chequeo, como texto JSON |
| `run_id` | string | no | Ejecución que emitió el hallazgo |
| `image_version` | string | no | semver + git SHA de la imagen que lo emitió |

Por qué estas decisiones, escritas una sola vez:

- **`year` y `month` son `int32`**: son números pequeños y `int32` alcanza de
  sobra; con `int64` cada valor ocupa el doble sin ganar nada.
- **La partición se llama `detected_date=`**, no `year=` ni `month=`: esas dos
  son columnas del esquema (el período del dato afectado). Si la partición
  usara los mismos nombres, DuckDB y Arrow verían la columna duplicada y
  mezclarían dos ideas distintas: cuándo se detectó el hallazgo y a qué mes
  del dato se refiere.

### Disposición física

- **Raíz**: una ruta local o `gs://<project_id>-dq-findings`.
- **Partición**: `<raíz>/detected_date=YYYY-MM-DD/`, con la fecha UTC de
  `detected_at`.
- **Archivo**: `<run_id>-<uuid>.parquet`. El nombre es único por llamada, así
  que una emisión nunca sobrescribe otra.
- **Formato**: Parquet con compresión ZSTD nivel 3 y estadísticas de columna.
- **Append-only**: un hallazgo nunca se actualiza. Un cambio de estado es un
  evento nuevo con el mismo `finding_id` y un `detected_at` posterior.

### Emitir

```python
from dq import Finding, emit_findings

finding = Finding(detected_at=..., layer="l1", ...)  # campos del esquema
emit_findings([finding], "gs://<project_id>-dq-findings")
```

En GCS usa Application Default Credentials; no hay credenciales en código.

### Catálogo de hallazgos

`check_type` de L1 definidos en el diseño original
([TRD-L1 §9.3](TRD/l1.md#93-tipos-de-chequeo-check_type)): `checksum_fail`,
`checksum_drift`, `header_detected`, `timestamp_unit_corrected`,
`reorder_applied`, `aggid_gap`, `aggid_duplicate`, `seam_discontinuity`,
`daily_monthly_drift`. Los que se agregan después de un bug real se
documentan aquí, con su porqué:

- **`aggid_duplicate`** (ITSC-351; semántica nueva en
  [TRD-L1 §9.2](TRD/l1.md#92-compuerta-de-calidad-de-datos-aggtradeid)): L1
  entrega cada `agg_trade_id` una sola vez, porque L2 recorre el mes por
  posición y L3 decide por valor de id. Sin repetidos: `severity = info`,
  `status = pass`, `metric_value = 0`. Con filas de mismo id e idéntico
  contenido en todas las columnas: se reducen a una, `severity = warning`,
  `status = corrected`, `metric_value` = filas eliminadas y `details.ids` =
  hasta 10 `agg_trade_id`. Si dos filas con el mismo id difieren en alguna
  columna: `severity = error`, `status = fail`, `metric_value = 1`,
  `details = {"agg_trade_id": <id>, "rows": [<fila>, <fila>]}` (`price` y
  `quantity` como texto) y la unidad falla sin escribir Parquet ni manifiesto.
  Antes de ITSC-351 el hallazgo era `warning` / `fail` y no eliminaba nada.
- **`provider_invalid_marker`** (ITSC-294): filas que Binance marcó como
  inválidas (`price = 0`, `quantity = 0`, `first_trade_id = -1`,
  `last_trade_id = -1`) y L1 descartó antes de escribir. `metric_value` =
  número de filas descartadas y `details.ids` = hasta 10 `agg_trade_id`. Sin
  marcas: `severity = info`, `status = pass`, `metric_value = 0`. Con marcas:
  `severity = warning`, `status = corrected`. Se emite siempre, en cada
  unidad.
- **`price_out_of_range`** (ITSC-294): fila con `price <= 0`, `quantity <= 0`,
  `first_trade_id < 0` o `last_trade_id < first_trade_id` que no es marca
  completa, es decir, dato corrupto. El nombre quedó por el caso original
  (precio) pero cubre también los trade ids. `severity = error`,
  `status = fail`, `metric_value` = filas corruptas y `details.ids` = hasta 10
  `agg_trade_id`. La unidad falla y no escribe Parquet ni manifiesto. Solo
  existe cuando falla.
- **`seam_skipped`** (ITSC-233): `daily` evalúa la costura del día recién
  escrito contra su día previo apenas termina de procesar la unidad. Cloud
  Run corre varias tareas del mismo Job en paralelo y no garantiza el orden:
  si el día previo todavía no se escribió (terminó su tarea después), la
  costura no tiene con qué compararse. No es un error de datos -el día
  previo se escribe segundos más tarde, dentro de la misma corrida- así que
  no vale un `warning` en `seam_discontinuity` (ese `check_type` es para
  huecos o solapes reales de `agg_trade_id`). Antes de ITSC-233 la omisión
  solo quedaba en el log (`costura omitida unidad=... no existe
  provisional-day=NN.parquet`); ahora además se emite `severity = info`,
  `status = pass`, `metric_value = null` y `details = {"reason":
  "previous_missing", "expected_path": <ruta que faltó>}`, para que quede en
  el lago y sea visible en BigQuery o Looker. En estado estacionario (una
  tarea por corrida) no ocurre; `monthly-close` cubre el hueco al validar el
  consolidado completo (`aggid_gap`) y la costura con M-1.
- **`zip_extra_members`** (ITSC-231): un ZIP mensual o diario trae, además
  del CSV esperado, otros miembros. Caso real: Binance publicó el ZIP de
  2021-12 con el CSV oficial duplicado, una vez en la raíz y otra bajo una
  ruta interna de su colector (`fsx-data/collector_data/...`), ambas copias
  con el mismo checksum publicado. L1 elige el miembro cuyo nombre base es
  exactamente `<asset>-aggTrades-<YYYY-MM>.csv` (o `<YYYY-MM-DD>` en diario);
  con varios candidatos, prefiere el de la raíz y, si ninguno está en la
  raíz, el primero en el orden del ZIP (`_pick_csv` en
  [`layers/l1_ingest/src/l1_ingest/parse.py`](../layers/l1_ingest/src/l1_ingest/parse.py)).
  Si sobran miembros no aborta: emite `severity = warning`,
  `status = pass`, `metric_value` = número de miembros sobrantes y
  `details.members` con esa lista. Si ningún miembro coincide con el nombre
  esperado, sigue abortando con `ValueError`, como antes de ITSC-231.
- **`source_not_published`** (ITSC-295): Binance respondió 404 al ZIP de la
  unidad y la fecha UTC de la corrida aún está dentro del calendario de
  publicación (diario de D: el día D+1; mensual de M: el primer lunes de
  M+1). No es un error del pipeline, es la naturaleza del proceso. La unidad
  no escribe Parquet ni manifiesto y la CLI sale con 0: queda pendiente y la
  frontera de L2 la ignora. `metric_value` = días que faltan para la
  publicación (0 el propio día), `details.expected_publication`,
  `details.unit`, `details.source_url` y `details.reason`. Antes de la
  publicación: `severity = info`, `status = pass`. El día de publicación
  (Binance no publica hora, así que el día completo cuenta como a tiempo):
  `severity = warning`, `status = fail`.
- **`source_delayed`** (ITSC-295): mismo 404, pero la fecha UTC de la corrida
  es posterior al día de publicación: la fuente se retrasó sobre su
  calendario. `severity = error`, `status = fail`, `metric_value` = días de
  retraso (`details.reason` lo dice con palabras). La CLI sale con 3, la tarea
  falla y la orquestación no ejecuta los `next_jobs` (`l2-monthly`,
  `viz-tiles`, `l3-monthly`, `l3-monthly-path`, `l3-monthly-fit` y `l3-monthly-spectrum`). No escribe Parquet ni manifiesto. Solo existe cuando ocurre.
  Los jobs de L1 tienen `max_retries = 1`: Cloud Run reintenta la tarea con
  salida 3, que repite el 404 y deja una segunda fila `source_delayed` (otro
  `finding_id`) en el lago. Se acepta: el resumen de `run-job.yml` las junta
  por contenido (el hallazgo completo menos `finding_id`, `run_id` y
  `detected_at`).

Ni `source_not_published` ni `source_delayed` se reintentan: un 404 no cambia
por esperar. El backoff queda solo para fallos de red y 5xx.

Cada hallazgo, además de la fila en el lago, deja una línea de log JSON
(`dq.emit_findings`) con `finding_id`, `layer`, `mode`, `check_type`,
`severity`, `stage`, `status`, `provider`, `market`, `asset`, `year`, `month`,
`metric_value`, `details` y `run_id`. Es lo que lee el resumen de
`run-job.yml`, sin acceder al bucket.

`check_type` de L2 (`layer = l2`, `stage = canonical`, `mode` `backfill` o
`monthly`; el θ viaja en `details.theta`, no en una columna). Son los de
[TRD-L2 §9.3](TRD/l2.md#93-tipos-de-chequeo-check_type). Los dos de catálogo
(`theta_catalog_invalid` y `theta_behind_frontier`) son de ITSC-285 y
`theta_config_drift` cambió de sentido en esa misma card:

- **`carry_over_missing`** (`error`, `fail`): mes distinto del primero de la
  serie sin el carry-over del mes anterior. La unidad aborta y emite uno por θ
  afectado, con `details.expected_path`.
- **`carry_over_version_mismatch`** (`error`, `fail`): el `state_version` del
  carry-over no es el de la imagen (`details.found`, `details.expected`), o el
  archivo no tiene el esquema de esa versión. También lo emite un
  carry-over cuya columna `theta` no coincide con la partición `theta=<t>`
  donde está (`details.reason`): el estado no se puede usar y la unidad aborta.
- **`theta_config_drift`** (`info`, `pass`): el lago tiene particiones de un θ
  que ya no está en el catálogo (`details.theta`, `details.months`,
  `details.last_month`; `metric_value` = meses). Informa, nunca es error:
  quitar un θ del catálogo no borra nada. Desde ITSC-285 ya no significa una
  columna `theta` distinta de la partición (ahora es
  `carry_over_version_mismatch`).
- **`theta_catalog_invalid`** (`error`, `fail`): el catálogo de θ
  (`L2_THETAS_URI`, [TRD-L2 §7.3](TRD/l2.md#73-el-catálogo-de-θ)) no existe, no
  se puede leer o incumple su contrato (`scale` ≠ 10⁸, θ no entero, repetido
  o fuera de [10⁻⁴, 5·10⁻²]). `details.source` es el objeto y
  `details.problems`, la lista de incumplimientos. La corrida termina con
  código 2 sin escribir datos; `year` y `month` son los del primer mes que
  iba a procesar.
- **`theta_behind_frontier`** (`warning`, `fail`): `monthly` no procesó un θ
  porque su frontera no es el mes previo (se agregó al catálogo sin backfill,
  o su cadena tiene un hueco). `details.theta` y `details.frontier`
  (`YYYY-MM`, o `null` si el θ no tiene carry-over). No falla la unidad mientras
  otros θ avancen o ya tengan el mes; si ninguno está listo ni lo tiene, `monthly` termina con código 1
  (fail-closed) y el workflow L1→L2 lo ve como fallo. Se resuelve lanzando `l2-backfill` sin `--from`.
- **`dc_zero_tick_discarded`** (`error`, `fail`): la guarda de "un DC tiene al
  menos un tick" descartó eventos de un θ. Con el instante de confirmación
  atómico se espera cero: solo se emite con conteo mayor (`metric_value`) y
  señala un defecto del detector.
- **`input_missing`** (`error`, `fail`): el mes no tiene `consolidated.parquet`
  ni provisionales (`details.expected_path`). Es lo mismo que espera L1 en
  `monthly-close`; L2 no puede empezar.
- **`input_provisional_only`** (`error`, `fail`): el mes solo tiene
  `provisional-day=DD.parquet` (`details.provisionals`). Se separa del
  anterior porque la acción es distinta: no hay que re-ingestar, hay que
  esperar el `monthly-close` de L1 (ADR-L2-09).
- **`events_summary`** (`info`, `pass`): uno por θ al terminar el mes.
  `metric_value` es el número de eventos escritos; `details` lleva
  `events`, `has_pending_event` y los `content_hash` de `events.parquet` y
  `carry_over.parquet`. Es la huella de la corrida: dos ejecuciones del mismo
  mes deben dar los mismos hashes.
- **`unit_timing`** (`info`, `pass`): uno por unidad (mes) al terminar, no por
  θ. `metric_value` es la pared en segundos (`wall_s`); `details` lleva los
  segundos por fase (`read_s`, `decode_s`, `detect_s`, `detect_cpu_s`,
  `write_s`, `carry_s`, `wait_s`, `other_s`), `row_groups`, `bytes_in`, el
  límite efectivo de CPU (`cores`, `cores_visible`, `cores_source`),
  `fanout_threads`, `write_workers` y `cpu_throttled_s` (`null` si el cgroup
  no lo expone). `read_s`, `detect_s`, `carry_s` y `wait_s` son pared del hilo
  principal y, con `other_s`, suman `wall_s`; `decode_s` (CPU del hilo lector),
  `detect_cpu_s` (CPU del hilo principal durante el fan-out) y `write_s` se
  acumulan entre hilos y no entran en esa suma (`write_s` puede pasar la
  pared). `detect_cpu_s` frente a `detect_s` distingue un detector lento (CPU
  alta) de uno desalojado (CPU baja). Desde ITSC-290 `read_s` es la espera del
  hilo principal por el lector anticipado y `decode_s` ya no es pared. Desde
  ITSC-293 lleva además `open_s` (abrir los 50 archivos de eventos, pared del
  principal que también suma a `wall_s`), el desglose de `wait_s` en
  `backpressure_s` + `drain_s` + `publish_s`, el de `write_s` en `encode_s`,
  `close_s`, `move_s` y `carry_write_s` (acumulados entre hilos) y
  `theta_timing`: una entrada por θ con `theta`, `events`, `open_s`,
  `encode_s`, `close_s`, `move_s`, `carry_write_s`, `events_done_s` y `done_s`
  (offsets desde el inicio de la unidad), `blocked_s` (lo que el hilo
  principal esperó a tramos que ese θ cerró último) y `queued_s` (lo que sus
  bloques esperaron en cola). Va aparte de `events_summary` porque sus tiempos cambian en cada
  corrida y el de `events_summary` no puede.

`check_type` de L3 (`layer = l3`, `stage = canonical`, `mode` `backfill` o `monthly`). Son
los de [TRD-L3 §9.3](TRD/l3.md#93-tipos-de-chequeo-check_type); `event_over_budget` solo lo
emite la familia `spectrum` (la única de serie completa por ahora).
A diferencia de L2, el θ de `details` es el texto de la partición (`"0.00010000"`), el
mismo que traen las excepciones del resumidor, de las que sale la mayoría de los
`details`. Cada unidad (un mes) emite sus hallazgos al terminar, también si falla; `year` y
`month` son los de la unidad.

- **`l2_input_missing`** (`error`, `fail`): falta `events.parquet` o `carry_over.parquet`
  de L2 de `(θ, mes)` (`details.theta`, `details.month`, `details.file`; uno por archivo).
  En `backfill`, antes de procesar el mes, detiene el rango de ese θ (los demás siguen) y
  la corrida termina con código 1. También lo lanza la compuerta de entrada si falta el
  `carry_over.parquet` del mes anterior.
- **`event_over_budget`** (`warning`, `fail`, desde el 2.19.0 del TRD-L3, ITSC-413): un evento
  supera el presupuesto de ticks (`extreme_agg_trade_id − reference_agg_trade_id` mayor que
  `budget_ticks`, 130 000 000) y sus columnas de datos quedan nulas en `spectrum.parquet`.
  `details`: `theta`, `confirm_agg_trade_id`, `ticks` (esa diferencia), `budget` y `family`
  (`spectrum`). Uno por evento; no falla la unidad. Se cuentan por θ y mes en
  `over_budget_events` del `summaries_summary`.
- **`family_skeleton_missing`** (`error`, `fail`): una familia distinta de `summaries` (`path`,
  `fit` o `spectrum`) no encontró `summaries.parquet` de `(θ, mes)`, su esqueleto (`details.theta`,
  `details.month`, `details.family`, `details.file` = `summaries.parquet`). Detiene el rango de
  ese θ (los demás siguen) y la corrida termina con código 1. Se resuelve corriendo antes la
  pasada de `summaries`.
- **`l2_lineage_missing`** (`error`, `fail`): la partición de L2 de `(θ, mes)` no trae
  `content_hash.json` o no es válido (`details.theta`, `details.month`, `details.file` =
  `content_hash.json`, `details.reason`: `no existe` o qué incumple del formato). La unidad
  aborta sin publicar; L3 no recalcula el linaje. Se resuelve con el backfill del linaje de
  L2 o reprocesando el mes en L2 (ITSC-368).
- **`l2_state_inconsistent`** (`error`, `fail`): L2 contradice a L1 o a sí mismo. Con
  `details.field`, `details.got` y `details.wanted` (una frontera que no es tick, una fila
  que viola un invariante de `summaries.parquet`; `details.message` lleva el texto del
  lector) o, para un carry-over con `direction ≠ 0` sin evento pendiente,
  `details.direction` y `details.has_pending_event`. La unidad aborta sin escribir.
- **`phase_quantity_mismatch`** (`error`, `fail`): `buy + sell` de una fase no es la suma
  de `quantity` de sus ticks (`details.theta`, `details.confirm_agg_trade_id`,
  `details.phase`, `details.expected`, `details.got`). Es un defecto, no un caso de mercado.
- **`family_skeleton_mismatch`** (`error`, `fail`): el archivo de la familia no repite
  filas, orden ni row groups de `events.parquet` (`details.theta`, `details.month`,
  `details.family`, `details.detail`). No se publica nada.
- **`phase_ticks_mismatch`** (`error`, `fail`): no cuadra la conciliación de ticks del mes,
  `N_M = (Σ_cerrados − P_M) + Cola_M + U_M` ([TRD-L3 §9.1](TRD/l3.md#91-conciliación-de-ticks)):
  `details.N_M`, `details.sigma_closed`, `details.P_M`, `details.tail_M` y `details.U_M`.
- **`input_missing`** (`error`, `fail`) e **`input_provisional_only`** (`error`, `fail`): el
  mes de L1 no tiene `consolidated.parquet` (`details.expected_path`) o solo tiene
  provisionales (`details.provisionals`); L3 espera el `monthly-close` de L1. Se comprueban
  antes de leer, y un mes que ningún θ necesita no se comprueba.
- **`theta_catalog_invalid`** (`error`, `fail`): el catálogo de θ no se indicó
  (`details.source = null`), no se puede leer o incumple
  [TRD-L2 §7.3](TRD/l2.md#73-el-catálogo-de-θ) (`details.source`, `details.problems`).
  Código 2, sin escribir datos; `year` y `month` son los del primer mes que iba a procesar.
- **`theta_behind_frontier`** (`warning`, `fail`): `monthly` no procesó un θ
  (`details.theta`, `details.frontier` en `YYYY-MM` o `null`, `details.reason`,
  `details.family`: `summaries`, `path`, `fit` o `spectrum`, la pasada mensual que lo dejó rezagado, ITSC-396). `reason` es
  `l2_missing` si L2 no tiene el mes de ese θ, `summaries_missing` si la familia no es
  `summaries` y falta `summaries.parquet` del mes, y `l3_frontier` si la serie de L3 de la familia
  no llega al mes previo (se agregó al catálogo sin backfill, tiene un hueco o un archivo inválido); si pasan
  varias, la primera de ese orden, que es lo que bloquea. No falla la unidad mientras otros θ avancen o ya
  tengan el mes; si ninguno está listo ni lo tiene, `monthly` termina con código 1 sin leer
  L1. Se resuelve lanzando `backfill` sin `--from`.
- **`theta_frontier_regressed`** (`warning`, `fail`; ITSC-419): la frontera de un θ quedó por
  debajo del último mes que existe porque hay archivos inválidos en la serie de su familia.
  Uno por θ y familia, no uno por mes; en `backfill` y en `monthly`. `year` y `month` son los
  del primer mes inválido. `details`: `theta`, `family` (`summaries`, `path`, `fit` o
  `spectrum`), `first_invalid_month` (`YYYY-MM`), `invalid_months` (cuántos; también
  `metric_value`), `reason` (el del primero, con el archivo delante) y `frontier` (`YYYY-MM` o
  `null`). No falla la corrida: el `backfill` sin `--from` reescribe desde ese mes.
- **`backfill_summary`** (`info`, `pass`; ITSC-419): el cierre de un `backfill`, uno por corrida
  (no lo emite una corrida cuya unidad falló). `metric_value` son los meses procesados.
  `details`: `family`, `processed`, `skipped` (meses que ningún θ necesitaba), `months` (los del
  rango), `first` y `last` (`YYYY-MM`); la misma cifra que la línea de log `backfill: N meses
  procesados, K saltados por estar al día, de M en el rango`.
- **`theta_config_drift`** (`info`, `pass`): el lago de L3 tiene particiones de un θ que el
  catálogo ya no incluye (`details.theta`, `details.months`, `details.last_month`;
  `metric_value` = meses). Informa, nunca es error: quitar un θ no borra nada.
- **`summaries_summary`** (`info`, `pass`): uno por θ y mes al terminar. `metric_value` es
  `details.rows`, las filas escritas; `details` lleva además `family`, el `content_hash` de
  `summaries.parquet`, `l2_events_content_hash` y `l2_carry_over_content_hash` (los de las
  entradas de L2 que usó, leídos de su `content_hash.json` desde la 2.4.0 del TRD-L3 y
  no recalculados; son los mismos que L2 registra en su `events_summary`, que es donde
  se comparan) y, solo en `summaries`, `unassigned_ticks` (`U_M` de la conciliación; `path`, `fit` y
  `spectrum` no concilian y no lo publican). `family` es `summaries`, `path`, `fit` o `spectrum` y
  `content_hash` es el del archivo de esa familia. Solo `spectrum` lleva además `over_budget_events`:
  cuántos eventos del θ en el mes pasaron el presupuesto y dejaron su fila nula (0 si ninguno). Es la huella de la
  corrida y el linaje contra L2: si L2 se reprocesa y cambia, estos hashes ya no coinciden
  con los suyos y el mes está obsoleto (`--force --from <mes> --thetas <θ>`).
- **`unit_timing`** (`info`, `pass`): uno por unidad (mes), no por θ. `metric_value` es la
  pared (`wall_s`). `details` lleva `family` (la de la corrida, ITSC-394), el tiempo por fase, todas en **pared**
  (desde la 2.0.0 del TRD-L3): `gate_s` (el primer tramo de la entrada de los θ: abrir
  `events.parquet` y arrancar la lectura de sus fronteras, una tarea por θ), `setup_s` (el
  motor, el pie de L1 y la compuerta de carry-over; los escritores se abren en el pool durante
  ese tramo, sin que nadie los espere), `aggregate_s` (el motor, del primer row group a que termina
  el último ítem), `publish_s` (publicar los archivos) y `reconcile_s` (conciliación) son tramos
  seguidos del hilo principal y, con `other_s`, suman `wall_s`. `lineage_s` ya no existe (desde
  la 2.1.0) y, desde la 2.4.0, L3 no hashea las entradas de L2: lee la huella de `content_hash.json`.
  `write_s` (la pared con algún escritor ocupado) y `read_wall_s` (la pared con alguna lectura de
  L1 o L2 en vuelo) corren dentro de `aggregate_s`; `read_s` es lo que el hilo principal esperó
  a las lecturas (`read_wall_s` incluye decodificar los lotes de L2) y `read_bytes`, los bytes comprimidos que viajaron de L1 y L2. La configuración
  con que corrió: `threads` (pool de E/S, `L3_THREADS`), `meta_workers` (pool de metadatos,
  `L3_META_WORKERS`; 0 con `threads` 1), `engine_threads` (`L3_ENGINE_THREADS`),
  `readers` (`L3_READERS`), `inflight` (`L3_INFLIGHT`) y `writers` (`L3_WRITERS`); y lo que
  hizo el motor: `inflight_max` (máximo de row groups empujados que aún anclaban sus ticks),
  `engine_busy` (fracción del tiempo con ítems en la cola del motor), `items` (ítems
  `(row group, θ)`) y `boundaries_peak_mib` (máximo de fronteras de L2 que el motor tuvo en mano).
  `prefetch` ya no existe. El costo fijo de `gate_s`, `setup_s` y `publish_s` se desglosa desde la
  2.12.0 del TRD-L3 (ITSC-369): `gate_open_s`, `gate_frontier_s`, `setup_carry_s`,
  `setup_carry_wait_s`, `setup_l1_s`, `setup_l1_wait_s`, `setup_engine_s`, `setup_writers_s` y
  `publish_work_s` (cada paso por θ con su `*_work_s`, la suma de sus tareas) y `publish_serial`
  (publicaciones que empezaron sin otra en curso). Además: `rss_peak_mib`
  (`VmHWM`) con `rss_peak_scope` (`unit` si el pico se reinició al empezar la unidad,
  `process` si el sistema no lo permite y es el de todo el proceso); las decodificaciones
  de row group de L1, `row_groups_month` (del archivo del mes), `row_groups_previous` (de
  meses anteriores, por los eventos que cruzan el borde), `row_groups_repeated` (debe ser
  0: cada row group se decodifica una vez) y `row_groups_month_total` (los del archivo del
  mes); `bytes_in` (bytes comprimidos de esas columnas); `events` y `ticks` en total
  (`ticks` son los de los eventos cerrados, también los de meses anteriores) y
  `theta_stats`, una entrada por θ con `theta`, `events`, `ticks` y `ticks_before_month`; y
  el límite efectivo de CPU (`cores`, `cores_visible`, `cores_source`, `cpu_throttled_s`,
  `null` si el cgroup no lo expone) y la CPU que consumió la unidad: `cpu_user_s`,
  `cpu_system_s`, `cpu_s` (su suma, de todos los hilos) y `cpu_utilization` =
  `cpu_s / (wall_s × cores)`, medidos con `getrusage` entre el inicio y el final de la
  unidad; con ellos, `minor_faults`, `major_faults`, `voluntary_switches` e
  `involuntary_switches` (fallos de página y cambios de contexto del proceso en la unidad,
  también de `getrusage`), que separan la CPU de sistema en memoria, candados y red; y
  `mmap_threshold`, el umbral de `mmap` de glibc con que corrió (`MALLOC_MMAP_THRESHOLD_` o
  33 554 432; `null` si quedó dinámico), y `trim_threshold`, el de recorte del heap
  (`MALLOC_TRIM_THRESHOLD_`; `null` si no está fijada); y `rss_before_trim_mib` y
  `rss_after_trim_mib`, el `VmRSS` del proceso justo antes y después de devolver la memoria al kernel
  al cerrar la unidad (desde la 2.5.0 del TRD-L3); `inflight_bytes` (el tope de bytes de eventos
  abiertos, `L3_INFLIGHT_BYTES`), `inflight_events_max`, `inflight_bytes_max` (el máximo de
  eventos entregados al motor que aún no cerraron y ese máximo en bytes, a 337 B por evento en S, 769 B
  en A y 369 B en T (una cifra por familia desde el TRD-L3 2.17.4, ITSC-407; F cobra 217 B por evento más 4 B por cada retorno que el motor guarda de sus eventos abiertos, desde el 2.18.0, ITSC-412; T es cota inferior: guarda
  una corrida por tramo suelto de un evento que cruza row groups; antes 337 B para todas, 321 B del 2.13.0
  al 2.15.0 y 305 B hasta el 2.12.1) y a 97 B (81 B del 2.13.0 al 2.15.0; 65 B hasta el 2.12.1) los que `cover` trajo por delante del último tramo; puede pasar del tope hasta en un tramo, porque
  el tope se mira antes de empujar) e `inflight_alone_bytes_max` (lo mismo
  para los tramos que entraron a un motor vacío: si pasa del tope, un solo tramo lo superó)
  y `spawn_s` (lo que tardó en arrancar el proceso hijo de la unidad; `null`
  si corrió en el proceso de la CLI), desde la 2.6.0; `lot_events` (el lote en eventos con que
  corrió, `L3_LOT_EVENTS`; 0 si el corte está desactivado), `lot_ticks` (el tamaño de tramo en
  ticks que salió de la densidad del mes; `null` sin corte) y `lots` (los tramos empujados al
  motor: row groups de L1 o partes de uno), desde la 2.8.0; y `mem_peak`,
  `mem_close_before_trim` y `mem_close_after_trim` (objetos con `rss_mib`, `arena_mib`, `hblkhd_mib`,
  `uordblks_mib`, `fordblks_mib`, `keepcost_mib`, `arrow_mib`, `engine_inflight` y `elapsed_s`: el
  RSS más alto que vio el muestreador de la unidad y el cierre antes y después del trim; los campos de
  glibc son `null` sin `mallinfo2`), `mem_samples` (ticks del muestreador) y `mem_peak_coverage`
  (`rss_mib` de `mem_peak` ÷ `rss_peak_mib`), desde la 2.9.0; y `trims` (los `malloc_trim(0)` que
  hizo el muestreador durante la unidad), `trim_s` (la suma de lo que tardaron, tres decimales) y
  `trim_rss_mib` (la marca de agua con que corrió, `L3_TRIM_RSS_MIB`; 0 si estaba desactivado), desde
  la 2.10.0; y, solo en `spectrum` (desde la 2.19.0, ITSC-413), `inflight_ticks_max` (el máximo de
  retornos que el motor guardó a la vez, `Engine.buffered_ticks()`, que el estimador cobra a 4 B
  cada uno) y `budget_ticks` (el presupuesto de ticks con que corrió la unidad; las demás familias
  no llevan esas dos claves). No cuenta las lecturas de la conciliación (solo
  `agg_trade_id` de los row groups de las fronteras). Va aparte de `summaries_summary`
  porque sus tiempos cambian en cada corrida y el de `summaries_summary` no puede.
- **`unit_process_died`** (`error`, `fail`, desde la 2.6.0 del TRD-L3): el proceso hijo de la
  unidad terminó sin devolver su resultado. `details`: `month` (`YYYY-MM`), `exit_signal` (la
  señal que lo mató; 9 es el OOM del cgroup; `null` si terminó solo), `signal_name`, `exit_code`
  (negativo si fue una señal) y `error` (el traceback de una excepción que la unidad no tipó;
  `null` si murió sin avisar). La unidad no publica nada.
- **`unit_profile`** (`info`, `pass`): uno por unidad (mes), solo si la corrida lleva
  `L3_PROFILE=1`. `metric_value` y `details.wall_s` son la pared de la unidad perfilada
  con `cProfile` (inflada entre 30 % y 100 %: sirve para proporciones, no para absolutos).
  `details.top_tottime` y `details.top_cumtime` son las 40 funciones más altas por tiempo
  propio y por tiempo acumulado, cada una con `function`, `file`, `line`, `ncalls`,
  `tottime_s` y `cumtime_s`. No se emite si la unidad falla.

### Estado actual de un hallazgo

El estado actual es el último evento por `finding_id`
([ADR-L1-08](TRD/l1.md#68-adr-l1-08--hallazgos-append-only-con-event-sourcing-sin-motor-transaccional)).
La consulta de referencia es `CURRENT_FINDINGS_SQL` en `dq.reader`
(requiere el extra `dq[reader]`):

```sql
select * exclude (rn) from (
    select
        *,
        row_number() over (
            partition by finding_id order by detected_at desc
        ) as rn
    from read_parquet($pattern, hive_partitioning = true)
)
where rn = 1
```

Sobre una raíz local: `dq.reader.current_findings(root)`.

Política provisional a canonical: `daily` emite el hallazgo con
`stage = provisional`; `monthly-close` lo revalida y emite un evento nuevo con
el mismo `finding_id` y `stage = canonical`. Como el canónico tiene un
`detected_at` mayor, la consulta lo devuelve y el provisional queda como
historia.

Sobre `gs://`, `current_findings` todavía no acepta esa raíz. Hay dos
caminos:

- **DuckDB**: instala y carga la extensión `httpfs` y crea un secreto HMAC de
  GCS (`CREATE SECRET (TYPE gcs, KEY_ID ..., SECRET ...)`). A diferencia de
  `emit_findings` y del camino pyarrow, que usan Application Default
  Credentials, `httpfs` no las acepta. Luego ejecuta `CURRENT_FINDINGS_SQL` con
  `$pattern = "gs://<project_id>-dq-findings/detected_date=*/*.parquet"`.
- **pyarrow**: lee con
  `pyarrow.dataset.dataset("<project_id>-dq-findings", filesystem=GcsFileSystem(),
  partitioning="hive")` y registra el resultado en DuckDB con
  `con.register("findings", ds)`. Con `filesystem` explícito la ruta va sin
  `gs://` (`GcsFileSystem` rechaza URIs); si omites `filesystem`, pasa la URI
  `gs://<project_id>-dq-findings` y pyarrow resuelve el sistema de archivos. La
  consulta es la misma, pero cambia `read_parquet($pattern, hive_partitioning =
  true)` por `findings`.

## Manifiesto de checksums

Registro de procedencia de L1: una fila por archivo ingerido, con su SHA-256.
Fuente de diseño: [TRD-L1 §7.4](TRD/l1.md#74-manifiesto-de-checksums).
Fuente en código: `MANIFEST_SCHEMA` en
[`layers/l1_ingest/src/l1_ingest/manifest.py`](../layers/l1_ingest/src/l1_ingest/manifest.py).

### Esquema

| Columna | Tipo Arrow/Parquet | Nulable | Descripción |
|---|---|---|---|
| `provider` | string | no | Proveedor del archivo, p. ej. `binance` |
| `market` | string | no | Mercado del archivo, p. ej. `spot` |
| `asset` | string | no | Activo del archivo, p. ej. `BTCUSDT` |
| `year` | int32 | no | Año del dato |
| `month` | int32 | no | Mes del dato (1 a 12) |
| `granularity` | string | no | `monthly` o `daily` |
| `source_url` | string | no | URL de la que se descargó el archivo |
| `sha256` | string | no | SHA-256 del archivo, en hexadecimal |
| `downloaded_at` | int64 | no | Momento de la descarga, en microsegundos desde la época (UTC) |
| `file_bytes` | int64 | no | Tamaño del archivo en bytes |
| `image_version` | string | no | semver + git SHA de la imagen que lo ingirió |

### Disposición física

- **Raíz**: una ruta local o `gs://<bucket>/<prefijo>`.
- **Partición**:
  `<raíz>/provider=<p>/market=<m>/asset=<a>/year=YYYY/month=MM/`, por el
  scope del archivo y no por la fecha de descarga. Así el cierre mensual
  detecta una republicación comparando el `sha256` nuevo con los anteriores
  leyendo un solo prefijo.
- **Archivo**: `<run_id>-<uuid4>.parquet`. El nombre es único por llamada y
  lleva el `run_id` para cruzarlo con los hallazgos del mismo run; el
  esquema no lo incluye.
- **Formato**: Parquet con compresión ZSTD nivel 3 y estadísticas de columna.
- **Append-only**: una fila nunca se actualiza ni se borra. Descargar de nuevo
  el mismo archivo agrega otra fila.

### Escribir

```python
from l1_ingest.manifest import ManifestEntry, write_manifest

entry = ManifestEntry(provider="binance", ...)  # campos del esquema
write_manifest([entry], "gs://<bucket>/<prefijo>", run_id)
```

En GCS usa Application Default Credentials; no hay credenciales en código.

## Tiles de viz

Contrato hacia el tablero: por día, `ticks.bin` con **todos** los ticks sin
reducir (deltas en varint, por tramos de hasta 65 536 ticks), `events.bin` con los eventos exactos de cada θ, un
índice JSON y la página que los lleva dentro. El navegador deriva de ahí el
precio, el volumen y las confirmaciones de cada píxel al dibujar. Fuente de
diseño: [TRD-viz §7](TRD/viz.md#7-contrato-de-datos). Fuente en código:
[`contract.py`](../layers/viz_tiles/src/viz_tiles/contract.py) (constantes),
[`ticks.py`](../layers/viz_tiles/src/viz_tiles/ticks.py) (`ticks.bin`),
[`events.py`](../layers/viz_tiles/src/viz_tiles/events.py) (`events.bin`),
[`write.py`](../layers/viz_tiles/src/viz_tiles/write.py) (escritura) y
[`render.py`](../layers/viz_tiles/src/viz_tiles/render.py) (la página del día). Una
prueba (`layers/viz_tiles/tests/test_tiles_contract_doc.py`) rompe el CI si
las tablas de esta sección se desvían de esas constantes.

Los archivos de un día no son fuente de verdad: se regeneran desde L1 y L2. Todos
los binarios son planos: `events.bin` sin cabecera y `ticks.bin` con la cabecera de
cada tramo. `tiles_version` es `2.1.0` (la 2.1 sumó a `events.bin` la posición de los ticks de cada evento): la 1.x guardaba arreglos M4 por nivel de zoom (`price-<w>`, `volume-<w>`, `dir-<w>`, `count-<w>`,
`confirms-<w>`, `simul-<w>`) y esa noción de nivel desapareció (ADR-VZ-14).

### Disposición

```
<raíz>/provider=<p>/market=<m>/asset=<a>/day=YYYY-MM-DD/
├── ticks.bin               # todos los ticks del día: tramos de tres secciones de varint
├── events.bin              # los eventos exactos de todos los θ del día
├── index.html              # la página del día: plantilla, uPlot, ticks.bin y events.bin
└── index.json              # se escribe al final: marca de commit
<raíz>/latest.json          # último día con index.json
<raíz>/latest.html          # copia de la página de ese día
```

Un día son 4 objetos, con cualquier número de θ. El día es UTC. El job escribe
`ticks.bin` **tramo a tramo mientras lee L1** (borra antes el `index.json` previo y
suelta cada tramo en cuanto lo escribe), y `write_day` escribe `events.bin` y la
página (que vuelve a leer `ticks.bin` por bloques) y deja el índice al final: un día
sin `index.json` no existe para el lector. Ningún paso de escritura retiene un
archivo del día entero en RAM.
`latest.json` y `latest.html` solo avanzan; un día anterior regenerado no los
retrocede.

Metadatos de los objetos: los binarios, `application/octet-stream` con
`Cache-Control: private, max-age=31536000, immutable`; `index.json` y
`latest.json`, `application/json` con `no-cache`; las páginas, `text/html;
charset=utf-8` con `no-cache` y, en un bucket, `Content-Encoding: gzip` (en
disco local van sin comprimir, para abrir por `file://`).

### Página del día

`index.html` es un solo documento sin peticiones de red: lleva dentro la
plantilla (`layers/viz_tiles/site/`), uPlot y los dos archivos del día en base64
bajo su nombre, en `window.VIZ_DATA = {tiles_version, generated_at, files, index}`.
`files` mapea `ticks.bin` y `events.bin` a su base64; `index` es el `index.json`
del día. Un `<meta name="viz-render" content="tiles_version=…;template=…">` al
principio guarda la versión de los tiles y el SHA-256 de la plantilla con que
se armó: el modo `render` lo lee para saltar lo que ya está al día.

### Archivos

`ticks.bin` guarda todos los ticks del día, en el orden del consolidado de L1
(`transact_time` y, dentro de un mismo instante, `agg_trade_id`), como una
secuencia de **tramos**: cada uno trae hasta `ticks_chunk` ticks (65 536; campo del
índice) y todos salen llenos salvo el último, así que los bytes no dependen de cómo
se partan los lotes al leer L1. El archivo es la concatenación de los tramos, sin
separadores, y ocupa el archivo entero.

Cada tramo es una **cabecera** de cuatro `uint32` little-endian (16 bytes) seguida de
**tres secciones consecutivas** de enteros varint, una por columna:

| Cabecera | Contenido |
|---|---|
| Bytes 0–3 | Ticks del tramo (de 1 a `ticks_chunk`): los valores de cada sección |
| Bytes 4–7 | Bytes de la sección Δtiempo |
| Bytes 8–11 | Bytes de la sección Δprecio |
| Bytes 12–15 | Bytes de la sección cantidad |

Un varint es un entero sin signo en LEB128: siete bits por byte, del menos al más
significativo, y el bit alto de cada byte marca que sigue otro (de 1 a 10 bytes). El
lector decodifica, en cada tramo, los valores de la primera sección, los de la segunda
y los de la tercera, y cada sección debe ocupar exactamente los bytes que declara la
cabecera. **El Δtiempo y el Δprecio del primer tick de un tramo son relativos al
último tick del tramo anterior** (en el primer tramo del día, al inicio del día y a
0): el lector arrastra los dos acumuladores de un tramo al siguiente. La suma de los
ticks de los tramos es `ticks`.

| Sección | Nombre | Contenido |
|---|---|---|
| 1 | `dt_ms` | Δtiempo: milisegundos (`⌊µs / 1000⌋`) desde el tick anterior. El primero del día se mide desde `t0`. Sin signo: los ticks no retroceden. Ticks del mismo milisegundo llevan 0 |
| 2 | `dprice_zigzag` | Δprecio en unidades de `1 / price_scale`, desde el tick anterior (el primero del día, desde 0), en zigzag: `(d << 1) ^ (d >> 63)`, que lleva 0, −1, 1, −2… a 0, 1, 2, 3… |
| 3 | `quantity_1e8` | Cantidad del tick en unidades de 10⁻⁸ (el entero exacto del `DECIMAL(18, 8)` de L1), sin signo. Puede pasar de 2³²: se lee con aritmética de coma flotante, no con operadores de bits de 32 bits |

El tiempo absoluto de un tick es `t0 + Σ dt_ms` y su precio, `Σ dprice / price_scale`
(las sumas corren sobre todos los ticks anteriores del día, de un tramo a otro).
Con los 948 740 ticks del 2026-09-30, `ticks.bin` pesa 4,85 MB (≈ 5,1 B por tick; las
cabeceras de 15 tramos suman 240 B). Un lector entero decodifica el día a tres
arreglos: tiempo y precio en `Int32Array` (el tiempo no pasa de 86 400 000 y el precio
cabe en `int32` por la guarda de abajo) y cantidad en `Float64Array`; el día
decodificado ocupa ≈ 16 B por tick.

**Memoria del job (regla, sin excepción).** El job codifica un lote de L1 en el tramo en
curso y, cuando el tramo se llena, lo escribe al objeto y lo suelta: en RAM nunca hay
más de un tramo (≈ 330 KB) además del lote. La página se arma leyendo `ticks.bin` de
vuelta por bloques de 1 MB y se transmite con gzip en streaming a un temporal que se renombra al
terminar: si el render falla a medias, la página vigente queda intacta (ADR-VZ-10).

`events.bin` se describe en Eventos exactos.

### Escala de precio

`price_scale` es **fijo por activo** e igual al tick de la cotización; nunca se
elige por día. Se declara en el código (`PRICE_SCALE_BY_ASSET`) y se escribe en
`index.json`. El precio en la cotización es `p / price_scale`; con 100, el
máximo representable es 21 474 836,47.

| Activo | `price_scale` |
|---|---|
| `BTCUSDT` | 100 |

El precio sale del `DECIMAL(18, 8)` de L1 como entero exacto (×10⁸) y se redondea
al tick más cercano (mitad al par) antes de calcular el delta. Un día siempre se
escribe: los ticks fuera del tick solo dejan el hallazgo `price_rounded`
(`warning`/`pass`; `details`: `day`, `count`, `max_abs_delta_int`), donde `count`
son los ticks del día fuera del tick y `max_abs_delta_int` la mayor distancia de
uno de ellos a su tick más cercano, en enteros de L1 (×10⁻⁸).
`price_unrepresentable` (`error`/`fail`) queda como guarda para un precio mayor
que `INT32_MAX / price_scale`: `TicksAccumulator.finish` lanza
`PriceUnrepresentable` y el día no se escribe. Detalle en
[TRD-viz §7.3](TRD/viz.md#73-ticksbin-los-ticks-del-día-sin-reducir)
y [§9.3](TRD/viz.md#93-tipos-de-chequeo-check_type).

### Eventos exactos

`events.bin` lleva los eventos de **todos** los θ del día, para que el navegador
dibuje cada franja en su instante real, derive de ellos las confirmaciones de
cada píxel y marque en el precio el tick exacto de cada punto. Son los eventos de
`events.parquet` que tocan el día (los mismos de `thetas[].events`), más la cola
pendiente del carry-over con su candidato. Sin cabecera, little-endian, siete
secciones consecutivas de `N` valores, con `N` el total de eventos del día (la
suma de `thetas[].events`); 25 bytes por evento. Las de cuatro bytes van primero y
las banderas al final, así cada sección queda alineada para `Int32Array` y
`Uint32Array` sin copiar:

| Sección | Tipo | Contenido |
|---|---|---|
| referencia | int32 | Milisegundos desde `t0` (`⌊µs / 1000⌋`) del tick de referencia; recortado a `[0, 86 400 000]` |
| confirmación | int32 | Lo mismo, del tick de confirmación (`confirm_time`) |
| extremo | int32 | Lo mismo, del tick extremo; en la cola pendiente, el candidato vigente |
| `reference_tick` | uint32 | Posición en `ticks.bin` (0 es el primer tick del día) del tick de referencia |
| `confirm_tick` | uint32 | Lo mismo, del tick de confirmación: el primero de su instante con el `confirm_price` de L2, no el último del grupo de empate |
| `extreme_tick` | uint32 | Lo mismo, del tick extremo; en la cola pendiente, el del candidato vigente si cae en el día |
| banderas | uint8 | Suma de bits de la tabla siguiente |

El θ en la posición `k` de `thetas` ocupa de `events_offset` a
`events_offset + events − 1` en **cada** sección, en orden de referencia. Los
tiempos de un θ no decrecen, y el extremo de un evento es la referencia del
siguiente. Un valor fuera del día se recorta al borde y se marca; el tick
extremo pertenece al evento que cierra, `(referencia, extremo]`, así que el evento
siguiente arranca en el tick que lo sigue (pero su referencia es ese mismo tick:
`extreme_tick` de `k` y `reference_tick` de `k + 1` son iguales). Un evento toca el
día si su referencia es anterior al último `agg_trade_id` del día y su extremo no es
anterior al primero (`first_agg_trade_id` y `last_agg_trade_id` del índice).

**Posición de un tick.** El job traduce el `agg_trade_id` de cada punto del evento
(`reference_agg_trade_id`, `confirm_agg_trade_id` y `extreme_agg_trade_id` de L2) a
su posición en `ticks.bin`: `id − first_agg_trade_id` mientras los ids son
consecutivos, y descontando los huecos de `agg_trade_id` que el proveedor tenga
dentro del día. El navegador nunca ve ids: lee la posición y toma tiempo, precio y
cantidad de los arreglos de `ticks.bin` ya decodificados. `reference_tick` y `extreme_tick` apuntan al tick de su `agg_trade_id`, salvo cuando ese
id es el de una confirmación: con el Overshoot vacío, L2 reinicia el extremo con la terna
de la confirmación (ADR-L2-03), así que `extreme_agg_trade_id = confirm_agg_trade_id` y el
precio del extremo es `confirm_price`, no el del último tick del grupo. Ese extremo toma
el mismo tick que `confirm_tick`, y la referencia del evento siguiente también
(`extreme_tick` de `k` = `reference_tick` de `k + 1`). `confirm_tick` no apunta al `confirm_agg_trade_id`, que es el
**último tick del grupo de empate** (ADR-L2-03) y puede tener otro precio que el
`confirm_price` de L2 (entre los ticks del grupo, el de precio mínimo que aún cumple el
umbral en un upturn y el de precio máximo en un downturn, ADR-L2-03): apunta al primer
tick del mismo instante, posterior a la referencia, cuyo precio es `confirm_price`, así
que su `agg_trade_id` es mayor que el de la referencia y menor o igual que
`confirm_agg_trade_id`, y el triángulo de la vista queda en el instante y el precio de la
confirmación (TRD-viz §7.5). Un punto que cae fuera del día (el que lleva la bandera de recorte) lleva el
centinela `0xFFFFFFFF`. Un id
dentro del día que no es un tick suyo es un error de entrada: la corrida falla y el día queda sin `index.json`.

| Bit | Bandera |
|---|---|
| `1` | alza |
| `2` | provisional |
| `4` | referencia recortada |
| `8` | confirmación recortada |
| `16` | extremo recortado |

Sin el bit `1` el evento es una baja. `provisional` marca la cola pendiente cuyo
candidato todavía puede cambiar (`provisional_from_s` no es `null`); si el
pendiente ya cerró, o su candidato cae después del día, no lleva la bandera. Una
cola cuyo candidato queda antes del fin del día **no** lleva eventos después de
él: los ticks posteriores no tienen todavía un evento que los cierre.

### Campos de `index.json`

Todos son obligatorios y van en este orden. `write_day` los escribe y la
prueba del contrato compara esta tabla con `INDEX_FIELDS`.

| Campo | Tipo | Descripción |
|---|---|---|
| `tiles_version` | string | semver del formato de los archivos del día (no la de la imagen); cambia con cualquier modificación de esta sección |
| `provider` | string | Proveedor de los ticks |
| `market` | string | Mercado |
| `asset` | string | Activo |
| `day` | string | Día UTC, `YYYY-MM-DD` |
| `t0` | integer | Inicio del día UTC en µs desde la época: el origen del tiempo relativo de `ticks.bin` y `events.bin` |
| `price_scale` | integer | Unidades de precio de `ticks.bin` por unidad de la cotización (ver Escala de precio); el precio es `p / price_scale` |
| `ticks` | integer | Ticks del día: la suma de los ticks de todos los tramos de `ticks.bin` |
| `ticks_chunk` | integer | Tamaño máximo de un tramo de `ticks.bin`, en ticks (65 536): ningún tramo declara más |
| `first_agg_trade_id` | integer | `agg_trade_id` del primer tick del día |
| `last_agg_trade_id` | integer | `agg_trade_id` del último tick del día |
| `ticks_file` | string | Nombre del archivo de ticks, `ticks.bin` |
| `events` | string | Nombre del archivo de eventos exactos, `events.bin` |
| `page` | string | Nombre de la página autocontenida del día, `index.html` |
| `thetas` | array | Un objeto por θ con eventos en `events.bin`, en el orden de sus bloques: `theta` (texto de ancho fijo de la partición de L2, `0.00010000`, de menor a mayor), `events` (filas de eventos que tocan el día, con la cola), `events_offset` (índice de su primer evento en cada sección de `events.bin`) y `provisional_from_s` (segundos desde `t0` desde los que la cola es provisional, o `null`) |
| `missing_thetas` | array | θ del catálogo sin eventos completos: no tienen bloque en `events.bin` |
| `input_hash` | string | Huella de los archivos de entrada; la calcula quien llama a `write_day` |
| `content_hash` | string | SHA-256 de los archivos: por cada uno en orden de nombre (`events.bin`, `ticks.bin`), el nombre, un byte nulo y sus bytes. No depende de `generated_at` |
| `generated_at` | string | Momento de la escritura, UTC, `YYYY-MM-DDTHH:MM:SSZ`; lo único del índice que cambia entre dos corridas idénticas |
| `image_version` | string | Versión de la imagen que escribió el día |

`latest.json` lleva `tiles_version`, `provider`, `market`, `asset` y `day`: es
mono-activo porque vive en la raíz.
