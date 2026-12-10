# Runbook: sonda de dimensionamiento de L2 (ADR-04)

Lo ejecuta el humano; ningún agente dispara `terraform.yml` ni `run-job.yml`.
Mide cuánta memoria y tiempo necesita el mes más pesado de BTCUSDT en L2 con
2, 4 y 8 vCPU en Cloud Run Jobs, y con eso alimenta la decisión ADR-04
(Cloud Run Jobs o Cloud Batch con Spot) y la configuración final del stack
`l2`. Mismo patrón que la [sonda de L1](sonda-l1.md) (TRD-L1 §14.1); aquí solo
cambia lo que L2 hace distinto. Referencia: [TRD-L2 §10.2 y §14](../TRD/l2.md).
ITSC-281 midió con la imagen 0.5.0 y ITSC-282 fijó 2 vCPU con esos números;
ITSC-286 remidió con la 0.5.2 y fijó 4 vCPU (ver "Redimensionamiento de vCPU con
la imagen 0.5.2"). Los números de ITSC-281 van en "Resultados".

## Regla de decisión (escrita antes de correr)

Se aplica sobre la corrida de **8 vCPU**, el techo de Cloud Run Jobs
(32 GiB / 8 vCPU / 168 h por tarea, ADR-L1-09). Si esa corrida no cumple, las
de 2 y 4 vCPU tampoco deciden nada.

- **Cloud Run Jobs** si se cumplen las dos:
  1. El mes más pesado cabe holgado en 8 vCPU / 32 GiB: sin OOM y
     RSS pico ≤ 75 % de 32 GiB (24.576 MiB). Es el mismo 75 % de la sonda de L1.
  2. El backfill completo cabe en una tarea de menos de 24 h: 109 × pared del
     mes más pesado < 86.400 s. L2 no usa task array (los meses se encadenan
     por carry-over), así que la pared del backfill es la suma de los meses.
     Multiplicar por 109 el mes más pesado es un techo: los demás meses tardan
     menos.
- **Cloud Batch con Spot** solo si falla alguna de las dos.

Esta regla decide *dónde* corre L2. Cuántos vCPU se fijan (2, 4 u 8) lo decide
la regla de "Redimensionamiento de vCPU con la imagen 0.5.2" (ITSC-286).

## Antes de empezar

1. El runbook de habilitación de [infra/README.md](../../infra/README.md)
   ("Habilitar el despliegue desde GitHub Actions") está completo: stack
   `data` aplicado (con `bucketIamAdmin` de `deploy-github` sobre `dc-events`),
   environment `gcp` creado y las variables `GCP_DEPLOY_SERVICE_ACCOUNT`,
   `GCP_PROJECT_ID`, `GCP_REGION` y `GCP_WIF_PROVIDER` cargadas.
2. La imagen `l2_dc_events:<versión>` está publicada en Artifact Registry
   (la versión de `layers/l2_dc_events/VERSION`; la publica el run de CI en
   `main`) y el stack `l2` está aplicado con ella: *Actions → Terraform →
   Run workflow*, `stack` = `l2`, `action` = `apply`, aprobado en el
   environment `gcp`. Debe existir el job `l2-backfill`.
3. ITSC-280 está en `main`: `run-job.yml` ofrece `l2-backfill` en `job` y el
   input `series_start`. Corre el workflow de `main` (o de una rama que lo
   incluya).
4. La landing tiene el `consolidated.parquet` de 2023-03 (lo dejó la sonda de
   L1, ITSC-213). Desde Cloud Shell:

   ```bash
   gcloud storage ls "gs://<bucket landing>/l1/provider=binance/market=spot/asset=BTCUSDT/year=2023/month=03/consolidated.parquet"
   ```

   Si no está, corre `l1-backfill` con `from` = `2023-03` antes de seguir.

## Mes más pesado

El mes más pesado es el ZIP mensual más grande de
`data/spot/monthly/aggTrades/BTCUSDT/`, el mismo criterio que L1: el tamaño del
ZIP es el proxy del número de filas, y el número de ticks es lo que mueve el
tiempo de L2. Vuelve a verificarlo con las opciones A o B de la
[sonda de L1](sonda-l1.md#mes-más-pesado) desde una máquina con acceso a
`data.binance.vision`. La última consulta (2026-09-25, 109 meses, de 2017-08 a
2026-08) dio:

| Puesto | Mes (YYYY-MM) | Bytes del ZIP |
| --- | --- | --- |
| 1 | 2023-03 | 2.658.089.884 |
| 2 | 2023-02 | 2.624.704.281 |
| 3 | 2022-11 | 2.460.042.801 |

Mes elegido: **2023-03**. Si al repetir la consulta otro mes lo supera, usa
ese mes en `from`, `to` y `series_start` de todas las corridas y en las
rutas de este runbook. La diferencia entre el puesto 1 y el 2 es de 1,3 %: si
queda así, 2023-03 sigue siendo el mes a medir.

Última verificación: 2026-09-30 (sin meses nuevos).

## Inputs de Run job

*Actions → Run job → Run workflow*, con estos inputs exactos y los mismos en
las tres corridas:

| Input | Valor |
| --- | --- |
| `job` | `l2-backfill` |
| `from` | `2023-03` |
| `to` | `2023-03` |
| `force` | marcado (`true`) |
| `series_start` | `2023-03` |

- `from` = `to` = `2023-03`: un solo mes. En `l2-backfill` el workflow pasa
  `--to` siempre que `to` venga, aunque sea igual a `from`. Con `to` vacío, en
  cambio, el backfill recorre hasta el último mes cerrado de L1 (desde la
  imagen 0.6.0, ITSC-285): la sonda no es eso, así que no lo dejes vacío. El
  2026-10-02 una corrida con `to` omitido procesó 42 meses en vez de uno
  (ITSC-292). L2 corre siempre en una sola tarea (`--tasks 1`), sin task
  array. Una corrida bien armada de un mes deja una sola línea `sonda:` y
  termina en 3 a 5 minutos.
- `series_start` = `2023-03` declara ese mes como el primero de la serie, y
  así arranca **en frío**, sin carry-over del mes anterior. Sin este input, la
  CLI toma `L2_SERIES_START` = `2017-08` del stack y el mes falla por falta del
  carry-over de 2023-02.
- `force` marcado: la primera corrida no lo necesita, pero la segunda y la
  tercera sí. La primera deja el `carry_over.parquet` de 2023-03 y la regla de
  reanudación (RF-L2-09) salta los meses que ya lo tienen: sin `force`, la
  corrida termina con "carry-over completo, se salta" en segundos, sin línea
  `sonda:`, y habrías medido nada. Marcarlo en las tres deja los mismos inputs
  y evita el error.
- La salida queda en `dc-events` bajo `year=2023/month=03`, escrita en frío, y
  cada corrida sobrescribe la anterior. No es la serie definitiva: el backfill
  de ITSC-284 (hija 8) la reescribe encadenada.

## Cambiar la CPU entre corridas

Las tres corridas cambian **solo la CPU**: 2, 4 y 8 vCPU, con la misma memoria
en las tres. La memoria es la mínima que Cloud Run exige para 8 vCPU, que son
**4 GiB**, contra un RSS local de ~300 MiB (TRD-L2 §10.2). Se mide con la misma
memoria para que la pared dependa solo de la CPU. Si `gcloud` rechaza `4Gi` con
8 vCPU, el error dice el mínimo vigente: usa ese valor en las tres.

Desde Cloud Shell, antes de cada corrida (`<cpu>` = `2`, `4` u `8`):

```bash
gcloud run jobs update l2-backfill \
  --project "<GCP_PROJECT_ID>" --region "<GCP_REGION>" \
  --cpu <cpu> --memory 4Gi --task-timeout 86400 --max-retries 0
```

Y compruébalo antes de lanzar:

```bash
gcloud run jobs describe l2-backfill --project "<GCP_PROJECT_ID>" --region "<GCP_REGION>" \
  --format='value(spec.template.spec.template.spec.containers[0].resources.limits,spec.template.spec.template.spec.timeoutSeconds,spec.template.spec.template.spec.maxRetries)'
```

- `--task-timeout 86400` (24 h) evita que el timeout provisional del stack (3600 s) corte
  una corrida de 2 vCPU que tarde más; lo que se mide es la pared real.
- `--max-retries 0` evita que un reintento sume otra corrida al run y deje
  dos líneas `sonda:`; un fallo se lee y se relanza a mano.
- **Es deriva temporal frente a Terraform.** El stack `l2` fija los valores
  finales (`infra/stacks/batch/l2/main.tf`, TRD-L2 §10.2): 4 vCPU, 4 GiB,
  1 reintento, 1200 s en `monthly` y 36.000 s en `backfill`, tras ITSC-286
  (antes, desde ITSC-282, eran 2 vCPU, 2400 s y 54.000 s). `apply` desharía los
  cambios de la sonda: no lo apliques entre corridas. El `apply` del final de
  "Redimensionamiento de vCPU con la imagen 0.5.2" cierra la deriva.

## Qué leer y qué anotar

En el log que vuelca el paso "Logs de la ejecución" del run:

- La línea `sonda: unit=binance/spot/BTCUSDT/2023-03 mode=backfill
  rss_peak_mib=<MiB> wall_s=<s> ticks=<n> cores=<n> ticks_s_core=<n>
  theta_ticks_s_core=<n>`:
  - `rss_peak_mib`: RSS pico de la tarea.
  - `wall_s`: pared de la unidad completa (lectura, 50 θ y escritura), no del
    arranque del contenedor.
  - `ticks`: ticks del mes; debe ser el mismo en las tres corridas.
  - `cores`: en las imágenes anteriores a 0.5.1, núcleos visibles de la
    máquina, **no** el límite de vCPU del job (la sonda del 2026-09-30 leyó 6,
    6 y 9 con 2, 4 y 8 vCPU configurados). Desde ITSC-289 es el límite
    efectivo y `cores_visible` conserva el dato viejo; aun así, valida la
    config con `gcloud run jobs describe`.
  - `ticks_s_core` = `ticks / wall_s / cores` y `theta_ticks_s_core` es lo
    mismo por los 50 θ (la unidad del benchmark de `dc_core`). Por lo dicho
    en `cores`, recalcúlalos dividiendo por el vCPU configurado.
- Las líneas `θ=<θ> eventos=<n> events_content_hash=... carry_over_content_hash=...`,
  una por θ (50), y `eventos cerrados por θ: min=<n> max=<n>`. Con las tres
  corridas sobre los mismos datos, eventos y hashes deben coincidir entre ellas:
  el resultado no depende de la CPU.
- Los `events_summary` (uno por θ) están también en el lago de hallazgos, no
  solo en el log. Para confirmarlos, desde Cloud Shell:

  ```bash
  gcloud storage cp -r "gs://<bucket dq-findings>/l2/detected_date=<fecha de la corrida>" /tmp/dq
  python3 -c "
  import pyarrow.compute as pc, pyarrow.parquet as pq
  t = pq.read_table('/tmp/dq')
  t = t.filter(pc.and_(pc.equal(t['check_type'], 'events_summary'),
                       pc.and_(pc.equal(t['year'], 2023), pc.equal(t['month'], 3))))
  print(t.num_rows, t.select(['run_id', 'metric_value', 'details']).to_pylist()[:3])"
  ```

  Esperas 50 filas por corrida (una por θ), todas con el mismo `run_id`. Si ese
  día hubo más de una corrida, verás 50 filas por cada `run_id`.

En el resumen del run ("Resumen de la ejecución"): el estado (Exitosa o
Fallida) y las tareas fallidas.

Una ejecución Fallida no siempre es un OOM. Distingue la causa en el log:

- **OOM**: aparece "Memory limit of ... exceeded". El proceso muere con
  SIGKILL, el `finally` de la CLI no corre y **no hay línea `sonda:`**. Con
  4 GiB sería un hallazgo grande (el RSS local es ~300 MiB): anótalo y avisa,
  no subas la memoria por tu cuenta sin dejarlo dicho.
- **Timeout**: la tarea termina al alcanzar `--task-timeout`, sin mensaje de
  memoria. Con 24 h sería una señal clara para la regla de decisión.
- **Error de uso** (código 2, sin `sonda:`): falta `series_start`, rango
  inválido o variables de entorno ausentes. Lo dice el log.
- **Falta la landing de 2023-03** (código 1): revisa el paso 4 de "Antes de
  empezar".

## Costo y extrapolación

Con `s` = `wall_s` y la config de la corrida (`c` vCPU, `m` GiB):

- vCPU-s = `c` × `s`; GiB-s = `m` × `s`.
- **Costo de la corrida a precio de lista**: vCPU-s × tarifa de vCPU-s +
  GiB-s × tarifa de GiB-s, sin descontar el cupo gratis. Toma las tarifas de
  <https://cloud.google.com/run/pricing> el día de la corrida, para la región de
  `GCP_REGION` y para jobs (se cobran como CPU asignada durante toda la
  ejecución, no por solicitud), y anótalas junto con la fecha. Sin tarifas
  anotadas, la columna de costo queda sin llenar.
- **Extrapolación a 109 meses**: pared total = 109 × `s`, en horas y contra el
  tope de 24 h (86.400 s) de una tarea; GiB-s y vCPU-s ×109. Es un techo
  (2023-03 es el mes más pesado y los demás tardan menos), con el backfill
  secuencial en una sola tarea.
- **Contra el cupo gratis mensual** (360.000 GiB-s y 180.000 vCPU-s, los mismos
  de la sonda de L1): ×109 sobre el cupo, y el excedente facturable =
  (total − cupo) × tarifa, con mínimo 0. El cupo lo comparten todos los jobs y
  servicios del mes (L1 incluido): si el backfill cae en el mismo mes que uno
  de L1, el cupo disponible es menor.

## Resultados

Medido por el humano el 2026-09-30, con `run-job.yml` desde `main` sobre
`l2-backfill`, `from` = `to` = `series_start` = `2023-03` y `force` = `true`.

Tarifas de lista de Cloud Run Jobs (Default, sin CUD), consultadas el
2026-09-30 en <https://cloud.google.com/run/pricing>: vCPU-s 0,000018 USD,
GiB-s 0,000002 USD, región `us-east1`.

**Sonda (mes 2023-03)**, imagen `l2_dc_events:0.5.0`, 4 GiB, `force` = `true`,
sin reintentos, timeout de 24 h. `ticks` = 190.227.841 en las tres corridas.
Ticks/s por core se calculó con el **vCPU configurado**, no con el `cores` del
log (ver hallazgo abajo).

| Corrida | Fecha | URL del run | Config | RSS pico (MiB) | Pared (s) | Ticks/s por core | GiB-s | vCPU-s | Costo de la corrida (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-09-30 | [36744329462](https://github.com/byroncz/intrinsica/actions/runs/36744329462) | 2 vCPU, 4 GiB | 446 | 292,2 | 325.510 | 1.168,8 | 584,4 | 0,0129 |
| 2 | 2026-09-30 | [36747509163](https://github.com/byroncz/intrinsica/actions/runs/36747509163) | 4 vCPU, 4 GiB | 446 | 261,5 | 181.862 | 1.046,0 | 1.046,0 | 0,0209 |
| 3 | 2026-09-30 | [36749897862](https://github.com/byroncz/intrinsica/actions/runs/36749897862) | 8 vCPU, 4 GiB | 445 | 301,1 | 78.972 | 1.204,4 | 2.408,8 | 0,0458 |

Ticks/s por core (θ × 50, la unidad del benchmark de `dc_core`): 16.275.483,
9.093.109 y 3.948.602. La línea `sonda:` reportó 108.503, 121.241 y 70.197
(5.425.161, 6.062.073 y 3.509.868 por θ) porque divide por `cores` (6, 6 y 9).

**Extrapolación a los 109 meses** (backfill secuencial en una tarea, techo con
el mes más pesado)

| Corrida | Pared total (h) | Contra 24 h | GiB-s ×109 | vs cupo (360.000) | vCPU-s ×109 | vs cupo (180.000) | Costo del backfill, con cupo (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 vCPU | 8,85 | 36,9 % | 127.399 | 35,4 % | 63.700 | 35,4 % | 0,00 |
| 4 vCPU | 7,92 | 33,0 % | 114.014 | 31,7 % | 114.014 | 63,3 % | 0,00 |
| 8 vCPU | 9,12 | 38,0 % | 131.280 | 36,5 % | 262.559 | 145,9 % | 1,49 |

El costo con cupo del 8 vCPU es el excedente de vCPU-s (82.559) × tarifa. A
precio de lista y sin cupo, el backfill costaría 1,40, 2,28 y 4,99 USD. Si L1
consumió cupo ese mes, el excedente sube.

**Veredicto según la regla de decisión** (sobre la corrida de 8 vCPU):
**Cloud Run Jobs**.

1. RSS pico 445 MiB de 24.576 MiB (1,8 %), sin OOM.
2. 109 × 301,1 s = 32.820 s (9,12 h) < 86.400 s: 38 % del tope de 24 h.

Cloud Batch con Spot no hace falta.

- Verificación del mes más pesado: 2026-09-30. El ranking del 2026-09-25
  cubre los 109 meses hasta 2026-08 y no hay meses nuevos; 2023-03 sigue
  siendo el mayor.
- Estado de cada ejecución: Exitosa en las tres, sin OOM ni timeout.
- Consistencia entre corridas: `ticks` igual y `events_summary` con
  `status=pass` en los 50 θ en las tres. No se anotaron los hashes por θ.
- Memoria: 4 GiB funcionó con 2, 4 y 8 vCPU (verificado con `gcloud run jobs
  describe`). El RSS no cambia con la CPU: ~445 MiB.

**Hallazgos para ITSC-282**

- **La pared no baja con más vCPU**: 292,2 s con 2, 261,5 con 4 y 301,1 con 8.
  Pasar de 2 a 8 vCPU cuadruplica vCPU-s y costo sin ganar tiempo. Con una
  sola corrida por config, la diferencia entre 261 y 301 s puede ser ruido;
  lo sólido es que más CPU no acelera. Es lo que ITSC-282 debe pesar al elegir
  los vCPU; esta sonda no explica la causa. La separa por fase la
  "Corrida por fases (ITSC-289)" del final.
- **`cores` no es el límite del job.** La línea `sonda:` reportó 6, 6 y 9
  cores (los visibles de la máquina) contra 2, 4 y 8 configurados. Por eso
  `ticks_s_core` y `theta_ticks_s_core` de la línea `sonda:` no sirven: usa
  los de la tabla. Desde ITSC-289 la sonda lee la cuota del cgroup y reporta
  `cores` (límite efectivo) y `cores_visible` por separado; estos números
  de 2026-09-30 son de la imagen anterior y conservan el `cores` visible.

## Corrida por fases (ITSC-289)

La sonda de arriba dice *cuánto* tarda el mes más pesado, no *dónde*. Desde la
versión 0.5.1 de la imagen, la línea `sonda:` y el hallazgo `unit_timing`
separan el tiempo por fase. Una sola corrida, sobre 2023-03, con la
configuración vigente del stack `l2` (no cambies CPU ni memoria: lo que se mide
es esa config).

**Cómo correrla.** Tras el `apply` del stack `l2` con la imagen 0.5.1 o
posterior, *Actions → Run job* con los inputs de "Inputs de Run job" (`job` =
`l2-backfill`, `from` = `to` = `series_start` = `2023-03`, `force` marcado).

**Qué leer en la línea `sonda:`:**

| Campo | Qué es |
| --- | --- |
| `cores` | Límite efectivo de CPU: cuota del cgroup (`cpu.max`) o, sin ella, los cores visibles. `ticks_s_core` y `theta_ticks_s_core` se calculan con él. |
| `cores_visible` | Lo que ve la máquina (`sched_getaffinity`); es el `cores` de la sonda anterior. |
| `cores_source` | Quién fijó `cores`: `cgroup-v2`, `cgroup-v1` o `affinity`. Si sale `affinity` en Cloud Run, la cuota no es legible desde el contenedor y `cores` no es fiable: vale el vCPU de `gcloud run jobs describe`. |
| `read_s` | Lo que el hilo principal esperó por la landing: abrir el archivo y, por cada row group, lo que tardó en llegar el que pidió el lector anticipado (ITSC-290; 0.5.1 lo medía en serie). |
| `decode_s` | Parquet a Arrow: CPU del hilo lector. No es pared del principal: no entra en la suma de abajo. |
| `detect_s` | El fan-out de los 50 θ, pared del hilo principal. |
| `detect_cpu_s` | CPU del hilo principal durante el fan-out (`thread_time`). Con `detect_s` distingue un detector lento (CPU ≈ pared de su parte) de uno desalojado (CPU mucho menor que la pared: lo frena la cuota o otros hilos). |
| `fanout_threads`, `write_workers` | Hilos que usó el fan-out (`ceil(cores)`, acotado a `cores_visible`) y escritores de Parquet (`round(cores)`). Los decide `cpu.py`. |
| `carry_s` | Cargar el carry-over del mes anterior (50 lecturas). Cero en frío. |
| `wait_s` | El hilo principal esperando a los escritores (incluye la publicación final). |
| `write_s` | Codificar y subir Parquet (eventos y carry-over), **sumado entre los hilos de escritura**: puede pasar de `wall_s`. |
| `other_s` | `wall_s` menos `carry_s`, `read_s`, `detect_s` y `wait_s`. Es lo que ninguna fase explica; incluye emitir los hallazgos. |
| `row_groups`, `bytes_in` | Row groups del mes y bytes comprimidos de las tres columnas que L2 lee. |
| `cpu_throttled_s` | Segundos que el cgroup estuvo frenado por agotar su cuota durante la unidad. Si es alto, parte de `read_s` es CPU estrangulada, no I/O. |

`read_s`, `detect_s`, `carry_s` y `wait_s` son pared del hilo principal y se
suman con `other_s` hasta `wall_s`; `decode_s`, `detect_cpu_s` y `write_s` no
entran en esa suma porque corren en otros hilos o miden CPU. Para saber si la escritura es el cuello,
compara `wait_s` con `wall_s`.

**Dónde queda el dato sin leer logs.** El hallazgo `unit_timing` (uno por mes,
`metric_value` = `wall_s`, el resto en `details`) va al lago `dq-findings` con
cada unidad, así que el backfill de ITSC-284 deja 109 puntos. Desde Cloud
Shell, con el `gcloud storage cp` de "Qué leer y qué anotar":

```bash
python3 -c "
import json, pyarrow.compute as pc, pyarrow.parquet as pq
t = pq.read_table('/tmp/dq')
t = t.filter(pc.equal(t['check_type'], 'unit_timing'))
for r in t.select(['year', 'month', 'metric_value', 'details']).to_pylist():
    print(r['year'], r['month'], r['metric_value'], json.loads(r['details']))"
```

**Qué anotar.** La línea `sonda:` completa va al README de la capa
("Dónde se va el tiempo en la nube") y a la card ITSC-289, con un párrafo: qué
fase domina y qué optimización propone la card siguiente.

## Corrida antes y después (ITSC-290)

ITSC-290 cambia la tubería de L2 (GIL, hilos según la cuota, lectura anticipada,
Parquet sin diccionario) sin tocar la salida. Esta corrida mide cuánto bajó la
pared de 2023-03 en la nube.

**Antes** es la línea base de 0.5.1 en el mismo host: pared 613 a 733 s en
cuatro corridas (ITSC-289). Si el host cambió o hay dudas, repite una corrida
con 0.5.1. **Después** es una corrida de la versión 0.5.2 o posterior, con los
mismos inputs de "Inputs de Run job" (`job` = `l2-backfill`, `from` = `to` =
`series_start` = `2023-03`, `force` marcado) y la config vigente del stack
`l2` (no cambies CPU ni memoria).

**Qué comparar.** `wall_s` de las dos, con `cores` y `cores_visible` al lado: la
cuota que entrega Cloud Run varía entre corridas (1,61, 1,86 y 1,97 para
2 vCPU) y un `cores_visible` distinto cambia cuántos hilos usa 0.5.1. La meta
de la card es `wall_s` ≤ 50 % de la línea base de 0.5.1 en el mismo host. Anota
también `fanout_threads` (debe ser 2), `write_workers` (2), `detect_cpu_s`
frente a `detect_s`, `wait_s` y `cpu_throttled_s`.

**Regla de decisión posterior** (no es parte de la card): si `other_s` más las
esperas (`wait_s` y `read_s`) siguen por encima del 20 % de `wall_s`, la
cáscara Python estorba y se abre la card de mover la tubería a Rust. Si no, la
frontera Rust/Python se queda como está.

**Qué anotar.** La línea `sonda:` completa de las dos corridas va al README de
la capa ("Corrida en la nube, antes y después de ITSC-290") y a la card
ITSC-290, con un párrafo: cuánto bajó la pared y qué fase domina ahora.

## Redimensionamiento de vCPU con la imagen 0.5.2 (ITSC-286)

La sonda de ITSC-281 no decidía el tamaño: con 0.5.0 la pared no cambiaba entre
2, 4 y 8 vCPU (292, 262 y 301 s) porque el detector corría con un hilo y los
escritores esperaban el GIL. Con 0.5.2 (ITSC-290) el job sí usa su cuota, así
que se repitió la sonda de 2023-03 con los tres tamaños. Solo cambia la CPU:
memoria 4 GiB, `force`, `from` = `to` = `series_start` = `2023-03`, sin
reintentos y con `--task-timeout 86400`, como en "Cambiar la CPU entre corridas".
1 vCPU se descartó sin medir: a 2 vCPU el cgroup ya frenó 99,4 s, y con uno solo
la pared se duplicaría.

### Regla de decisión

Se escribió antes de aplicarla, con un desempate que se agregó al ver los datos
(lo explica el punto 2):

1. **Candidatos:** los tamaños cuya pared del mes más pesado cumple 6× contra el
   timeout de `monthly` (el 6× de L1) y cuyo backfill de 109 meses cabe en
   menos de 86.400 s con 1,5× de holgura.
2. **Elección:** el de menor costo de lista por mes. **Desempate:** dos costos a
   menos de 10 % entre sí cuentan como iguales, porque un mes cuesta centavos y
   el backfill entero cae dentro del cupo gratis; en un empate gana el de menor
   pared. Un tamaño con `cpu_throttled_s` > 10 % de `wall_s` solo gana si no
   hay otro en el empate: está limitado por la CPU y su pared depende de la
   cuota que Cloud Run entregue (1,61 a 1,97 de 2 en 0.5.x).
3. **Techo del escalado**, para decir qué frena a los tamaños mayores: si
   `cpu_throttled_s` sigue alto a 4 vCPU, el techo es la CPU. Si la pared se
   estanca entre 4 y 8 con freno cero, el techo es el θ pesado (21 % de los
   eventos en un hilo) o la subida a GCS, y va a una card nueva; no se arregla
   en esta.

### Mediciones

Mes 2023-03, 190.227.841 ticks y 237 row groups en las tres. 2 vCPU corrió con
la imagen 0.5.2 y 4 y 8 vCPU con la 0.6.0, que no cambia el rendimiento (solo
la frontera por θ de ITSC-285). Tarifas de lista del 2026-09-30 (vCPU-s
0,000018 USD, GiB-s 0,000002 USD, `us-east1`), las mismas de la sonda de
ITSC-281.

| vCPU | Run | Imagen | `wall_s` | `cores` | `cores_visible` | `fanout_threads` | `write_workers` | `detect_s` | `detect_cpu_s` | `wait_s` | `cpu_throttled_s` | RSS pico (MiB) | vCPU-s | GiB-s | Costo de lista (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | [36956085713](https://github.com/byroncz/intrinsica/actions/runs/36956085713) | 0.5.2 | 311,7 | 1,86 | 5 | 2 | 2 | 275,1 | 231,1 | 31,2 | 99,4 | 487 | 623,4 | 1.246,8 | 0,0137 |
| 4 | [37061790059](https://github.com/byroncz/intrinsica/actions/runs/37061790059) | 0.6.0 | 184,1 | 3,944 | 5 | 4 | 4 | 135,2 | 106,3 | 43,2 | 4,5 | 489 | 736,4 | 736,4 | 0,0147 |
| 8 | [37069958118](https://github.com/byroncz/intrinsica/actions/runs/37069958118) | 0.6.0 | 133,4 | 7,441 | 9 | 8 | 7 | 75,6 | 13,8 | 51,3 | 0,0 | 491 | 1.067,2 | 533,6 | 0,0203 |

- **De la corrida de 4 vCPU solo vale la primera línea `sonda:`**, la de 2023-03.
  Esa ejecución siguió hasta 2026-08 porque `l2-backfill` no pasaba `--to` si
  era igual a `from` (ITSC-292, corregido en `main`); las demás líneas son de
  otros meses.
- **`detect_cpu_s` solo es comparable entre 2 y 4 vCPU.** Es la CPU del hilo
  principal; con 8 hilos en el fan-out ese hilo solo reparte, así que baja a
  13,8 s y no es el costo del detector.
- `write_s` (164,0, 165,9 y 173,3 s, sumados entre hilos) casi no cambia: el
  trabajo de codificar y subir es el mismo, solo se reparte entre más hilos.
- `read_s` 1,2, 1,1 y 1,9 s; `decode_s` 21,7, 24,3 y 21,1 s; `carry_s` 0 (en
  frío). La lectura anticipada de ITSC-290 dejó de ser un cuello.
- RSS pico 487 a 491 MiB: no depende de la CPU y sube ~40 MiB frente a 0.5.0
  (446), lo que permite `L2_READ_AHEAD` = 2. Son 12 % de 4 GiB.

### Lectura

| Paso | Pared | Costo de lista | `cpu_throttled_s` / `wall_s` | `wait_s` / `wall_s` |
| --- | --- | --- | --- | --- |
| 2 → 4 vCPU | −40,9 % (1,69×; ideal 2×) | +7,4 % | 31,9 % → 2,4 % | 10,0 % → 23,5 % |
| 4 → 8 vCPU | −27,5 % (1,38×; ideal 2×) | +37,7 % | 2,4 % → 0,0 % | 23,5 % → 38,5 % |

- **2 vCPU está limitado por la CPU:** el cgroup lo frenó 99,4 s de 311,7 (32 %).
  Su pared depende de la cuota entregada, y la de 0.5.1 varió 613 a 733 s entre
  corridas del mismo tamaño.
- **A 4 vCPU el freno casi desaparece** (4,5 s, 2,4 %). El techo ya no es la
  CPU.
- **De 4 a 8 el escalado se acaba sin freno.** Con `cpu_throttled_s` = 0 la
  pared solo baja 27 % por el doble de CPU, y `wait_s` pasa de 23 % a 38 % de la
  pared: el hilo principal termina de repartir y espera a los escritores. Es la
  firma de un tramo serial al final, no de falta de CPU. La medición no separa
  si es el θ pesado (21 % de los eventos en un hilo, también en el escritor) o
  la subida a GCS; es la card ITSC-293 (ver abajo), no se arregla aquí.

### Decisión: 4 vCPU y 4 GiB

| Tamaño | Costo de lista por mes (USD) | Backfill de 109 meses: pared | Backfill: vCPU-s / GiB-s, contra el cupo (180.000 / 360.000) | Backfill a precio de lista (USD) |
| --- | --- | --- | --- | --- |
| 2 vCPU | 0,0137 | 33.975 s (9,44 h) | 67.951 (37,7 %) / 135.901 (37,7 %) | 1,49 |
| 4 vCPU | 0,0147 | 20.067 s (5,57 h) | 80.268 (44,6 %) / 80.268 (22,3 %) | 1,61 |
| 8 vCPU | 0,0203 | 14.541 s (4,04 h) | 116.325 (64,6 %) / 58.162 (16,2 %) | 2,21 |

(109 × el mes más pesado, techo; el cupo es compartido con L1.)

Aplicada la regla:

1. Los tres tamaños son candidatos: 6× la pared de 8 vCPU son 800 s y 6× la de
   2 vCPU, 1.870 s, y los 109 meses caben en 9,4 h como máximo.
2. Por costo de lista gana 2 vCPU (0,0137 USD), pero por **0,001 USD al mes**,
   menos de 10 % de diferencia con 4 vCPU (0,0147): son un empate. El backfill
   entero cabe en el cupo gratis con cualquiera de los tres, así que en dinero
   real la diferencia es cero. En el empate gana la pared (−41 %) y 2 vCPU,
   además, está limitado por la CPU (32 % de freno). **Se elige 4 vCPU.**
   El desempate lo propuso el arquitecto al ver los números; sin él, la regla
   literal daba 2 vCPU. Queda escrito para que no parezca otra cosa.
3. 8 vCPU cuesta 38 % más que 4 por 27 % menos de pared, y sin freno: lo que
   frena ya no es la CPU. No se justifica hasta que la card siguiente resuelva
   el tramo serial.

**Timeouts** (`infra/stacks/batch/l2/main.tf`):

- `monthly` = **1200 s**: 6× 184,1 s = 1.105 s, redondeado hacia arriba (6,5×).
  Cubre también una cuota de 2 vCPU con freno, que es el peor caso de la
  imagen anterior.
- `backfill` = **36.000 s** (10 h): 1,79× el techo de 109 × 184,1 s (20.067 s).
  La regla de L2 pide al menos 1,5× y no más de 86.400 s.
- `max_retries` = 1, igual que antes.

**Siguiente card, ITSC-293 (no se arregla aquí):** separar el tramo serial que aparece con
8 vCPU: `wait_s` del 38 % con freno cero. Medir qué θ cierra último y cuánto
tarda su escritura, y comparar con la subida a GCS. Si es el θ pesado, partir su
escritura o repartir mejor el fan-out; si es la subida, paralelizarla.

### Deriva a cerrar

La última corrida dejó `l2-backfill` en 8 vCPU, 4 GiB, 86.400 s y sin
reintentos por `gcloud run jobs update`. El `apply` del stack `l2` lo lleva a
4 vCPU, 4 GiB, 36.000 s y 1 reintento, y deja `l2-monthly` en 4 vCPU, 4 GiB,
1.200 s y 1 reintento. Lo aplica el humano en *Actions → Terraform → `l2` →
`apply`*. El plan debe mostrar cambios de `cpu`, `timeout` y `max_retries` en
`l2-backfill` y de `cpu` y `timeout` en `l2-monthly`; la memoria no cambia.
En `l2-backfill` el plan también puede quitar `client` y `client_version`, que
`gcloud run jobs update` deja puestos y el módulo no fija; es parte de cerrar la
deriva (ver `infra/README.md`). Cualquier otro cambio es una sorpresa y se
revisa antes de aprobar.

## El tramo serial a 8 vCPU (ITSC-293)

ITSC-286 dejó una pregunta: a 8 vCPU, con `cpu_throttled_s` = 0, la pared de
2023-03 (133,4 s) solo bajó 27 % y `wait_s` subió a 38 %. ¿Frena el θ pesado o
la subida a GCS? La imagen 0.8.0 separa las dos cosas en la sonda. **Esta
sección tiene la medición de laboratorio, lo que falta medir en la nube, cómo
leerlo y las optimizaciones con su ganancia esperada.** La corrida en Cloud Run
la dispara el humano; mientras no esté, 4 vCPU se queda como está.

### Qué agrega la imagen 0.8.0

La línea `sonda:` y el hallazgo `unit_timing` (detalle en
[data-contracts.md](../data-contracts.md) y en el README de la capa) suman:

| Campo | Qué dice |
| --- | --- |
| `open_s` | Abrir los 50 archivos de eventos, en el hilo principal, antes de leer. Costo fijo por mes. |
| `backpressure_s`, `drain_s`, `publish_s` | Las tres partes de `wait_s`: el principal bloqueado mientras detecta (escritores atrasados), vaciar las colas tras el último tramo, y cerrar y mover los 100 archivos. |
| `encode_s`, `close_s`, `move_s`, `carry_write_s` | Desglose de `write_s`, sumado entre hilos: codificar (en GCS incluye la subida en streaming), cerrar el archivo, moverlo (copia y borrado) y escribir el carry-over. |
| `heavy_theta`, `heavy_theta_s`, `heavy_theta_events` | El θ que más tiempo de escritura sumó. |
| `last_theta`, `last_theta_events_done_s`, `last_theta_done_s` | El θ que escribió su último tramo al final, y cuándo (desde el inicio de la unidad). |
| `theta_timing` (solo en el hallazgo) | Una fila por θ: `events`, `open_s`, `encode_s`, `close_s`, `move_s`, `carry_write_s`, `events_done_s`, `done_s`, `blocked_s`, `queued_s`. |

`blocked_s` reparte la espera del principal: cada vez que `submit` o `wait`
esperan un tramo, la espera se carga al θ cuyo bloque terminó último. La suma
de `blocked_s` es `backpressure_s` + `drain_s` (en laboratorio, 0,611 de 0,654 s).
`queued_s` es lo que los bloques de un θ esperaron en cola antes de que un hilo
los tomara. `done_s` mide el orden de la cola de publicación, no quién tardó:
para saber quién cierra último se usa `events_done_s`.

### Medición de laboratorio (2020-01, 8 cores, imagen 0.8.0)

14,05 M ticks, `taskset -c 0-7`, disco local (sin GCS: `close_s` y `move_s` son
~0). Los números sirven para ver la forma, no para predecir la nube.

```
sonda: ... wall_s=3.4 ... read_s=0.1 decode_s=0.7 detect_s=2.2 detect_cpu_s=0.6 write_s=14.3 carry_s=0.0 wait_s=1.0 other_s=0.1 ... fanout_threads=8 write_workers=8 open_s=0.0 backpressure_s=0.7 drain_s=0.0 publish_s=0.3 encode_s=13.6 close_s=0.0 move_s=0.0 carry_write_s=0.6 heavy_theta=10000 heavy_theta_s=1.4 heavy_theta_events=2080306 ... cpu_throttled_s=0.0
```

- **El θ pesado existe pero no frena aquí.** θ = 10000 tiene 17,1 % de los
  eventos y escribe 1,4 s de 3,4 s de pared (42 %), pero todos los θ terminan
  su último tramo junto con la detección (`events_done_s` ≈ 3,0 s de 3,3). La
  espera (1,0 s, 30 % de la pared) se reparte entre muchos θ, ninguno pasa de
  0,08 s.
- **El fan-out sí está desbalanceado, y eso no es `wait_s`.** `dc_core` reparte
  los 50 θ en grupos contiguos de `ceil(50 / hilos)` y cada tramo de 65 536
  ticks espera al grupo más lento. Como los θ van de menor a mayor, el primer
  grupo junta los θ con más eventos y el último queda con un solo θ. Costo de
  detección por θ medido en un hilo (`sandbox.local/itsc293/detect_per_theta.py`,
  suma 7,25 s):

  | Hilos | Reparto | Pared del fan-out | Contra el ideal (suma ÷ hilos) |
  | --- | --- | --- | --- |
  | 8 | contiguo (hoy) | 1,45 s | 1,60× |
  | 8 | intercalado (θ `i` al hilo `i % hilos`) | 1,06 s | 1,17× |
  | 8 | voraz por costo medido | 0,99 s | 1,09× |
  | 4 | contiguo (hoy) | 2,36 s | 1,31× |
  | 4 | intercalado | 1,92 s | 1,06× |

  Es coherente con la nube: de 4 a 8 vCPU `detect_s` bajó 1,79× (135,2 a
  75,6 s) y no 2×; el modelo da 2 × 1,31 ÷ 1,60 = 1,64×.

### Qué falta: la corrida en la nube

Una corrida de 2023-03 a 8 vCPU con la imagen 0.8.0, mismos inputs y misma
deriva temporal que en "Cambiar la CPU entre corridas" (`--cpu 8 --memory 4Gi
--task-timeout 86400 --max-retries 0`; el `apply` posterior la cierra). Anota la
línea `sonda:` completa y imprime la tabla por θ desde el lago de hallazgos,
con el `gcloud storage cp` de "Qué leer y qué anotar":

```bash
python3 -c "
import json, pyarrow.compute as pc, pyarrow.parquet as pq
t = pq.read_table('/tmp/dq')
t = t.filter(pc.equal(t['check_type'], 'unit_timing'))
t = t.filter(pc.and_(pc.equal(t['year'], 2023), pc.equal(t['month'], 3)))
d = json.loads(t['details'][0].as_py())
rows = sorted(d['theta_timing'], key=lambda r: -r['blocked_s'])
print({k: v for k, v in d.items() if k != 'theta_timing'})
for r in rows[:10]: print(r)"
```

**Regla de lectura (escrita antes de correr).** Con `espera` = `backpressure_s`
+ `drain_s` y `top` = el θ de mayor `blocked_s`:

1. **θ pesado** si `top.blocked_s` ≥ 50 % de `espera`, o si `top.encode_s` por
   sí solo pasa de `detect_s`. Un θ escribe en serie y frena a los 49 restantes.
   Si además su `queued_s` es alto con `encode_s` bajo, el cuello es la serie
   de su cola y no su codificación.
2. **Subida a GCS** si `blocked_s` se reparte (ningún θ pasa de 20 % de
   `espera`) y la latencia por archivo supera 0,3 s: (`close_s` + `move_s`) ÷ 50
   archivos de eventos, o `carry_write_s` ÷ 50 carry-overs. Son sumas entre
   hilos, por eso se dividen por archivo. `publish_s` es pared y ya contiene
   ambas: se compara con `wait_s` aparte, no se suma a ellas.
3. **Pool de escritura corto** si `blocked_s` se reparte, `queued_s` es alto en
   muchos θ y `write_s` ÷ (`write_workers` × `wall_s`) pasa de 0,8, o si
   `encode_s` ÷ `write_workers` es comparable a `wall_s`.
4. En cualquier caso, `detect_s` contra la suma de CPU de detección dice cuánto
   del techo es el reparto del fan-out (la tabla de arriba lo predice).

### Optimizaciones propuestas y ganancia esperada

Sobre 133,4 s a 8 vCPU (`detect_s` 75,6 + `wait_s` 51,3 + `read_s` 1,9 + `other_s`
4,6). Las cifras son proyecciones con la medición de ITSC-286 y la de
laboratorio; la corrida de arriba las confirma o las descarta.

| # | Cambio | Qué ataca | Ganancia esperada a 8 vCPU | Riesgo |
| --- | --- | --- | --- | --- |
| A | Repartir los θ al fan-out de forma intercalada (o voraz) en `dc_core`, no en grupos contiguos | `detect_s` | 75,6 s → ~55 s (×1,17 ÷ 1,60): −20 s, −15 % de la pared. A 4 vCPU, 135,2 → ~109 s (−14 % de 184,1) | Cambia `shared/dc_core` y `dc_pyo3`: sube la versión de las cuatro capas. El resultado no cambia (los θ son independientes); los hashes deben ser iguales. |
| B | Si la regla da "θ pesado": codificar los row groups del θ pesado en paralelo, o aliviar su codificación (ZSTD de menor nivel solo para θ con más de N eventos) | `wait_s` | Hasta 51,3 s (techo: sin espera, 133,4 → 82,1 s, −38 %); lo real depende de cuánto de la espera es de ese θ | El contrato de salida es un archivo por θ y mes: no se parte en archivos. |
| C | Si la regla da "subida": cerrar y mover los archivos con más hilos que CPU (es E/S) | `publish_s`, `close_s`, `move_s` | Hasta `publish_s` | Un pool aparte de los escritores de CPU. |

Con A sola, la pared a 8 vCPU baja a ~113 s (−15 %) si la espera no crece, y su
costo de lista por mes a ~0,017 USD (0,0203 × 113 ÷ 133,4), 17 % sobre el de
4 vCPU de hoy (0,0147). Con A y B, hasta ~62 s (el piso es `read_s` + `other_s`
+ `detect_s` tras A) y ~0,009 USD. El rango es amplio porque no se sabe cuánto de
la espera es del θ pesado: lo dice la corrida de arriba.

**Regla para el tamaño, a aplicar sobre corridas de 4 y 8 vCPU con la imagen que
traiga la optimización que salga de la regla de lectura:** 8 vCPU reemplaza a
4 si su costo de lista por mes queda a menos de 10 % del de 4 vCPU y su pared es
al menos 25 % menor. Hoy no se cumple (+38 % de costo por −27 % de pared) y
**4 vCPU se mantiene**; ADR-04 no se reabre con lo medido hasta aquí.

### Costo fijo por mes (ampliación de ITSC-284)

Los meses livianos de 2017 (61 mil a 546 mil ticks, `detect_s` < 1 s) tardaron
13 a 23 s a 4 vCPU en el backfill `l2-backfill-gkdlr`, por un costo que no
depende de los ticks: `carry_s` ~9 s, `write_s` 32 a 39 s repartido en 4
escritores (`wait_s` ~8 s) y `other_s` ~3 s, sobre 100 archivos Parquet y 50
carry-overs. En 109 meses son ~2 200 s de 4 957 s (44 %). La imagen 0.8.0 los
separa del costo proporcional a ticks:

| Costo | Campos | Qué es |
| --- | --- | --- |
| Fijo por archivo | `open_s`, `carry_s`, `close_s`, `move_s`, `carry_write_s`, `publish_s` | Latencia de GCS por archivo: abrir 50 subidas, leer 50 carry-overs, cerrar y mover 100 archivos. |
| Proporcional a ticks | `detect_s`, `decode_s`, `encode_s` | CPU de detección, decodificación y codificación. |

Con los números de ITSC-284 el costo fijo sale a ~0,18 s por carry-over leído
(`carry_s` ÷ 50, en serie y con unos 4 viajes a GCS por archivo: existencia, pie,
`state_version` y la fila) y a ~0,35 s por archivo escrito (`write_s` ÷ 100).
Reducciones propuestas, con el mismo método (proyección, a confirmar con la
línea `sonda:` de un mes liviano del backfill):

| # | Cambio | Ganancia esperada por mes | En 109 meses |
| --- | --- | --- | --- |
| D | Leer los 50 carry-overs en paralelo (E/S, ~16 hilos) y en una sola lectura (hoy `read_carry_over` lee `state_version` y luego la fila) | `carry_s` 9 → ~1 s (−8 s) | −870 s |
| E | Publicar con más hilos que CPU (es E/S): 100 archivos × 0,35 s ÷ 16 en vez de ÷ 4 | `publish_s` ~8 → ~2 s (−6 s) | −650 s |
| F | Abrir los 50 archivos de eventos en paralelo | `open_s` ~3 → ~0,4 s (−2,6 s) | −280 s |

D, E y F suman ~−17 s de ~20 s por mes liviano, unos 1 850 s de los 4 957 s del
backfill (−37 %); la ganancia es tiempo de pared, no dinero (L2 mensual cuesta
0,015 USD y el backfill 0,39 USD de lista). Escribir los 50 θ en menos archivos
cambia el contrato de salida (un archivo por θ, ADR-L2-10) y no se propone.

### Qué anotar al correrla

La línea `sonda:` y la tabla de los diez θ de mayor `blocked_s` van al README de
la capa y a la card ITSC-293, con un párrafo: qué regla de lectura se cumplió,
cuánto de `wait_s` explica el θ pesado y cuánto la subida, y qué cambio (A, B o
C) queda como card de implementación. Si la corrida no cumple ninguna de las
tres reglas, la hipótesis de ITSC-286 estaba mal y se escribe aquí tal cual.

## Duración y tamaño de los eventos por θ (ITSC-338)

`layers/ops_tools/scripts/l2_event_durations.py` mide cuánto duran y cuántos
ticks tienen los eventos cerrados de cada θ. Con eso se traza la línea entre θ
de operación (horas a días) y θ de régimen (semanas o meses), y se dimensiona el
lector de tramas y L3 (el evento más grande en ticks es la cota de RAM del
lector). Solo lee `events.parquet` de L2, un archivo a la vez; no escribe en el
lago. Mediana y p99 son aproximados (error relativo <= 0,25 %); máximos y
conteos son exactos.

1. Comprueba que el script está publicado:

   El apply del stack `ops` lo publica; verifica con
   `gcloud storage ls gs://<proyecto>-ops/scripts/l2_event_durations.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l2_event_durations.py
   args   =
   ```

   Sin `args` lee `gs://<proyecto>-dc-events/l2` (binance, spot, BTCUSDT) y deja
   el CSV en `gs://<proyecto>-ops/results/<ejecución>/l2_event_durations.csv`.
   No pases un `--out gs://` fuera de `results/`: la cuenta del job solo crea
   objetos ahí (`scripts/` es de solo lectura) y el script falla al arrancar.

3. Lee la salida del run. Mientras recorre los ~5.450 archivos imprime una línea
   `θ=<θ> cerrado: ...` por cada θ; el job vence a los 3.600 s, y si no alcanza
   queda lo medido hasta ahí. Al final, la tabla por θ, el θ mínimo con eventos
   de 90, 60 y 30 días o más, el total de eventos por umbral de ticks (ver
   abajo) y el evento más grande en ticks y MiB. Pega ese resumen en la card
   ITSC-338.

### Eventos por umbral de ticks (ITSC-339)

La tabla y el CSV traen cinco columnas más: `ticks_ge_1M`, `ticks_ge_5M`,
`ticks_ge_10M`, `ticks_ge_20M` y `ticks_ge_50M`. Cada una es el número de
eventos del θ cuyo tamaño (`extreme_agg_trade_id - reference_agg_trade_id`) es
>= 1, 5, 10, 20 o 50 millones de ticks. Tras el θ mínimo, el resumen imprime una
línea por umbral con la suma de los 50 θ y su equivalente en GiB a 48 B por
tick (1 M = 0,04; 5 M = 0,22; 10 M = 0,45; 20 M = 0,89; 50 M = 2,24):

```text
eventos con >= 10 M ticks (0.45 GiB a 48 B por tick), suma de los θ: <N>
```

Para qué sirven: el motor de L3 carga el evento entero si cabe en el
presupuesto de ticks por evento; si no, el indicador queda nulo y se emite un
hallazgo de DQ. Cada línea dice cuántos eventos de todo el histórico caerían en
el caso nulo con ese presupuesto, y la columna por θ dice en cuáles θ. Se elige
el umbral más alto cuyo total es tolerable y que cabe en los 8 GiB del job con
margen (TRD-L3 v1.2, opción B).

Los conteos son exactos, no salen del histograma de mediana y p99 (sus bins de
0,5 % no dan el número justo en el umbral): se acumulan por archivo sobre los
tamaños que ya están en memoria y se sueltan con él. No hay segunda pasada ni
eventos retenidos; el pico de memoria no cambia. Un evento que mide exactamente
el umbral cuenta (`>=`). Pega las cinco líneas de umbral y la tabla en la card
ITSC-339. El script nuevo llega a `gs://<proyecto>-ops/scripts/` con el apply de
`ops` tras el merge (paso 1); verifica que está antes de lanzar.

En local: `uv run layers/ops_tools/scripts/l2_event_durations.py --events-root
<raíz L2 hive> --out /tmp/o.csv`. Sale con 1 si no hay eventos, y con `FALLO` si
hay un nulo o un evento con `extreme < reference`.

## Señales de la ventana útil de umbrales por θ y mes (ITSC-435)

`layers/ops_tools/scripts/l2_threshold_window.py` mide, para cada θ del catálogo
y cada mes, una fila de señales sobre los eventos de L2. Solo lee
`events.parquet` (siete columnas, un row group a la vez, con lectores en
paralelo) y no escribe en el lago. Es una medición: el script no emite veredicto.

1. Comprueba que el script está publicado (el apply del stack `ops` lo publica
   tras el merge): `gcloud storage ls gs://<proyecto>-ops/scripts/l2_threshold_window.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l2_threshold_window.py
   args   =
   ```

   Sin `args` lee el catálogo de `gs://<proyecto>-manifest/l2/thetas.yaml` y los
   eventos de `gs://<proyecto>-dc-events/l2` (binance, spot, BTCUSDT), y deja el
   CSV en `gs://<proyecto>-ops/results/<ejecución>/l2_threshold_window.csv`.

   | Argumento | Para qué |
   |---|---|
   | `--from YYYY-MM`, `--to YYYY-MM` | Meses, ambos incluidos. Por defecto, del primer al último mes con archivo |
   | `--readers N` | Archivos leídos a la vez (8 por defecto) |
   | `--out` | Dónde deja el CSV; debe estar bajo `OPS_RESULTS_URI`. Una ruta que termina en `/` es un directorio |
   | `--catalog`, `--events-root` | Catálogo y raíz de L2, para correr en local |
   | `--provider`, `--market`, `--asset` | La serie (binance, spot, BTCUSDT) |

   El job vence a los 3.600 s: si no alcanza, lánzalo por tramos con `--from` y
   `--to`. Lo que se imprimió queda en el log.

3. Lee la salida. Imprime una línea por `(θ, mes)` en cuanto la cierra, la ruta
   del CSV y, como última línea:

   ```text
   threshold window: thetas=<θ con archivo> archivos=<leídos> faltantes=<sin archivo o ilegibles> eventos=<total> pared_s=<segundos>
   ```

   Sale con 0 si leyó al menos un archivo, con 1 si no leyó ninguno o no pudo
   listar o leer el catálogo, y con 2 por un argumento mal dado. Un `(θ, mes)`
   sin archivo o ilegible (línea `FALLO`) no tiene fila.

### Qué significa cada columna

Con R, C y E los precios de referencia, confirmación y extremo de un evento, d su
`direction` (`1` o `-1`) y θ el umbral de la partición:

- `tmv` = |E − R| / (R·θ) y `excess` = |C − R| / (R·θ) − 1. Los cocientes van en
  punto flotante; la resta de precios, en decimal exacto.
- `follow` = d·(C′ − C) / (C·θ), con C′ el precio de confirmación del evento
  siguiente del mismo θ.

| Columna | Qué es |
|---|---|
| `theta`, `month` | La partición (`YYYY-MM`) |
| `events` | Eventos del archivo |
| `no_os` | Eventos sin overshoot: `extreme_agg_trade_id` = `confirm_agg_trade_id` |
| `tmv_min`, `tmv_mean` | Mínimo y media de `tmv` |
| `excess_mean` | Media de `excess` |
| `excess_gt_10`, `excess_gt_25`, `excess_gt_50`, `excess_gt_100` | Conteo exacto de eventos con `excess` mayor que 0,10, 0,25, 0,50 y 1 |
| `pairs` | Pares (evento, siguiente) con la cadena de ids intacta; son los que entran en `follow` |
| `follow_mean` | Media de `follow` sobre esos pares |
| `follow_se` | Desviación estándar muestral (n − 1) de `follow` sobre la raíz de `pairs` |
| `follow_neg` | Pares con `follow` negativo |
| `chain_breaks` | Pares cuyo `reference_agg_trade_id` no es el `extreme_agg_trade_id` del anterior; no entran en `follow` |

Un valor sin definir (`tmv_*` y `excess_mean` sin eventos, `follow_mean` sin
pares, `follow_se` con menos de 2 pares) queda vacío en el CSV.

### Cómo se arman los pares

Cada evento hace par con el siguiente del mismo archivo, incluso si el par cruza
dos row groups. El último evento de un mes hace par con el primero del **mes
calendario siguiente** del mismo θ, y el par se cuenta en el mes del primero. No
hay par si ese mes falta, no se pudo leer o no tiene eventos. Con `--to`, el mes
siguiente a `--to` se lee solo por su primer evento (dos columnas, hasta el
primer row group con filas) para cerrar el par del último mes del rango, y no
emite fila. Por eso, lanzar por tramos da las mismas filas que una corrida
completa.

### Memoria

Un lector tiene a lo sumo un row group de siete columnas más una fila de cola del
row group anterior. Entre archivos sobreviven solo los acumulados del mes y su
primer y último evento, con los que el hilo principal arma el par entre meses.

En local: `uv run layers/ops_tools/scripts/l2_threshold_window.py --catalog
<thetas.yaml> --events-root <raíz L2 hive> --out /tmp/o.csv`.

## Censo de eventos por θ, hora, semana y duración (ITSC-436)

`layers/ops_tools/scripts/l2_event_census.py` cuenta los eventos de L2 y guarda
tres tablas y una ficha, de las que salen los gráficos del cierre exploratorio de
L2. Solo cuenta y guarda: no dibuja ni analiza. Solo lee `events.parquet` (cinco
columnas: `reference_time`, `confirm_time`, `extreme_time`,
`confirm_agg_trade_id` y `extreme_agg_trade_id`, un row group a la vez, con
lectores en paralelo).

1. Comprueba que el script está publicado (el apply del stack `ops` lo publica
   tras el merge) y que el stack ya tiene el permiso de `analysis/` (el mismo
   apply lo agrega; `permisos.py` debe dar `16 de 16`):
   `gcloud storage ls gs://<proyecto>-ops/scripts/l2_event_census.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l2_event_census.py
   args   =
   ```

   Sin `args` lee todo el histórico y deja la salida en:

   ```text
   gs://<proyecto>-viz/analysis/l2/provider=binance/market=spot/asset=BTCUSDT/event-census/<desde>_<hasta>/
   ├── hourly.parquet
   ├── weekly_duration.parquet
   ├── files.parquet
   └── meta.json
   ```

   | Argumento | Para qué |
   |---|---|
   | `--from YYYY-MM`, `--to YYYY-MM` | Meses, ambos incluidos. Por defecto, del primer al último mes con archivo |
   | `--sample` | Nombre de la subcarpeta. Por defecto `<desde>_<hasta>`, los meses del rango |
   | `--readers N` | Archivos leídos a la vez (8 por defecto) |
   | `--analysis-root` | Raíz de la salida (`gs://<proyecto>-viz/analysis` por defecto; también una ruta local) |
   | `--catalog`, `--events-root` | Catálogo y raíz de L2, para correr en local |
   | `--provider`, `--market`, `--asset` | La serie (binance, spot, BTCUSDT) |

   **No pisa.** Si el destino ya tiene `meta.json`, sale con 2 antes de leer:
   elige otro `--sample`. La cuenta de `ops-script` solo crea objetos bajo
   `analysis/`, así que tampoco podría pisar aunque el script lo intentara.
   El job vence a los 3.600 s: si no alcanza, lánzalo por tramos de meses con
   `--from` y `--to` (cada tramo en su `--sample`); las llaves (hora, semana)
   no dependen del archivo, así que dos tramos se pueden sumar.

3. Lee el log: una línea por θ al cerrarlo
   (`θ=… archivos=… faltantes=… events=… no_os=… duration_sum_us=…`), las rutas
   escritas y, como última línea:

   ```text
   event census: thetas=<θ con archivo> archivos=<leídos> faltantes=<sin archivo o ilegibles> eventos=<total> pared_s=<segundos>
   ```

   Sale con 0 si leyó al menos un archivo, con 1 si no leyó ninguno, no pudo
   listar o leer el catálogo o no pudo escribir, y con 2 por un argumento mal
   dado o un destino que ya tiene `meta.json`.

4. **`meta.json` se escribe de última:** su presencia dice que la salida está
   completa. Si falta, la corrida se cortó (vencimiento, fallo): borra la carpeta
   a mano o usa otro `--sample`. Descarga la carpeta entera y compártela.

### Qué significa cada columna

Todo se mide sobre `confirm_time` en UTC, **no** sobre el mes del archivo: un
evento se escribe en el mes que lo cierra (ADR-L2-06), pero su hora y su semana
son las de su confirmación. Un evento de un archivo de marzo puede caer en una
hora de febrero. La duración es `extreme_time − reference_time`, en µs.

`hourly.parquet`, una fila por (θ, hora) con al menos un evento:

| Columna | Qué es |
|---|---|
| `theta` | El umbral, como texto (`0.00010000`) |
| `hour` | Inicio de la hora de `confirm_time`, UTC |
| `events` | Eventos confirmados en esa hora |
| `no_os` | De ellos, los sin overshoot: `extreme_agg_trade_id` = `confirm_agg_trade_id` |

`weekly_duration.parquet`, una fila por (θ, semana, tramo, `has_os`) con al menos
un evento:

| Columna | Qué es |
|---|---|
| `theta` | El umbral |
| `week` | Fecha del lunes (00:00 UTC) de la semana de `confirm_time` |
| `duration_bin` | Índice del tramo de duración, de 0 a 29 (abajo) |
| `has_os` | Verdadero si el evento tiene overshoot (`extreme_agg_trade_id` ≠ `confirm_agg_trade_id`) |
| `events` | Eventos de esa combinación |
| `duration_sum_us` | Suma de sus duraciones, en µs |

`files.parquet`, una fila por archivo leído, también el que tiene cero eventos
(así se distingue de un faltante, que no tiene fila):

| Columna | Qué es |
|---|---|
| `theta` | El umbral |
| `year`, `month` | Los del archivo, no los de los eventos |
| `events`, `no_os` | Eventos del archivo y, de ellos, sin overshoot |

Los tramos de duración tienen estos bordes en segundos, con el borde inferior
incluido (60 s exactos van al tramo que empieza en 60): 0,001; 0,01; 0,1; 1; 2;
5; 10; 20; 30; 60; 120; 180; 300; 600; 900; 1 800; 3 600; 7 200; 14 400; 28 800;
43 200; 86 400; 172 800; 259 200; 604 800; 1 209 600; 2 592 000; 5 184 000;
7 776 000. Son 30 tramos: el 0 es «menos de 1 ms» y el 29, «90 días o más». Los
bordes también están en `meta.json` (`duration_edges_s`).

`meta.json` trae: `script`, `ops_tools_version`, `execution`, `date`, la serie,
`sample`, `months` (rango), `thetas` (el catálogo) y `thetas_read`,
`duration_edges_s`, `files_read`, `events`, `tables` (filas y totales de cada
tabla) y `missing_files` (los `(θ, mes)` sin archivo o ilegibles).

### Cómo leer el resultado

Las tres tablas deben sumar lo mismo: eventos leídos = Σ `events` de `hourly` =
Σ `events` de `weekly_duration` = Σ `events` de `files`, y Σ `no_os` de `hourly`
= Σ `no_os` de `files`. Si no, el script no escribe `meta.json` y sale con 1.
`files` debe coincidir con `c_fases` y `os_vacias` de `l3_phase_sizes`
(ITSC-431) en los meses que ambos leyeron, y con `events` y `no_os` de
`l2_threshold_window` (ITSC-435).

### Memoria

Un lector tiene a lo sumo un row group de cinco columnas y sus agregados; un
archivo deja solo sus conteos (unas cuantas horas y semanas). El hilo principal
los suma por θ y, al cerrarlo, los pasa a columnas Arrow: lo que sobrevive hasta
escribir es la salida misma (a lo sumo unas 81 000 horas por 50 θ). No importa
ninguna capa y lee cada archivo por su ruta completa (la trampa del 403 por
prefijo, en el [runbook de operación de L3](operacion-l3.md)).

En local: `uv run layers/ops_tools/scripts/l2_event_census.py --catalog
<thetas.yaml> --events-root <raíz L2 hive> --analysis-root /tmp/analysis`.

## Censo de duración neta y de duración por fase, por θ y semana (ITSC-439)

`layers/ops_tools/scripts/l3_duration_census.py` es el segundo censo del cierre
exploratorio, el de L3. Mide dos cosas que el censo de L2 no ve: cuánto cambia la
temporalidad de los eventos si se descuenta el tiempo sin ticks (`net_duration`)
y cuánto dura cada fase del evento (confirmación y overshoot). Solo cuenta y
guarda: no dibuja ni analiza. Lee tres archivos por (θ, mes), un row group a la
vez y con lectores en paralelo:

| Archivo | Capa | Columnas |
|---|---|---|
| `events.parquet` | L2 | `reference_time`, `confirm_time`, `extreme_time`, `confirm_agg_trade_id`, `extreme_agg_trade_id` |
| `summaries.parquet` | L3 | `confirm_agg_trade_id`, `c_duration`, `os_duration` |
| `path.parquet` | L3 | `confirm_agg_trade_id`, `c_idle_fraction`, `os_idle_fraction` |

Los une por `confirm_agg_trade_id` dentro del mismo θ y mes. Un evento de L2 sin
fila en `summaries` o en `path` no se descarta: su `net_duration` es nula y
cuenta en `net_null`.

1. Comprueba que el script está publicado (el Deploy de `ops` lo sube tras el
   merge; no hay orden entre stacks):
   `gcloud storage ls gs://<proyecto>-ops/scripts/l3_duration_census.py`.
   No pide permisos nuevos: `ops-script` ya lee L2 y L3 y ya crea objetos bajo
   `analysis/` de viz (ITSC-436).

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l3_duration_census.py
   args   =
   ```

   Sin `args` lee todo el histórico de L2 y deja la salida en:

   ```text
   gs://<proyecto>-viz/analysis/l3/provider=binance/market=spot/asset=BTCUSDT/duration-census/<desde>_<hasta>/
   ├── weekly_net.parquet
   ├── weekly_phase.parquet
   ├── files.parquet
   └── meta.json
   ```

   | Argumento | Para qué |
   |---|---|
   | `--from YYYY-MM`, `--to YYYY-MM` | Meses, ambos incluidos. Por defecto, del primer al último mes con `events.parquet` |
   | `--sample` | Nombre de la subcarpeta. Por defecto `<desde>_<hasta>`, los meses del rango |
   | `--readers N` | `(θ, mes)` leídos a la vez (8 por defecto) |
   | `--analysis-root` | Raíz de la salida (`gs://<proyecto>-viz/analysis` por defecto; también una ruta local) |
   | `--catalog`, `--events-root`, `--l3-root` | Catálogo, raíz de L2 y raíz de L3 (`gs://<proyecto>-dc-descriptors/l3`), para correr en local |
   | `--provider`, `--market`, `--asset` | La serie (binance, spot, BTCUSDT) |

   **No pisa.** Si el destino ya tiene `meta.json`, sale con 2 antes de leer: elige
   otro `--sample`. El job vence a los 3.600 s y lee tres archivos por (θ, mes):
   si no alcanza, lánzalo por tramos de meses con `--from` y `--to` (cada tramo
   en su `--sample`). Las llaves (semana, tramo) no dependen del archivo, así que
   dos tramos se pueden sumar.

3. Lee el log: una línea por θ al cerrarlo
   (`θ=… archivos=… faltantes=… events=… no_os=… net_null=… touched=… duration_sum_us=… discount_sum_us=…`),
   las rutas escritas y, como última línea:

   ```text
   duration census: thetas=<θ con archivo> archivos=<leídos> faltantes=<sin events.parquet o ilegibles> eventos=<total> pared_s=<segundos>
   ```

   Sale con 0 si leyó al menos un (θ, mes), con 1 si no leyó ninguno, no pudo
   listar o leer el catálogo, no pudo escribir o las tres tablas no suman lo
   mismo, y con 2 por un argumento mal dado o un destino que ya tiene `meta.json`.

4. **`meta.json` se escribe de última:** su presencia dice que la salida está
   completa. Si falta, la corrida se cortó (vencimiento, fallo): borra la carpeta
   a mano o usa otro `--sample`. Descarga la carpeta entera y compártela con el
   arquitecto, que hace la lectura en el plan de cierre.

### Qué significa cada columna

La duración, las fases y la semana salen de L2: `duration` =
`extreme_time − reference_time`; `c_span` = `confirm_time − reference_time`;
`os_span` = `extreme_time − confirm_time`, todo en µs. La semana es la de
`confirm_time` en UTC y empieza el lunes a las 00:00, igual que en el censo de L2.
Un evento es **sin overshoot** si `extreme_agg_trade_id` = `confirm_agg_trade_id`.

`net_duration` es la N de la vista `derived` (contrato de datos, «`net_duration`
es N»). A `duration` se le restan cuatro silencios, y un término nulo cuenta 0:

1. `c_idle_fraction · c_duration`: los huecos dentro de la confirmación.
2. `os_idle_fraction · os_duration`: los huecos dentro del overshoot.
3. `confirm_time − c_duration − reference_time`, si es **estrictamente** mayor que
   10 000 000 µs: el hueco pegado a la referencia.
4. `extreme_time − os_duration − confirm_time`, si es estrictamente mayor que
   10 000 000 µs: el hueco pegado a la confirmación.

El resultado se redondea al microsegundo antes de asignarle tramo. Un hueco de 10 s
exactos no descuenta; uno de 10 s más 1 µs sí. Sin fila de `summaries` o de `path`,
`net_duration` es nula. Si el `path.parquet` trae un `silence_us` en sus metadatos
distinto de 10 000 000, el (θ, mes) es un faltante: la fórmula ya no valdría.

`weekly_net.parquet`, una fila por (θ, semana, `duration_bin`, `net_bin`) con al
menos un evento:

| Columna | Qué es |
|---|---|
| `theta` | El umbral, como texto (`0.00010000`) |
| `week` | Fecha del lunes (00:00 UTC) de la semana de `confirm_time` |
| `duration_bin` | Tramo de `duration`, de 0 a 29 (abajo) |
| `net_bin` | Tramo de `net_duration`, de 0 a 29; **−1 si `net_duration` es nula** |
| `events` | Eventos de esa combinación |
| `duration_sum_us` | Suma de sus `duration`, en µs |
| `net_duration_sum_us` | Suma de sus `net_duration`, en µs (0 en las filas con `net_bin` −1) |

`weekly_phase.parquet`, una fila por (θ, semana, fase, `span_bin`) con al menos un
evento:

| Columna | Qué es |
|---|---|
| `theta`, `week` | Como arriba |
| `phase` | `c` (confirmación: todos los eventos) u `os` (overshoot: solo los eventos con overshoot) |
| `span_bin` | Tramo de `c_span` (fase `c`) o de `os_span` (fase `os`), de 0 a 29 |
| `events` | Eventos de esa combinación |
| `span_sum_us` | Suma de sus `c_span` u `os_span`, en µs |

`files.parquet`, una fila por (θ, mes) de L2 leído, también el que tiene cero
eventos:

| Columna | Qué es |
|---|---|
| `theta` | El umbral |
| `year`, `month` | Los del archivo, no los de los eventos |
| `events`, `no_os` | Eventos del archivo y, de ellos, sin overshoot |
| `net_null` | Eventos con `net_duration` nula (sin fila de `summaries` o de `path`) |
| `touched` | Eventos con descuento mayor que cero (`duration − net_duration` > 0) |
| `discount_sum_us` | Σ de `duration − net_duration` de los eventos con `net_duration` no nula, en µs |

Los 30 tramos son los del censo de L2 y valen para los tres tipos de tramo, con el
borde inferior incluido (60 s exactos van al tramo que empieza en 60): 0,001;
0,01; 0,1; 1; 2; 5; 10; 20; 30; 60; 120; 180; 300; 600; 900; 1 800; 3 600; 7 200;
14 400; 28 800; 43 200; 86 400; 172 800; 259 200; 604 800; 1 209 600; 2 592 000;
5 184 000; 7 776 000 s. El 0 es «menos de 1 ms» y el 29, «90 días o más». Los
bordes también están en `meta.json` (`duration_edges_s`).

`meta.json` trae: `script`, `ops_tools_version`, `execution`, `date`, la serie,
`sample`, `months` (rango), `thetas` (el catálogo) y `thetas_read`,
`duration_edges_s`, `silence_us` (10 000 000), `files_read`, `events`, `tables`
(filas y totales de cada tabla), `net_missing_inputs` (los (θ, mes) leídos a los
que les faltaba `summaries.parquet` o `path.parquet`, con cuál; todos sus eventos
cuentan en `net_null`) y `missing_files` (los (θ, mes) sin `events.parquet` o
ilegibles, con su motivo).

### Cómo leer el resultado

El script comprueba antes de escribir `meta.json` que las tres tablas sumen lo
mismo: eventos leídos = Σ `events` de `weekly_net` = Σ `events` de `files` = Σ
`events` de la fase `c` de `weekly_phase`; Σ `events` de la fase `os` = eventos
− `no_os`; Σ `net_null` de `files` = Σ `events` de `weekly_net` con `net_bin` −1;
Σ `span_sum_us` de las dos fases = Σ `duration_sum_us` de `weekly_net`; y
`discount_sum_us` = Σ `duration` − Σ `net_duration` de los eventos con
`net_duration`. Si algo no cuadra, no escribe la ficha y sale con 1. Contra las
otras sondas:

- `files` debe igualar a `files` del censo de L2 (ITSC-436) en `events` y `no_os`,
  en todas las celdas (θ, año, mes).
- `weekly_net` sumada sobre `net_bin` debe igualar a `weekly_duration` del censo de
  L2 (sumada sobre `has_os`) en `events` y `duration_sum_us`, celda por celda
  (θ, semana, `duration_bin`).
- La suma de `discount_sum_us` de todo el histórico debe ser casi la misma en
  todos los θ: el silencio es de los ticks, no del umbral. Solo difiere por los
  eventos del principio y del final. Si no, mira `net_null` y `net_missing_inputs`.

### Memoria

`summaries` y `path` tienen las mismas filas y los mismos row groups que
`events` (contrato de datos), pero el script no lo supone: avanza por cada
archivo con un cursor y une por clave. Un lector tiene a lo sumo unos pocos row
groups de columnas angostas; un archivo deja solo sus conteos (unas cuantas
semanas y tramos). El hilo principal los suma por θ y, al cerrarlo, los pasa a
columnas Arrow: lo que sobrevive hasta escribir es la salida misma. No importa
ninguna capa y lee cada archivo por su ruta completa (la trampa del 403 por
prefijo, en el [runbook de operación de L3](operacion-l3.md)).

En local: `uv run layers/ops_tools/scripts/l3_duration_census.py --catalog
<thetas.yaml> --events-root <raíz L2 hive> --l3-root <raíz L3 hive>
--analysis-root /tmp/analysis`.

## Señales de la ventana útil de umbrales por θ y día, sumables (ITSC-438)

`layers/ops_tools/scripts/l2_window_daily.py` mide las mismas señales que
`l2_threshold_window.py` (ITSC-435), pero por θ y por **día** y con estadísticos
que se pueden sumar: la semana, o cualquier otra ventana, sale de sumar días sin
volver a correr. Solo lee `events.parquet` (ocho columnas: `reference_price`,
`confirm_price`, `extreme_price`, los tres `*_agg_trade_id`, `direction` y
`confirm_time`, un row group a la vez, con lectores en paralelo). Es una
medición: el script no emite veredicto.

1. Comprueba que el script está publicado (el apply del stack `ops` lo publica
   tras el merge) y que el stack ya tiene el permiso de `analysis/` (ITSC-436):
   `gcloud storage ls gs://<proyecto>-ops/scripts/l2_window_daily.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l2_window_daily.py
   args   =
   ```

   Sin `args` lee todo el histórico y deja la salida en:

   ```text
   gs://<proyecto>-viz/analysis/l2/provider=binance/market=spot/asset=BTCUSDT/threshold-window-daily/<desde>_<hasta>/
   ├── daily.parquet
   ├── files.parquet
   └── meta.json
   ```

   | Argumento | Para qué |
   |---|---|
   | `--from YYYY-MM`, `--to YYYY-MM` | Meses, ambos incluidos. Por defecto, del primer al último mes con archivo |
   | `--sample` | Nombre de la subcarpeta. Por defecto `<desde>_<hasta>`, los meses del rango |
   | `--readers N` | Archivos leídos a la vez (8 por defecto) |
   | `--analysis-root` | Raíz de la salida (`gs://<proyecto>-viz/analysis` por defecto; también una ruta local) |
   | `--catalog`, `--events-root` | Catálogo y raíz de L2, para correr en local |
   | `--provider`, `--market`, `--asset` | La serie (binance, spot, BTCUSDT) |

   **No pisa.** Si el destino ya tiene `meta.json`, sale con 2 antes de leer:
   elige otro `--sample`. El job vence a los 3.600 s: si no alcanza, lánzalo por
   tramos de meses con `--from` y `--to` (cada tramo en su `--sample`). Las filas
   diarias de dos tramos se suman por (θ, día), porque cada tramo cierra con el mes
   siguiente el par de su último mes.

3. Lee el log: una línea por θ al cerrarlo
   (`θ=… archivos=… faltantes=… events=… no_os=… pairs=… chain_breaks=… dias=…`,
   con `dias` las filas de ese θ en `daily.parquet`), las rutas escritas y, como
   última línea:

   ```text
   window daily: thetas=<θ con archivo> archivos=<leídos> faltantes=<sin archivo o ilegibles> eventos=<total> pared_s=<segundos>
   ```

   Sale con 0 si leyó al menos un archivo, con 1 si no leyó ninguno, no pudo
   listar o leer el catálogo o no pudo escribir, y con 2 por un argumento mal
   dado o un destino que ya tiene `meta.json`.

4. **`meta.json` se escribe de última:** su presencia dice que la salida está
   completa. Si falta, la corrida se cortó (vencimiento, fallo): borra la carpeta
   a mano o usa otro `--sample`. Descarga la carpeta entera y compártela.

### Qué significa cada columna

Con R, C y E los precios de referencia, confirmación y extremo de un evento, d su
`direction` (`1` o `-1`) y θ el umbral de la partición, las medidas son las de
`l2_threshold_window.py`: `tmv` = |E − R| / (R·θ), `excess` = |C − R| / (R·θ) − 1
y `follow` = d·(C′ − C) / (C·θ), con C′ el precio de confirmación del evento
siguiente del mismo θ. Los cocientes van en punto flotante; la resta de precios y
los conteos de `excess`, en decimal exacto.

El día de un evento es la fecha UTC de su `confirm_time`, **no** el mes del
archivo: un evento se escribe en el mes que lo cierra (ADR-L2-06), pero su día es
el de su confirmación. Un evento de un archivo de febrero puede caer el 31 de
enero.

`daily.parquet`, una fila por (θ, día) con al menos un evento. Todas las columnas
se suman entre días, salvo `tmv_min`, que se combina con el mínimo:

| Columna | Qué es |
|---|---|
| `theta` | El umbral, como texto (`0.00010000`) |
| `day` | Fecha UTC de `confirm_time` |
| `events` | Eventos confirmados ese día |
| `no_os` | De ellos, los sin overshoot: `extreme_agg_trade_id` = `confirm_agg_trade_id` |
| `tmv_min`, `tmv_sum` | Mínimo y suma de `tmv` |
| `excess_sum` | Suma de `excess` |
| `excess_gt_10`, `excess_gt_25`, `excess_gt_50`, `excess_gt_100` | Conteo exacto de eventos con `excess` mayor que 0,10, 0,25, 0,50 y 1 |
| `pairs` | Pares (evento, siguiente) con la cadena de ids intacta; son los que entran en `follow` |
| `follow_sum` | Suma de `follow` sobre esos pares |
| `follow_sq_sum` | Suma de `follow` al cuadrado, para la desviación estándar de cualquier ventana |
| `follow_neg` | Pares con `follow` negativo |
| `chain_breaks` | Pares cuyo `reference_agg_trade_id` no es el `extreme_agg_trade_id` del anterior; no entran en `follow` |

`files.parquet`, una fila por archivo leído, también el que tiene cero eventos
(así se distingue de un faltante, que no tiene fila):

| Columna | Qué es |
|---|---|
| `theta` | El umbral |
| `year`, `month` | Los del archivo, no los de los eventos |
| `events`, `no_os` | Eventos del archivo y, de ellos, sin overshoot |

`meta.json` trae: `script`, `ops_tools_version`, `execution`, `date`, la serie,
`sample`, `months` (rango), `thetas` (el catálogo) y `thetas_read`, `files_read`,
`events`, `tables` (filas y totales de cada tabla) y `missing_files` (los
`(θ, mes)` sin archivo o ilegibles).

### Cómo se arman los pares

Las reglas son las de `l2_threshold_window.py`. Cada evento hace par con el
siguiente del mismo archivo, incluso si el par cruza dos row groups o la
medianoche. El último evento de un mes hace par con el primero del **mes
calendario siguiente** del mismo θ. No hay par si ese mes falta, no se pudo leer
o no tiene eventos. Con `--to`, el mes siguiente a `--to` se lee solo por su
primer evento y no emite fila. **El par se cuenta en el día de su primer
evento**, y si la cadena de ids se rompe, suma en `chain_breaks` de ese mismo día.

### Cómo leer el resultado

Las dos tablas deben sumar lo mismo en `events` y `no_os` por θ. Si no, el script
no escribe `meta.json` y sale con 1. Sumando las filas diarias de un (θ, mes de
archivo) se obtienen los conteos de `l2_threshold_window` (ITSC-435), y las medias
salen como `tmv_sum / events`, `excess_sum / events` y `follow_sum / pairs`.

### Memoria

Un lector tiene a lo sumo un row group de ocho columnas más una fila de cola del
row group anterior. De un archivo sobreviven solo sus acumulados por día y su
primer y último evento; el hilo principal arma con ellos el par entre meses, suma
los días por θ y, al cerrarlo, los pasa a columnas Arrow. No importa ninguna capa
y lee cada archivo por su ruta completa (la trampa del 403 por prefijo, en el
[runbook de operación de L3](operacion-l3.md)).

En local: `uv run layers/ops_tools/scripts/l2_window_daily.py --catalog
<thetas.yaml> --events-root <raíz L2 hive> --analysis-root /tmp/analysis`.
