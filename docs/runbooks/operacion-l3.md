# Runbook: operación de L3 (backfill histórico y de las familias T, A, F y L2e, lectura de fallos, cascada, cadena mensual, volumen y costo, perfil de una unidad, hilos de la unidad, verificación cruzada, comparación de corridas, vista derived, sonda de la verificación de la frontera)

Lo ejecuta el humano desde *Actions → Run job* y Cloud Shell; ningún agente
dispara `terraform.yml` ni `run-job.yml`. Dice cómo se opera L3 una vez construido
su histórico: cómo se lanza, cómo se lee un fallo, cómo se relanza un mes, qué
hacer cuando L1 reprocesa, cómo corre la cadena mensual y con qué scripts se
comprueba. Referencia: [TRD-L3 §8, §9.3, §10 y §11](../TRD/l3.md). Mismo patrón que
el [runbook de L2](operacion-l2.md); aquí solo cambia lo que L3 hace distinto. Las
cifras de dimensionamiento salieron de la sonda y del histórico de ITSC-335.

Fechas calculadas al **2026-10-15**. Si lo ejecutas otro día, recalcula el
rango con la sección siguiente.

## Cambios requeridos

**ITSC-444 (sin cambio de código de L3; la imagen es la 0.28.0 de ITSC-441): el apply del stack `l3` va primero, el Deploy si la 0.28.0 aún no está desplegada, y después la corrida de breakeven.**
El apply de `l3` (lo aprueba el humano) agrega `L2E_ROOT` = `gs://<proyecto>-dc-descriptors/l2e` al `env` de los seis jobs y el acceso a `l2e/` del bucket `dc-descriptors` (una condición de IAM por modo: el acceso es por prefijo, y sin `l2e/` el job escribiría con 403). No crea bucket ni job, y no toca imagen, recursos ni timeouts. El plan debe mostrar solo eso. Antes de la corrida la imagen desplegada de L3 debe ser ≥ 0.28.0, la primera con `--family breakeven`; si el job corre una anterior, la CLI sale con 2 por `--family` o `--cost` desconocidos y no escribe nada. Después, ver «Backfill de la familia L2e».

**ITSC-415 (solo infraestructura; la imagen de L3 no cambia): dos applies, en este orden, que lanza el humano.**
Primero `l3` (crea el job `l3-monthly-spectrum`, 32 GiB y 8 vCPU, `timeoutSeconds: 7200`, `args` `--mode monthly --family spectrum`, `L3_INFLIGHT_BYTES` = `4294967296`, y sube `l3-monthly-fit` de 7 500 s a `timeoutSeconds: 9000`) y después `l1` (el workflow encadena `l3-monthly-spectrum` y recibe `run.invoker` sobre él y `run.viewer` sobre `l3-monthly-fit`, que ahora espera). Si `l1` va primero, falla: el IAM se da sobre un job que debe existir. El plan de `l3` debe mostrar solo el job, su service account y el timeout de `l3-monthly-fit`; `l3-backfill` no se toca (la pared de F, 12 088 s, no pasa de 28 800 s). El de `l1`, solo el IAM nuevo y el workflow. Después, prueba `l3-monthly-spectrum` solo desde *Cloud Run → Jobs → l3-monthly-spectrum → Ejecutar* (toma el mes anterior; no desde *Run job*: `l3-monthly` con `family` = `spectrum` corre en 4 GiB, que no alcanzan para F) o con `l1-monthly-close` del mes en curso: `spectrum.parquet` del mes para los 50 θ y `summaries_summary` de la familia `spectrum` en los hallazgos. Pega el enlace del run en la card.

**ITSC-418 (imagen de L3 ≥ 0.25.0; las otras cuatro imágenes solo suben el parche): el Deploy actualiza las cinco, y el apply del stack `l3` (lo lanza el humano) cambia el job `l3-backfill-spectrum`.**
El apply deja el job en 32 GiB y 8 vCPU (antes 8 GiB y 2), con `L3_INFLIGHT_BYTES` = `4294967296` (4 GiB) y la imagen nueva; mismo nombre, mismos `args` y mismo timeout (43 200 s). El plan de `l3` debe mostrar solo ese cambio de recursos y de `env` y el de la imagen. `spectrum.parquet` pasa a `state_version` 1.2.0 con presupuesto de 130 M de ticks: un archivo 1.1.0 queda detrás de la frontera y el backfill lo reescribe. Antes de la corrida, el apply; después, el mes previo y el backfill completo (ver «Backfill de la familia F»).

**ITSC-417 (imagen de L3 ≥ 0.24.0; las otras cuatro imágenes solo suben el parche): el Deploy actualiza las cinco, sin orden entre ellas.**
`spectrum.parquet` pasa a `state_version` 1.1.0 con 30 columnas de datos (`c_energy_loc` y
`os_energy_loc`). No hay apply ni cambio de infraestructura: el job `l3-backfill-spectrum` ya existe.
El backfill de F (y el mes previo, 2023-03) debe correr con la imagen 0.24.0 o posterior; un
`spectrum.parquet` 1.0.0 que ya exista queda detrás de la frontera y esa corrida lo reescribe.

**ITSC-413 (imagen de L3 ≥ 0.23.0): el job `l3-backfill-spectrum` va primero, el backfill de la familia F después.**
El apply del stack `l3` crea el job `l3-backfill-spectrum` (creado con 8 GiB y 2 vCPU; desde ITSC-418, 32 GiB y 8 vCPU; `timeoutSeconds: 43200`, `args` `--mode backfill --family spectrum`) y el workflow `run-job.yml` lo ofrece en la lista de jobs. No cambia `l3-backfill` ni `summaries`, `path` o `fit`. Tras el merge y el apply (los lanza el humano), corre el mes previo y después el backfill de los 110 meses (ver «Backfill de la familia F»).

**ITSC-416 (solo `ops_tools` 0.6.16; la imagen de L3 no cambia): la corrida de la sonda va después del apply de `ops`.**
El apply del stack `ops` (lo lanza el humano) publica la sonda nueva en `gs://<proyecto>-ops/scripts/`; sin él,
`ops-script` corre la versión de ITSC-411 y la última línea no trae los campos de la ubicación. Corre
`l3_spectrum_probe.py` sobre 2023-03 con θ `0.00098052` (ver «`l3_spectrum_probe.py`»).

**ITSC-402 (solo infraestructura; la imagen de L3 no cambia): dos applies, en este orden.**
Primero `l3` (crea el job `l3-monthly-fit` con `timeoutSeconds: 7500` y sube `l3-backfill` a
`timeoutSeconds: 43200`) y después `l1` (el workflow encadena `l3-monthly-fit` y recibe
`run.invoker` sobre él y `run.viewer` sobre `l3-monthly-path`). Si `l1` va primero, falla: el IAM
se da sobre un job que debe existir. Ambos los lanza el humano (*Actions → Terraform*). Después,
prueba `l3-monthly-fit` solo, como `l3-monthly` con `family` = `fit` (o `l1-monthly-close` del mes en
curso): `fit.parquet` del mes para los 50 θ, y `summaries_summary` de la familia `fit` en los
hallazgos. Pega el enlace del run en la card.

**ITSC-400 (imagen de L3 ≥ 0.22.0): el backfill de la familia A va después del apply.**
Tampoco hay orden previo: la imagen nueva escribe `fit.parquet` solo con `--family fit` y no
cambia nada de `summaries` ni de `path`. Tras el merge y el apply del stack `l3` (los lanza el
humano), corre `l3-backfill` con `family` = `fit`, sin `from` ni `to` y con los valores por
defecto, después del de S (ver «Backfill de la familia A»).

**ITSC-394 (imagen de L3 ≥ 0.21.0): el backfill de la familia T va después del apply.**
No hay orden previo que cumplir: la imagen nueva escribe `path.parquet` solo con `--family path`
y no cambia nada de `summaries`. Tras el merge y el apply del stack `l3` (los lanza el humano),
corre `l3-backfill` con `family` = `path`, sin `from` ni `to` y con los valores por defecto
(ver «Backfill de la familia T»).

**ITSC-368 (imagen de L3 ≥ 0.15.0): el backfill del linaje va antes del apply.**
Desde esta imagen L3 no recalcula los `content_hash` de las entradas de L2 (le
costaba ≈ 100 s de CPU por unidad): los lee de `content_hash.json`, que L2 deja
junto a `events.parquet` y `carry_over.parquet` desde su 0.11.0
([TRD-L2 §7.5](../TRD/l2.md#75-content_hashjson--la-huella-publicada-contrato-hacia-l3)).
Las particiones publicadas antes no lo tienen. Orden obligatorio, todo lo
dispara y aprueba el humano:

1. **Merge** del PR de ITSC-368 (CI publica `l2_dc_events`, `l3_dc_descriptors` y
   `ops_tools` con su `VERSION` nueva).
2. **Apply de `ops` y de `l2`** (*Actions → Terraform*). El de `ops` da al job
   `ops-script` el permiso de **crear** `content_hash.json` bajo `l2/` de
   `dc-events` (nada más: no pisa ni borra); el de `l2`, la imagen que lo escribe
   en los meses nuevos.
3. **Backfill del linaje** con `ops-script`: lanza
   [`l2_backfill_lineage.py`](operacion-l2.md#linaje-publicado-y-su-backfill-itsc-368)
   (el apply de `ops` ya lo publicó en `scripts/`; la guía paso a paso está en el runbook de L2). Antes, con `--dry-run`, mira que
   no haya discrepancias. La última línea dice cuántas particiones escribió y cuántas ya existían: su suma
   debe ser la de L2 (50 θ por cada mes publicado), sin discrepancias, errores ni
   particiones incompletas.
4. **Apply de `l3`** con la imagen nueva.
5. **T8** (2021-01, valores por defecto): `l3-backfill` con `from` = `to` =
   `2021-01` y `force`. Metas y dónde se anota el resultado: TRD-L3 §10.2, fila T8.

Si el paso 4 va antes que el 3, la unidad falla con `l2_lineage_missing`, sin
publicar nada y sin avanzar la frontera: es lo previsto. Corre el backfill y
relanza los mismos inputs.

## Rango

- **Serie**: arranca en `2017-08` (`L3_SERIES_START` del stack `l3`), igual que
  L2. L3 no tiene estado entre meses ([ADR-L3-12](../TRD/l3.md)): cada mes se
  resume solo, leyendo hacia atrás los ticks que necesite.
- **Fin**: `l3-backfill` sin `to` llega hasta el último mes con
  `consolidated.parquet` en L1 (nunca provisionales). A 2026-10-15 es
  **2026-09**: el consolidado de 2026-10 se publica el primer lunes de
  noviembre. Son **110 meses** (2017-08 a 2026-09) y 50 θ: **5 500
  `summaries.parquet`**.
- **Un mes de L3 solo existe si L2 ya lo tiene.** La frontera de L3 nunca
  supera la de L2 (TRD-L3 §8.2): si L2 se atrasa, L3 se atrasa.

## Prerrequisitos

1. **Stacks aplicados.** `data` (lo aplica el humano desde Cloud Shell: crea el
   bucket `dc-descriptors` y da a `deploy-github` su IAM), `l3` (*Actions →
   Terraform*, `stack` = `l3`, `action` = `apply`, aprobado en el environment
   `gcp`) y `ops` (para los scripts de abajo: lee `l3/` desde ITSC-336). Orden
   y detalle en [infra/README.md](../../infra/README.md). Verifica los jobs:

   ```bash
   gcloud run jobs list --region <región> | grep l3
   gcloud run jobs describe l3-backfill --region <región> \
     --format='yaml(spec.template.spec.template.spec)'
   ```

   Deben existir `l3-backfill`, `l3-backfill-spectrum`, `l3-monthly`, `l3-monthly-path`, `l3-monthly-fit` y `l3-monthly-spectrum`.
   `l3-backfill-spectrum` lleva `args` `--mode backfill --family spectrum`, `memory: 32Gi`, `cpu: '8'`, `L3_INFLIGHT_BYTES` = `4294967296` y `timeoutSeconds: 43200` (ITSC-413 e ITSC-418; `gcloud run jobs describe l3-backfill-spectrum`).
   `l3-monthly-path` lleva `args` `--mode monthly --family path`, los mismos recursos que
   `l3-monthly` y `timeoutSeconds: 5400` (ITSC-396 e ITSC-420; compruébalo con
   `gcloud run jobs describe l3-monthly-path`). `l3-monthly` lleva `timeoutSeconds: 3600` (ITSC-420).
   `l3-monthly-fit` lleva `args` `--mode monthly --family fit`, los mismos recursos salvo el
   timeout, `timeoutSeconds: 9000` (ITSC-402 y ITSC-415; `gcloud run jobs describe l3-monthly-fit`).
   `l3-monthly-spectrum` lleva `args` `--mode monthly --family spectrum`, `memory: 32Gi`, `cpu: '8'`, `L3_INFLIGHT_BYTES` = `4294967296` y `timeoutSeconds: 7200` (ITSC-415; `gcloud run jobs describe l3-monthly-spectrum`).
   `l3-backfill` tiene `timeoutSeconds: 43200` (ITSC-402; antes 10800, y antes de ITSC-352,
   86400), `maxRetries: 1`, `cpu: '2'` y `memory: 4Gi` en `limits` (desde el apply de ITSC-352;
   antes `'4'`). Las raíces
   (`L3_LANDING_ROOT`, `L3_EVENTS_ROOT`, `L3_SUMMARIES_ROOT`, `L3_DQ_ROOT`),
   `L3_SERIES_START` y `L3_THETAS_URI` van en `env`; `L3_THREADS`, `L3_READERS`, `L3_INFLIGHT`,
   `L3_WRITERS`, `L3_ENGINE_THREADS`, `L3_META_WORKERS`, `L3_FRONTIER_WORKERS`, `L3_INFLIGHT_BYTES`, `L3_LOT_EVENTS`, `L3_TRIM_RSS_MIB`, `L3_TRIM_MIN_S` y `L3_UNIT_PROCESS` son opcionales (ver "Hilos y topes de la unidad" y "Memoria acotada").
2. **Imagen `l3_dc_descriptors`** de `layers/l3_dc_descriptors/VERSION`. El stack
   `l3` deriva el tag de ese archivo: sin `apply` posterior al merge, el job
   sigue con la imagen vieja.
3. **El catálogo de θ es el de L2**: `gs://<proyecto>-manifest/l2/thetas.yaml`.
   L3 no lo siembra ni lo copia ([TRD-L2 §7.3](../TRD/l2.md#73-el-catálogo-de-θ)).
   Si falta o es inválido, la corrida termina con código 2 y el hallazgo
   `theta_catalog_invalid`. Cómo se edita está en el
   [runbook de L2](operacion-l2.md#el-catálogo-de-θ).
4. **L2 completo** (`events.parquet` y `carry_over.parquet` de cada θ y mes) y
   **L1 completa** (`consolidated.parquet` de cada mes). Un θ al que le falta un
   mes de L2 sale del rango (`l2_input_missing`); un mes sin consolidado detiene
   todo (`input_missing`).
5. **Linaje de L2 publicado** (`content_hash.json` en cada partición de L2,
   ITSC-368). L3 lo lee y falla con `l2_lineage_missing` si falta. Es lo primero
   que hay que cubrir antes del apply de esta imagen: ver "Cambios requeridos".
6. Variables del environment `gcp` cargadas (`GCP_PROJECT_ID`, `GCP_REGION`,
   `GCP_WIF_PROVIDER`, `GCP_DEPLOY_SERVICE_ACCOUNT`).

## Cómo funciona `run-job.yml` con L3

`l3-backfill` va en **una sola tarea** y un solo hilo, que recorre los meses en
orden. `l3-monthly` resume un mes.

| Job | `from` | `to` | `force` |
| --- | --- | --- | --- |
| `l3-backfill` | Vacío: la frontera de cada θ decide desde dónde avanza | Vacío: hasta el último mes con consolidado en L1. Si lo pasas, el workflow lo manda siempre, aunque sea igual a `from` | Reprocesa desde `from` e ignora la frontera; **exige `from`** |
| `l3-backfill-spectrum` | Igual que `l3-backfill` | Igual que `l3-backfill` | Igual que `l3-backfill`. Es el job de 32 GiB de la familia F: corre `--mode backfill --family spectrum` y `family` solo puede quedar en `summaries` o `spectrum` |
| `l3-monthly` | El mes; vacío = el mes anterior | Vacío o igual a `from`; **la CLI rechaza otro valor** (código 2) | **No lo admite**: el workflow falla antes de lanzar. Usa `l3-backfill` con `from`. Acepta `family` = `spectrum`, pero corre en 4 GiB: el cierre de la FFT de una fase de F cerca del presupuesto pesa varios GiB, hasta ≈ 20 GiB (20 351 MiB con n = 130 M, ADR-L3-19), y no cabe (ADR-L3-19), así que **no es el job de F**; la pasada mensual de F es el job `l3-monthly-spectrum` (ITSC-415), que no está en la lista |
| `l3-monthly-path` | **No está en la lista de *Run job***: la cadena mensual lo corre solo. A mano, se lanza como `l3-monthly` con `family` = `path` | Igual que `l3-monthly` | Igual que `l3-monthly`: no lo admite |
| `l3-monthly-fit` | **No está en la lista de *Run job***: la cadena mensual lo corre solo, después de `l3-monthly-path`. A mano, se lanza como `l3-monthly` con `family` = `fit` | Igual que `l3-monthly` | Igual que `l3-monthly`: no lo admite |
| `l3-monthly-spectrum` | **No está en la lista de *Run job***: la cadena mensual lo corre solo, después de `l3-monthly-fit` (ITSC-415). **No se lanza como `l3-monthly` con `family` = `spectrum`**: ese corre en 4 GiB y F pide 32 GiB. A mano, *Cloud Run → Jobs → l3-monthly-spectrum → Ejecutar* (el mes anterior) o, para un mes puntual o rezagado, `l3-backfill-spectrum` | Igual que `l3-monthly` | Igual que `l3-monthly`: no lo admite |

`series_start` vacío usa el del stack. `family` (solo `l3-backfill`, `l3-monthly` y `l3-backfill-spectrum`;
`summaries` por defecto, `path`, `fit`, `spectrum` o `breakeven`) agrega `--family=<f>`; los demás jobs rechazan `path`, `fit`, `spectrum` y `breakeven`.
`cost` (ITSC-444) agrega `--cost=<c>` y es **obligatoria con `breakeven`, que solo corre en `l3-backfill` y `l3-monthly`**:
el workflow la rechaza con cualquier otra familia, y con `breakeven` sin `cost` o con un valor que no sea un decimal
con `0 < c < 1` y a lo más 8 decimales, antes de lanzar y de gastar una ejecución. `l3-backfill-spectrum` no admite `breakeven`.
El workflow no expone `--thetas`: por *Run job* siempre corren los 50 θ del catálogo.
Las familias `path`, `fit`, `spectrum` y `breakeven` necesitan `summaries.parquet` del mes: se lanzan después de la de
`summaries` (ver «Backfill de la familia T», «Backfill de la familia A», «Backfill de la familia F» y «Backfill de la familia L2e»). No lances a mano el mismo mes y modo que Scheduler esté ejecutando,
ni dos `l3-backfill` a la vez.

Al final, el run vuelca los logs de la ejecución y un resumen (estado, tareas,
inicio y fin) en el *Summary* del run. La CLI termina con **0** (todo avanzó o ya
estaba al día), **1** (falló la unidad: entrada ausente, L2 incoherente,
conciliación, esqueleto; o `monthly` sin ningún θ listo con rezagados) o **2**
(uso o configuración; no escribe datos). Detalle en
[TRD-L3 §8.4](../TRD/l3.md#84-códigos-de-salida).

## Backfill histórico por rangos

**Un backfill sin `from` ni `to` continúa desde la frontera (ITSC-419).** Cada θ de la familia
avanza desde el primer mes que su frontera no cubre. La frontera es el **fin del prefijo contiguo de
meses válidos** desde `--series-start` ([TRD-L3 §8.2](../TRD/l3.md#82-modo-backfill-histórico)):
con un archivo inválido (otra `state_version`, otro esquema, ilegible) en el mes `m`, la frontera es
`m − 1` aunque haya archivos válidos después, y el backfill reescribe desde `m`. Antes la frontera
era el último válido y una corrida de un solo mes en medio de la serie hacía que el backfill
saltara en silencio todo lo anterior (2026-11-12, F: 45 de 111 meses, código 0). Para eso, ahora:

- **Al empezar**, el log dice `fronteras: N archivos verificados (P pies leídos) de … θ con L lectores en … s`: es el costo
  de verificar todos los meses (solo pies). `N` son los archivos de la serie (con 111 meses y 50 θ,
  5 550 en S y 11 100 en una familia distinta de S, que verifica también el techo de S) y `P` los pies
  que se pidieron de verdad: el de `events.parquet` de un mes se lee una vez aunque lo pidan la familia
  y el techo de S, así que en una familia distinta de S son 16 650 y no 22 200 (3 por θ y mes), y en S
  11 100. La verificación midió **1 945,8 s** con 8 lectores (imagen 0.25.1, 2 vCPU, familia `path`;
  ITSC-420) y, con 64 lectores y pyarrow, 1 315,5 s. Desde ITSC-424 corre con `L3_FRONTIER_WORKERS`
  lectores, **8 por defecto**, y baja el pie con el cliente de Google en `gs://`: midió **166,4 s**
  (11 100 archivos, 16 650 pies, 50 θ, 8 lectores, 2 vCPU, familia `path`, ejecución `l3-backfill-6j5fq`).
  La meta del arquitecto era **menos de 300 s** en ese caso y **se cumple**; se mide en la nube, no en CI.
  Si un día pasa de 300 s, decide el arquitecto con la cifra (los timeouts mensuales de «Timeouts» cubren
  de sobra el costo medido).
- **Por cada θ cuya frontera retrocedió** por archivos inválidos hay un hallazgo
  `theta_frontier_regressed` (warning, uno por θ): `first_invalid_month`, `invalid_months` y el
  `reason` del primero. Dice desde dónde se va a reescribir y por qué.
- **Al terminar**, la línea `backfill: N meses procesados, K saltados por estar al día, de M en el
  rango` y el hallazgo `backfill_summary` con la misma cifra. **Cómo leerla:** tras un cambio de
  versión de una familia, `N` debe ser casi `M`. Si `N` es mucho menor y `K` el resto, algo dio por
  buenos meses que no lo eran: corre `l3_version_audit.py` (abajo). Si `N + K` es menor que `M`, el
  resto son meses cuyo θ salió del rango (`l2_input_missing` o `family_skeleton_missing`).
- **Código 1** si, sin `force`, queda un θ con un archivo inválido dentro del rango que la corrida
  no reescribió (el `from` empezó después de él): el log dice cuál es el primero. Se relanza sin
  `from`, o con `from` en ese mes. En `path`, `fit` o `spectrum` también sale 1 si `summaries.parquet`
  tiene un mes inválido en el rango: esa pasada no lo repara, el log pide correr primero el
  backfill de `summaries`.

**Con el núcleo nuevo cabe en una sola ejecución.** El backfill completo de 110 meses a
2 vCPU con la imagen 0.19.0 y los valores por defecto (ITSC-378, 2026-10-25) tardó 6 638 s
(1,84 h; Σ `wall_s` 6 556 s), bajo las 6 h que espera el run de Actions: `from` = `2017-08`,
`to` vacío y `force`, una vez. Sin `force`, o si una ejecución muere, se relanza y retoma
donde quedó. Los 4 828 s de ITSC-364 (4 vCPU) se midieron con el asignador de T5, un rodeo
que ya no hace falta desde la imagen 0.16.0 (run 39886368319). Lo que sigue (rangos) es de
**ITSC-335, con el núcleo original**, cuya suma eran 11,5 h
(41 256 s), más que las 6 h que espera el run de Actions: Cloud Run no cortaba la tarea (el
timeout es el tope del módulo, 86 400 s), pero el run fallaría. Por eso entonces el
histórico se lanzaba por rangos, **uno a la vez y cada uno con éxito antes del siguiente**.
Los de ITSC-335:

| # | `from` | `to` | Resultado |
| --- | --- | --- | --- |
| 1 | `2017-08` | `2020-12` | 4 h 57 min (41 meses) |
| 2 | `2021-01` | `2021-12` | 2 h 09 min |
| 3 | `2022-01` | `2023-02` | 2 h 07 min |
| 4 | vacío | `2024-12` | 1 h 07 min |
| 5 | vacío | `2026-08` | Falló en 2026-02 (`l2_state_inconsistent`: ids repetidos de L1; ver "Cascada") |
| 6 | vacío | vacío | 19 min, tras ITSC-351: 2026-02 a 2026-08 y reconstrucción de 2026-09 |
| 7 | vacío | vacío | Todo al día: salida 0, sin escrituras |

El detalle de cada run está en [infra/README.md](../../infra/README.md#stack-l3-descriptores-por-evento).

**Aviso (ITSC-402).** `l3-backfill` sube a `timeoutSeconds: 43200` para que un backfill completo
de la familia A (27 556 s) quepa en una ejecución. La espera de *Run job* sigue muriendo a las 6 h
mientras la ejecución continúa en Cloud Run: cómo seguirla y leer sus `unit_timing` está en
«Backfill de la familia A». Los rangos de la tabla de arriba se fijaron con el timeout de
10 800 s y valen para S y T.

**Regla para un backfill futuro de la serie completa** (por ejemplo, al agregar
una familia): manda el timeout de `l3-backfill` (10 800 s hasta ITSC-402; 43 200 s ahora), no las 6 h del run de Actions.
Basta una ejecución mientras la pared esperada del job no pase de **28 800 s**, el umbral de
margen de «Timeouts» (43 200 ÷ 1,5). Si pasa, fija cada rango por su **pared estimada**, no
por su número de meses, con cada rango bajo 28 800 s. Con el núcleo nuevo a 2 vCPU la serie
suma 6 556 s de `wall_s` para `summaries.parquet` (job 6 638 s, ITSC-378): una familia
≈ 4,4 veces más lenta ya pasa los 28 800 s, y una ≈ 6,5 veces más lenta agota el timeout. La
familia A (27 556 s, ×4,15 sobre S) queda bajo el umbral: el timeout la cubre 1,57 veces
(decisión del arquitecto, 2026-11-06; ver «Timeouts»), con poco margen para otra familia
igual de lenta.
Estima cada mes con el ajuste de
[TRD-L3 §10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición)
(`wall_s` ≈ 68 s + 0,038 s por millón de ticks + 24,9 s por millón de eventos; es del
**núcleo original** y sobrestima la suma unas 8,5 veces: no se reajustó con el nuevo) o con los
`unit_timing` de `dq-findings/l3/` y el CSV de `l3_compare_runs.py --timing`. Con el
**núcleo nuevo** la pared sigue a los **ticks**: a 2 vCPU, 2022-11 (8,7 G de ticks) tardó
184 s y 2021-01 (46,0 M de eventos, 3,3 G de ticks) 161 s
([TRD-L3 §10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición)).
Con el **núcleo original** (ITSC-335) era al revés, la pared seguía a los eventos: 2021-01
tomó 1 419 s y 2023-03, el mes con más ticks, 873 s; los 41 meses de 2017-08 a 2020-12
promediaron ≈ 7,2 min por mes y 2021 ≈ 10,75 min. Lo más simple es repetir los rangos de la
tabla.

La frontera de cada θ es la cadena **contigua desde `series_start`**: un rango
sin `from` arranca en el mes siguiente al último construido, y un mes hecho fuera
de orden (como 2023-03 y 2026-09 en ITSC-335) se reconstruye al llegar a él, con el
mismo `content_hash`. Para no repetirlo, termina el rango un mes antes.
Relanzar un rango interrumpido es seguro: la frontera retoma donde quedó.

### Backfill de la familia T (`path`, ITSC-394)

La familia T escribe `path.parquet` junto a `summaries.parquet` de cada θ y mes y **repite su
esqueleto** ([TRD-L3 §7.3](../TRD/l3.md#73-directorio-de-la-capa-y-esqueleto-común), RL3-11): por eso
va **después** de S. Una pasada de T lee L1 y L2 completas otra vez (una pasada por familia,
ADR-L3-11); su pared la fija la lectura de ticks, así que se espera del orden de la de S
(6 638 s para los 110 meses), con los mismos timeouts y la misma regla de arriba: una sola
ejecución mientras la pared esperada no pase de 28 800 s.

1. `l3-backfill` con `family` = `summaries` y los valores por defecto, hasta que termine con
   código 0 (S al día).
2. `l3-backfill` con `family` = `path`, **sin `from` ni `to`** y con los valores por defecto:
   la frontera de cada θ en `path` decide desde dónde avanza.
3. Al terminar, el *Summary* y los `unit_timing` (ahora con `details.family`) traen la pared
   total, el mes más lento y el `rss_peak_mib` máximo.

**La frontera es por familia.** Para `path` es el último mes de la serie contigua de
`path.parquet` cuyo archivo es válido (esquema `PATH_SCHEMA`, `state_version` y filas por
row group iguales a `events.parquet`), y **nunca supera la de `summaries`**. Una corrida de
`path` no toca un byte de `summaries.parquet`, y la frontera de `summaries` no se entera de
`path.parquet`. Un `path.parquet` con otra `state_version` o esquema retrocede su frontera y
el θ se reescribe desde ese mes. Si a un θ le falta `summaries.parquet` de un mes, sale del
rango con `family_skeleton_missing` y la corrida termina con código 1: corre el backfill de
`summaries` y relanza los mismos inputs.

Tras el apply del stack `l3` con la imagen nueva, pega en la card el resultado del paso 2:
pared total, mes más lento, `rss_peak_mib` máximo y el enlace al run (los registra la hija 4
de ITSC-391 en TRD-L3 §10.2).

### Backfill de la familia A (`fit`, ITSC-400)

La familia A escribe `fit.parquet` junto a `summaries.parquet` de cada θ y mes y, como T, **repite
su esqueleto** ([TRD-L3 §7.3](../TRD/l3.md#73-directorio-de-la-capa-y-esqueleto-común), RL3-11): va
**después** de S. Es independiente de T: no lee `path.parquet` y puede ir antes o después. Una
pasada de A lee L1 y L2 completas otra vez (una pasada por familia, ADR-L3-11). Se esperaba del
orden de la de S (6 638 s para los 110 meses), pero ITSC-401 midió **27 556 s** (×4,15; la pasada de
A es limitada por CPU), y por eso `l3-backfill` sube a 43 200 s (ver el aviso de abajo).

1. `l3-backfill` con `family` = `summaries` y los valores por defecto, hasta que termine con
   código 0 (S al día).
2. `l3-backfill` con `family` = `fit`, **sin `from` ni `to`** y con los valores por defecto:
   la frontera de cada θ en `fit` decide desde dónde avanza.
3. Al terminar, el *Summary* y los `unit_timing` (`details.family` = `fit`) traen la pared total,
   el mes más lento y el `rss_peak_mib` máximo.

**La frontera es por familia.** Para `fit` es el último mes de la serie contigua de `fit.parquet`
cuyo archivo es válido (esquema `FIT_SCHEMA`, `state_version` y filas por row group iguales a
`events.parquet`), y **nunca supera la de `summaries`**. Una corrida de `fit` no toca un byte de
`summaries.parquet` ni de `path.parquet`, y las fronteras de S y de T no se enteran de
`fit.parquet`. Un `fit.parquet` con otra `state_version` o esquema retrocede su frontera y el θ se
reescribe desde ese mes. Si a un θ le falta `summaries.parquet` de un mes, sale del rango con
`family_skeleton_missing` y la corrida termina con código 1: corre el backfill de `summaries` y
relanza los mismos inputs.

**El backfill de A no cabe en las 6 h que espera Actions (ITSC-402).** La pared medida de A es
27 556 s (7,7 h; ITSC-401, [TRD-L3 §10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición)),
2,5 veces los 10 800 s con que se dimensionó `l3-backfill` para S. Desde el apply de ITSC-402 el
job tiene `timeoutSeconds: 43200` (12 h, 1,57 veces esa pared; antes, `l3-backfill-7f85j` murió a
los 10 800 s), así que **una sola ejecución recorre los 110 meses**. Pero la espera de *Run job*
se corta a las 21 600 s (6 h): el run de Actions falla por tiempo de espera **mientras la
ejecución sigue viva en Cloud Run**. Un run en rojo con ese motivo no es un fallo del backfill.
No lo relances: dos `l3-backfill` a la vez escriben las mismas particiones.

1. **Sigue la ejecución en Cloud Run**, no en Actions. Saca su nombre de *Cloud Run → Jobs →
   l3-backfill* o de `gcloud run jobs executions list --job l3-backfill --region us-east1`, y míralo:

   ```bash
   gcloud run jobs executions describe <ejecución> --region us-east1 \
     --format='yaml(status.conditions,status.runningCount,status.succeededCount,status.failedCount,status.startTime,status.completionTime)'
   ```

   `runningCount: 1` es que sigue. Termina con `succeededCount: 1` (código 0) o `failedCount: 1`
   (código 1 o timeout; el reintento de `max_retries = 1` cuenta aparte).
2. **Lee los `unit_timing` desde Cloud Logging**, porque el *Summary* de Actions no llega a
   escribirse. Cada unidad (un mes) deja una línea `unidad <mes>: familia=fit θ=… wall_s=…
   rss_peak_mib=…`; filtra por la ejecución y la familia:

   ```bash
   gcloud logging read 'resource.type="cloud_run_job"
     AND resource.labels.job_name="l3-backfill"
     AND labels."run.googleapis.com/execution_name"="<ejecución>"
     AND (textPayload:"familia=fit" OR jsonPayload.message:"familia=fit")' \
     --project <proyecto> --freshness=7d --limit=1000 \
     --format='value(textPayload,jsonPayload.message)' |
     awk '{ for (i = 1; i <= NF; i++) {
              if ($i ~ /^wall_s=/) { split($i, a, "="); s += a[2]; n++
                                     if (a[2] > m) { m = a[2]; mes = $2; sub(/:$/, "", mes) } }
              if ($i ~ /^rss_peak_mib=/) { split($i, a, "="); if (a[2] > r) r = a[2] } }
            }
          END { printf "%d meses, Σ wall_s = %.0f s, más lento %s (%.0f s), rss_peak_mib máx = %.0f\n", n, s, mes, m, r }'
   ```

   Los hallazgos `unit_timing` con `details.family` = `fit` siguen en `dq-findings/l3/`; el CSV de
   `l3_compare_runs.py --timing` los lee de ahí.
3. Cuando la ejecución termine con éxito, corre `l3-backfill` con `family` = `fit` otra vez, sin
   `from` ni `to`: debe salir con código 0, sin escrituras ("todo al día"). Si murió por el
   timeout, la frontera retoma donde quedó: relanza `l3-backfill` con `family` = `fit`, sin
   `from` ni `to` (el paso 2 de la primera lista de esta sección, no el 2 de esta).

La pasada mensual de A (`l3-monthly-fit`) tiene su propio timeout, 9 000 s desde ITSC-415 (7 500 s
antes): la verificación de la frontera más 6 veces el mes más lento de A (2023-03, 1 240 s).
Los 1 200 s de `l3-monthly` no alcanzarían para ese mes.

Tras el apply del stack `l3` con la imagen nueva, pega en la card el resultado del paso 2: pared
total, mes más lento, `rss_peak_mib` máximo y el enlace al run (los registra la hija 4 de ITSC-397
en TRD-L3 §10.2, con las cotas +10 % y +5 % sobre S, como T).

### Backfill de la familia F (`spectrum`, ITSC-413)

La familia F escribe `spectrum.parquet` junto a `summaries.parquet` de cada θ y mes y, como T y A,
**repite su esqueleto** ([TRD-L3 §7.3](../TRD/l3.md#73-directorio-de-la-capa-y-esqueleto-común),
RL3-11): va **después** de S, y es independiente de `path` y `fit`. Una pasada de F lee L1 y L2
completas otra vez (una pasada por familia, ADR-L3-11).

**Corre en su propio job, `l3-backfill-spectrum`, de 32 GiB y 8 vCPU.** F guarda en RAM los retornos
de cada evento abierto (4 B cada uno) y, al cerrarlo, calcula una FFT exacta cuyo transitorio pasa de
lo que cabe en los 4 GiB de `l3-backfill`. El veredicto de la Épica ITSC-410 (2026-11-10) fijó 8 GiB
con un presupuesto de 20 M de ticks; la decisión del humano con el arquitecto (2026-11-12, ITSC-418)
lo sube a 130 M de ticks y el job a 32 GiB, el máximo de Cloud Run
([ADR-L3-19](../TRD/l3.md#619-adr-l3-19--familia-f-el-motor-guarda-los-retornos-de-cada-fase-y-calcula-una-fft-exacta-al-cerrar)).
El job lleva `args` `--mode backfill --family spectrum`, `cpu: '8'` (la cifra de la card ITSC-418 para
32 GiB en Cloud Run; el apply la valida), `memory: 32Gi`, `L3_INFLIGHT_BYTES` = `4294967296` (4 GiB;
el tope por defecto, 768 MiB, frenaría la unidad a un tramo a la vez cuando los eventos gigantes
guardan sus retornos) y el timeout de `l3-backfill`, 43 200 s. **La cota de pico es 24 576 MiB**, el
75 % de 32 GiB; el peor cierre (n = 130 M retornos) pide 21 339 869 184 B (20 351 MiB) según
16 B × (2n + 4m), con m = 2^28, y los cierres con n ≥ 2^20 corren de a uno. El pico esperado es ese
transitorio más los retornos en vuelo (hasta `L3_INFLIGHT_BYTES`, 4 096 MiB) más la base del proceso:
20 351 + 4 096 = 24 447 MiB antes de la base, así que el margen frente a la cota es de ≈ 130 MiB. En *Run job* se elige
`job` = `l3-backfill-spectrum`; `family` puede quedar en `summaries` (el valor por defecto) o en
`spectrum`, y cualquier otro valor se rechaza antes de lanzar. `l3-backfill` con `family` =
`spectrum` también existe, pero corre con 4 GiB: no es el job de F.

**El presupuesto.** Un evento con más de 130 000 000 de ticks (`extreme_agg_trade_id −
reference_agg_trade_id`, ADR-L3-13) no guarda retornos: su fila de `spectrum.parquet` queda nula y la
unidad **no falla**. Cada uno deja un hallazgo `event_over_budget` (`warning`) con `theta`,
`confirm_agg_trade_id`, `ticks`, `budget` y `family` = `spectrum`, y `summaries_summary` de F lleva
`over_budget_events`, cuántos fueron en ese θ y mes. Cómo leerlos: son los eventos más grandes, los
de los θ más lentos (RL3-12); no se arreglan relanzando. Si el conteo total es una fracción
relevante de los eventos, es una cifra para el arquitecto, no un fallo. El presupuesto va en el pie
de cada archivo (`budget_ticks`); cambiarlo es una `state_version` nueva (ITSC-418 lo subió de 20 M a 130 M: `state_version` 1.2.0).

**Paso previo: un mes (el del evento de 124 M de ticks).** Antes del backfill completo, corre
`l3-backfill-spectrum` con `from` = `to` = el mes que indica el arquitecto (el del evento más
grande, de 124 025 129 ticks) y los demás valores por defecto (`summaries.parquet` de ese mes debe
existir). Pega en la card, del *Summary* y del hallazgo `unit_timing` de la unidad
(`details.family` = `spectrum`): `rss_peak_mib`, `wall_s`, `cpu_s`, `inflight_ticks_max`,
`inflight_bytes_max` y el conteo de `event_over_budget` (esperado: 0). `cpu_s` es el tiempo de CPU del proceso durante la unidad, y
el uso de la máquina es `cpu_s / (wall_s × vCPU)` (`cpu_utilization` ya lo trae, con los `cores`
que Cloud Run entregó): las FFT con n ≥ 2^20 corren de a una y sin SIMD, así que ese uso se mide, no
se supone. **El backfill de los 110 meses espera esa cifra y el veredicto de la sonda de ubicación
(ITSC-416).** La cota es `rss_peak_mib` ≤ 24 576 MiB. Si la pasa o el job muere por memoria, el
arquitecto baja el presupuesto a 100 M (queda un evento nulo) con una card de una línea.

Desde ITSC-418 `spectrum.parquet` es `state_version` 1.2.0 (presupuesto de 130 M de ticks); desde
ITSC-417 lleva 30 columnas de datos (las dos de ubicación de la energía total de cada fase,
`c_energy_loc` y `os_energy_loc`). Un `spectrum.parquet` 1.1.0 o 1.0.0 queda detrás de la frontera
de F, por versión (y el 1.0.0 también por esquema): este paso, o el backfill, lo reescribe; no hace
falta borrarlo. Ningún valor calculado cambia: solo dejan de ser nulos los eventos entre 20 M y 130 M
de ticks.

1. `l3-backfill` con `family` = `summaries` y los valores por defecto, hasta que termine con
   código 0 (S al día).
2. El mes previo de arriba, con sus cifras pegadas en la card.
3. `l3-backfill-spectrum`, **sin `from` ni `to`** y con los valores por defecto: la frontera de cada
   θ en `spectrum` decide desde dónde avanza.
4. Al terminar, el *Summary* y los `unit_timing` (`details.family` = `spectrum`) traen la pared
   total, el mes más lento, el `rss_peak_mib` máximo, el `inflight_ticks_max` máximo (los retornos
   que el motor llegó a guardar a la vez; ×4 B son los bytes que el tope `L3_INFLIGHT_BYTES` cobró)
   y el conteo de `event_over_budget`.

**La frontera es por familia.** Para `spectrum` es el último mes de la serie contigua de
`spectrum.parquet` cuyo archivo es válido (esquema `SPECTRUM_SCHEMA`, `state_version` y filas por
row group iguales a `events.parquet`), y **nunca supera la de `summaries`**. No mira los otros
metadatos del pie (`n_min`, `bands`, `window`, `budget_ticks`): cambiar cualquiera es una
`state_version` nueva. Una corrida de F no toca un byte de `summaries.parquet`, `path.parquet` ni
`fit.parquet`. Si a un θ le falta `summaries.parquet` de un mes, sale del rango con
`family_skeleton_missing` y la corrida termina con código 1: corre el backfill de `summaries` y
relanza los mismos inputs.

**Timeouts.** Los mismos de `l3-backfill`: la ejecución puede pasar de las 6 h que espera Actions
y seguir viva en Cloud Run (ver «El backfill de A no cabe en las 6 h que espera Actions»: el
seguimiento y el «no la relances» valen igual; dos `l3-backfill-spectrum` a la vez escriben las
mismas particiones). Si la pared total pasa de 28 800 s, el timeout sube por
la regla de TRD-L2 §10.2 (la de F, 12 088 s, no pasó: ITSC-415 no lo toca).

Tras el apply del stack `l3` con la imagen nueva (lo lanza el humano), pega en la card el
resultado: pared total, mes más lento, `rss_peak_mib` máximo, `inflight_ticks_max` máximo, conteo
de `event_over_budget` y el enlace al run. La hija 4 los registra en TRD-L3 §10.2.

### Backfill de la familia L2e (`breakeven`, ITSC-444)

La familia L2e escribe `breakeven.parquet`: por evento, el primer tick del overshoot que cubre el costo de
operar ([TRD-L3 §7.2.4](../TRD/l3.md#724-salida--breakevenparquet-familia-l2e), ADR-L3-20). Depende de una
comisión, así que **no vive en el lago de L3**: cuelga de su propia raíz, `L2E_ROOT`
(`gs://<proyecto>-dc-descriptors/l2e`, el mismo bucket con otro prefijo), con un directorio `cost=<c>` entre el
activo y el θ:

```text
gs://<proyecto>-dc-descriptors/l2e/provider=binance/market=spot/asset=BTCUSDT/cost=0.00200200/theta=<t>/year=YYYY/month=MM/breakeven.parquet
```

Como T, A y F, **repite el esqueleto** de `summaries.parquet` y va **después** de S. Corre en `l3-backfill`
(2 vCPU, 4 GiB, 43 200 s), sin job propio. La comisión **no está escrita en ningún sitio del código ni del
stack**: la decide el humano al lanzar.

**Entradas de *Run job*.**

| Entrada | Valor |
|---|---|
| `job` | `l3-backfill` |
| `family` | `breakeven` |
| `cost` | La comisión como fracción del precio de confirmación, `0 < c < 1` y a lo más 8 decimales. Para 0,1 % por lado en subidas: `0.00200200` (la cifra que da la card; sale de 1,001 / 0,999 − 1 ≈ 0,002002). El valor lo decide el humano |
| `from`, `to`, `force` | Vacíos. La frontera de cada `(cost, θ)` decide desde dónde avanza |
| `series_start` | Vacío (el del stack, 2017-08) |

**¿Cabe en el job? Sí, con margen.** La cifra de la card 1 (TRD-L3 ADR-L3-20, «Medición») es del **motor** solo:
breakeven cuesta del orden de una décima parte de S, y el costo en el job lo domina leer los row groups de L1,
el mismo de S. No es una pared de job y la card 2 no midió una. Por eso la estimación parte de las únicas paredes
de job medidas y toma la cota alta:

| Parte | Cifra | De dónde sale |
|---|---|---|
| Pasada de lectura y escritura de 110 meses × 50 θ (corte 2026-09) | **≤ 6 638 s** | La de S (ITSC-378, 2 vCPU, 4 GiB), la mayor de las medidas con este tamaño (T midió 5 881 s, ITSC-395). Breakeven lee los mismos row groups, escribe 6 columnas en vez de las de S y su motor cuesta ≈ 1/10 |
| Verificación de la frontera al empezar | **≤ 1 316 s** | Lo medido para una familia distinta de S con 64 lectores (ITSC-420). Una comisión nueva no tiene archivos propios, así que solo verifica la serie de S (el techo); con 8 lectores y el cliente de Google midió 166,4 s (ITSC-424) |
| **Pared estimada** | **≤ 7 954 s** (≈ 2,2 h) | La suma. Cada mes nuevo del rango suma ≈ 1 % |

| Comparación | Límite | Veces que cabe la estimación |
|---|---|---|
| `timeoutSeconds` de `l3-backfill` | 43 200 s | **5,4** (la regla de TRD-L2 §10.2 pide al menos 1,5) |
| Espera de `run-job.yml` en Actions | 21 600 s (6 h) | **2,7** |

Para pasar las 6 h de Actions, breakeven tendría que costar unas **3,0 veces** la pasada de S, y para llegar al
timeout del job, **6,3 veces**: con el motor en una décima parte, no es un resultado verosímil. Es una
estimación, no una medición; la pared real sale de la corrida y se compara contra esta. **Si la corrida pasa de
21 600 s**, el run de Actions muere con la ejecución viva en Cloud Run: sigue el procedimiento de «El backfill de
A no cabe en las 6 h que espera Actions» y **no la relances**. Si pasa de 43 200 s o muere por memoria
(signal 9), no se cambia el dimensionamiento por cuenta propia: se bloquea la card con la cifra y decide el
arquitecto. En memoria no se espera problema: S tuvo 2 053,8 MiB de pico de 4 096, y la verificación al
escribir suma 49 B por evento de un row group aún no escrito, contados en `L3_INFLIGHT_BYTES`.

**Orden.**

1. `l3-backfill` con `family` = `summaries` y los valores por defecto, hasta que termine con código 0 (S al día).
2. `l3-backfill` con `family` = `breakeven` y `cost` = la comisión, **sin `from` ni `to`**.
3. Al terminar, el *Summary* y los `unit_timing` (`details.family` = `breakeven`, `details.cost`) traen la pared
   total, el mes más lento y el `rss_peak_mib` máximo. Compártelos con el arquitecto, junto a la estimación de arriba.

**Cómo saber que terminó bien.**

- La ejecución termina con **código 0** y *Estado: Exitosa* en el *Summary*; sin hallazgos `error` ni
  `family_skeleton_missing` (si falta `summaries.parquet` de un mes, el θ sale del rango y la corrida termina con
  código 1: corre S y relanza los mismos inputs).
- La línea final `backfill: N meses procesados, K saltados por estar al día, de M en el rango` dice `N = M`
  en una comisión nueva (`K = 0`; `M` son los meses del rango, 110 con corte 2026-09): ningún mes se dio por hecho sin serlo.
- Hay un `breakeven.parquet` por θ y mes, **50 × M** (5 500 con 110 meses), bajo `.../cost=<c>/`; se cuentan con
  `gcloud storage ls -r "gs://<proyecto>-dc-descriptors/l2e/provider=binance/market=spot/asset=BTCUSDT/cost=<c>/**/breakeven.parquet" | wc -l`
  en Cloud Shell.
- **Relanzar los mismos inputs termina con 0 sin escribir nada** (`N = 0`): la frontera de cada `(cost, θ)` ya
  llegó al último mes. Es la prueba de idempotencia, y de que el pie de cada archivo declara el `cost` de la corrida.
- Un fallo `BreakevenMismatch` (código 1) es la verificación al escribir contra L2
  ([TRD-L3 §9.5](../TRD/l3.md#95-verificación-al-escribir-de-breakevenparquet-itsc-441)): el mes no se publica, no se
  arregla relanzando y se lee con «Leer un fallo».

**Otra comisión sin pisar la anterior.** Lanza lo mismo con otro `cost`: cada valor escribe en su propio directorio
`cost=<c>` y tiene su frontera, así que arranca en 2017-08 y no toca los archivos de la comisión anterior. Los
directorios llevan el costo con 8 decimales: `0.002` y `0.00200000` son el **mismo** directorio, y una corrida con
ese valor continúa desde la frontera de la existente, no la duplica. Dos comisiones se corren una a la vez (no dos
`l3-backfill` simultáneos), y cada una necesita su pasada completa (la estimación de arriba). **No uses `force`** salvo que quieras
reescribir una comisión: con `from` vacío el workflow lo rechaza, y con `from` reprocesa desde ahí **esa** comisión.

Tras el apply del stack `l3` (lo aprueba el humano), pega en la card el resultado del paso 2: pared total, mes más
lento, `rss_peak_mib` máximo, la comisión usada y el enlace al run.

### Timeouts: la regla de TRD-L2 §10.2 con 2 vCPU (ITSC-352)

La regla ([TRD-L2 §10.2](../TRD/l2.md)): `monthly` ≥ 6 × la pared del mes más pesado, y
`backfill` ≥ 1,5 × la suma de los meses y ≤ 86 400 s (el tope del módulo `layer`). ITSC-364
midió a 4 vCPU el mes más pesado (141,4 s en 2022-11) y la suma (4 828 s); ITSC-352 midió que
2 vCPU alarga 2021-01 en 1,16 (111,5 s contra 95,9 s) y fijó el tamaño en 2 vCPU con paredes
estimadas (por 1,16). ITSC-378 las reemplazó por el backfill completo de 110 meses a 2 vCPU
(imagen 0.19.0, valores por defecto, 2026-10-25): 2022-11 midió 183,7 s y el job 6 638 s
(Σ `wall_s` 6 556 s).

| Job | Desplegado hasta el apply de ITSC-352 | Definitivo (ITSC-352) | Vigente con ITSC-402 | Cuenta (medida) |
| --- | --- | --- | --- | --- |
| `l3-monthly` | 10 800 s | 1 200 s | **3 600 s** (ITSC-420; 1 200 s hasta ITSC-402) | verificación + 6 × 183,7 = 1 946 + 1 102 = 3 048 s: 1,18 × (1,85 × la verificación sola) |
| `l3-monthly-path` | (no existía) | (los de `l3-monthly`) | **5 400 s** (ITSC-420; 1 200 s hasta ITSC-402) | verificación + 6 × 183,7 = 3 048 s (S; T tarda un 11 % menos): 1,77 × con 5 400 s |
| `l3-monthly-fit` | (no existía) | (no existía) | **9 000 s** (ITSC-415; 7 500 s hasta ITSC-420) | verificación + 6 × 1 240 (2023-03, A) = 1 316 + 7 440 = 8 756 s: 1,03 × con 9 000 s |
| `l3-monthly-spectrum` | (no existía) | (no existía) | **7 200 s** (ITSC-415) | verificación + 6 × 774 (2023-02, F, backfill de 130 M) = 1 316 + 4 644 = 5 960 s: 1,21 × con 7 200 s |
| `l3-backfill-spectrum` | (no existía) | (no existía) | **43 200 s** (ITSC-413) | El de `l3-backfill`; la pared de F sale del mes previo y del backfill completo (ver «Backfill de la familia F») |
| `l3-backfill` | 86 400 s | 10 800 s | **43 200 s** | S: 1,5 × 6 638 = 9 957 s (1,63 × con 10 800 s); A: 1,5 × 27 556 = 41 334 s (1,57 × con 43 200 s) |

La columna «Cuenta (medida)» es la de cuando se fijó cada timeout, con las verificaciones de
entonces (1 946 s y 1 316 s): es historia y sus márgenes no son los de hoy. Los de hoy están en
«Con el transporte nuevo de la verificación (ITSC-424 medido, ITSC-426)», más abajo.

**La verificación de la frontera entra en la regla (ITSC-420).** Desde ITSC-419 cada backfill y cada monthly
verifican todos los meses de la serie de cada θ antes de procesar nada (TRD-L3 §8.2), y en la nube eso
midió 1 945,8 s con 8 lectores (imagen 0.25.1, 2 vCPU, familia `path`, 50 θ, 111 meses; ejecución
`l3-backfill-m7thd`). Con los 1 200 s de `l3-monthly` y `l3-monthly-path` la cadena del cierre mensual
del 2026-12-01 habría muerto por timeout. La regla para un job mensual pasa a ser: **timeout ≥ la
verificación + 6 × el mes más lento**. Con la cifra medida: 1 946 + 6 × 183,7 = 3 048 s, y los
3 600 s de `l3-monthly` y 5 400 s de `l3-monthly-path` la cubren con 1,18 × y 1,77 ×. `l3-monthly-fit`
no cambió en ITSC-420 y **no cumplía la regla** con la verificación medida. **ITSC-415 la aplica con la
cifra medida después de optimizar la verificación** (ITSC-420: 1 315,5 s para una familia distinta de S, con 64 lectores, 2 vCPU,
ejecución `l3-backfill-6m6t5`; la meta de 300 s no se cumplía entonces: ITSC-424 la cumplió, ver más abajo):
- `l3-monthly` y `l3-monthly-path` no cambian: S: 1 316 + 6 × 183,7 = 2 418 s (verificación medida, conservadora: S lee menos pies); T, 1 316 + 6 × 186 = 2 432 s. Sus 3 600 s y 5 400 s los cubren.
- `l3-monthly-fit` sube a **9 000 s**: 1 316 + 6 × 1 240 = 8 756 s.
- `l3-monthly-spectrum` fija **7 200 s**: 1 316 + 6 × 774 s (2023-02, el mes más lento de F, del backfill de 130 M en el job de 32 GiB y 8 vCPU) = 5 960 s. La verificación de F en ese job no se midió aparte: se usa la de T.

**Con el transporte nuevo de la verificación (ITSC-424 medido, ITSC-426): los timeouts no cambian.** La
verificación midió **166,4 s** con 8 lectores (ejecución `l3-backfill-6j5fq`, familia `path`, 2 vCPU; antes
1 315,5 s con 64 lectores). La cuenta de la regla con esa cifra y los mismos meses más lentos:

| Job | Cuenta con la verificación medida | Timeout vigente |
| --- | --- | --- |
| `l3-monthly` (S) | 166 + 6 × 183,7 = 1 268 s | 3 600 s |
| `l3-monthly-path` (T) | 166 + 6 × 186 = 1 282 s | 5 400 s |
| `l3-monthly-fit` (A) | 166 + 6 × 1 240 = 7 606 s | 9 000 s |
| `l3-monthly-spectrum` (F) | 166 + 6 × 774 = 4 810 s | 7 200 s |

Ninguno se baja. Un timeout holgado no cuesta nada (el job se cobra por lo que dura, no por su tope) y bajarlo
solo quita margen. Los 166,4 s son de T en el job de 2 vCPU: la verificación de F en su job de 8 vCPU **no está
medida con el transporte nuevo** y se usa la de T; se mide sola en el cierre mensual del 2026-12-08.

Los cuatro están bajo el tope de 86 400 s del módulo `layer`. Cada modo de `l3` fija su `timeout` explícito (ya no hereda el de la capa, 1 200 s). La
espera del workflow `l1-run-job` en `monthly-close` sondea cada 30 s hasta `completionTime` y no tiene tope
propio: admite la suma de los jobs que espera, `l3-monthly` + `l3-monthly-path` + `l3-monthly-fit` =
3 600 + 5 400 + 9 000 = 18 000 s (con `maxRetries: 1`, hasta el doble), más `l2-monthly` y `viz-tiles`: unos 600 sondeos
(1 200 con el reintento), muy bajo el límite de pasos de Workflows. `l3-monthly-spectrum` es el último y no se espera.
Los timeouts mensuales se revisan de nuevo si el cierre mensual del 2026-12-08 mide una verificación de F distinta de la de T.

Los valores de ITSC-402 **los aplica el humano** con el `apply` del stack `l3`; hasta entonces rigen
los desplegados. La regla de subida de `l3-monthly` no cambia: si 2022-11 pasa de 200 s, sube.
La de `l3-backfill` es la misma, con el timeout nuevo: si un backfill completo pasa de **28 800 s**
(43 200 ÷ 1,5, el margen de 1,5 ×), sube en el siguiente PR de infra. La familia A la
cumple (27 556 s, un margen de 1,57 ×): el arquitecto fijó los 43 200 s el 2026-11-06 para
cubrir el 1,5 × sobre esa pared (41 334 s), y quedan bajo el tope de 86 400 s. F no la mueve: su backfill
midió 12 088 s, bajo los 28 800 s, y `l3-backfill` no se toca en ITSC-415. Para `l3-monthly-fit` el umbral
es (9 000 − 166) ÷ 6 = 1 472 s en el mes más lento; 2023-03 está en 1 240 s (con la verificación de 1 316 s de ITSC-415 el umbral era 1 280 s). Para `l3-monthly-spectrum`
es (7 200 − 166) ÷ 6 = 1 172 s; 2023-02 está en 774 s (980 s con 1 316 s). Mientras ninguna se
cumpla, nadie los sube «por si acaso». Si un job termina por timeout con estos valores, mira primero `unit_timing` del mes:
una unidad que pasa de 3 × su pared habitual es un hallazgo, no una razón para subir el timeout.

**Línea base por mes.** La tabla de los 110 meses de ese backfill (`wall_s`, `cpu_utilization`,
`rss_peak_mib`, `engine_busy`, `cores`) está en
`gs://intrinsica-dc-ops/results/ops-script-h8hf7/l3_compare_runs_timing_20261026T025519.csv`
(`run_id` 06af3d3a-374b-43e8-ac60-6ded7bb3ae44). Compara contra ella cualquier corrida nueva:
un mes que se aleja de su pared de esa tabla es la señal para mirar `unit_timing`. Mira también
`cores`: la cuota que Cloud Run entrega por «2 vCPU» varía con el host (1,613 en ese backfill,
2,086 en T5), y una pared distinta con otro `cores` no es una regresión
([TRD-L3 §10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición)).

## Leer un fallo

Un fallo detiene el rango (los meses siguientes no se tocan) y deja un hallazgo
en `gs://<proyecto>-dq-findings/l3/detected_date=<fecha>/`. Primero distingue la
causa en el log de la ejecución:

- **OOM** ("Memory limit exceeded" o `signal 9`): no hay línea `unidad <mes>:` de ese mes.
  El pico vigente, con el núcleo nuevo y el tamaño desplegado (2 vCPU), es 2 054 MiB, el
  50 % de 4 GiB, en 2020-03 (ITSC-378). La medida anterior, 3 545 MiB en 2017-12 a 4 vCPU
  (ITSC-364), venía de la densidad de eventos y no del asignador; es el caso que acotó
  ITSC-372. Un OOM en un
  mes más denso, o en uno chico tras varios meses, es el hallazgo: mira
  `rss_before_trim_mib` y `rss_after_trim_mib` de los meses anteriores y la sección
  «El asignador».
- **Timeout**: la tarea se corta sin mensaje de memoria. El de `l3-monthly` es de
  3 600 s desde ITSC-420 (1 200 s antes; cubre la verificación de la frontera, 1 945,8 s medidos,
  más 6 veces el mes más lento a 2 vCPU, 183,7 s en 2022-11, ITSC-378); el de `l3-monthly-path`,
  de 5 400 s; el de `l3-monthly-fit`, de 9 000 s (ITSC-415); el de `l3-monthly-spectrum`, de 7 200 s, y el de
  `l3-backfill`, de 43 200 s desde ITSC-402 (ver «Timeouts»).
- **Un hallazgo `error`**: lee su `check_type` en la tabla siguiente.

Los 17 `check_type` de [TRD-L3 §9.3](../TRD/l3.md#93-tipos-de-chequeo-check_type),
y qué hacer con cada uno. En todos los casos de `error`, **el mes no se publica y
la frontera no avanza**: relanzar los mismos inputs retoma donde quedó. Nunca
repares un archivo de `l3/` a mano.

| `check_type` | Severidad | Qué significa | Qué hacer |
| --- | --- | --- | --- |
| `phase_quantity_mismatch` | `error` | `buy + sell` de una fase no es la suma de `quantity` de sus ticks | No debería ocurrir: es un defecto del núcleo o de los datos. Abre una card con `task-create` con `details` (θ, `confirm_agg_trade_id`, fase, los dos valores). No relances: dará lo mismo |
| `family_skeleton_mismatch` | `error` | Un archivo de familia no repite filas, orden, claves o row groups del esqueleto | Compara `details` con `events.parquet` de L2 del mes. Si L2 cambió después, relanza el mes con `force` (ver "Relanzar un mes"). Si persiste, card |
| `family_skeleton_missing` | `error` | Una familia distinta de `summaries` (`path`, `fit` o `spectrum`) no encontró `summaries.parquet` del mes de `(θ, M)`; `details` trae `theta`, `month`, `family` y `file` | Corre `l3-backfill` con `family` = `summaries` para ese rango y relanza los mismos inputs. Ese θ salió del rango y los demás siguieron (código 1) |
| `event_over_budget` | `warning` | Un evento supera el presupuesto de ticks de la familia de serie completa (hoy solo `spectrum`, 130 M): su fila queda nula. `details` trae `theta`, `confirm_agg_trade_id`, `ticks`, `budget` y `family` | `summaries`, `path` y `fit` no tienen presupuesto y no lo emiten. Informa; no falla la unidad. Se cuenta por θ y mes en `over_budget_events` del `summaries_summary` de F (ver «Backfill de la familia F») |
| `l2_input_missing` | `error` | Falta `events.parquet` o `carry_over.parquet` de `(θ, M)` | Completa L2 para ese θ y mes ([runbook de L2](operacion-l2.md)); luego relanza `l3-backfill` con los mismos inputs. Ese θ salió del rango y los demás siguieron (código 1) |
| `l2_lineage_missing` | `error` | La partición de L2 de `(θ, M)` no tiene `content_hash.json` o no es válido; `details` trae θ, mes, archivo y `reason` | Corre el backfill del linaje ([L2](operacion-l2.md#linaje-publicado-y-su-backfill-itsc-368)), que escribe el de las particiones que no lo tienen; si el mes es nuevo (publicado por una imagen de L2 anterior a la 0.11.0), vuelve a correr el backfill. Luego relanza `l3-backfill` con los mismos inputs. L3 no recalcula el linaje por su cuenta, a propósito |
| `l2_state_inconsistent` | `error` | L2 contradice a L1 o a un invariante de fila (TRD-L3 §9.2); `details` trae θ, mes, campo y los dos valores | Descarta primero L1: ids repetidos o marcas del proveedor (ver "Cascada"). Si L1 está sano, es un defecto de L2 o de L3: card con `details`. Es el hallazgo que detectó los duplicados de 2026-02 |
| `phase_ticks_mismatch` | `error` | No cuadra la conciliación de ticks de §9.1; `details` trae `N_M`, `Σ_cerrados`, `P_M`, `Cola_M` y `U_M` | Corre el seam-check de [L1](operacion-l1.md) y el de [L2](operacion-l2.md#paso-3-seam-check-de-continuidad) sobre el mes. Si ambos pasan, card con `details` |
| `input_missing` | `error` | El mes no tiene `consolidated.parquet` ni provisionales | Corre `l1-backfill` o `l1-monthly-close` del mes ([runbook de L1](operacion-l1.md)); luego relanza |
| `input_provisional_only` | `error` | El mes solo tiene `provisional-day=DD.parquet` | Espera el cierre de L1 (el consolidado sale el primer lunes del mes siguiente) o lanza `l1-monthly-close`; luego relanza |
| `theta_catalog_invalid` | `error` | El catálogo no existe, no se lee o incumple TRD-L2 §7.3. Código 2, sin escribir | Corrige `manifest/l2/thetas.yaml` ([runbook de L2](operacion-l2.md#el-catálogo-de-θ)); relanza |
| `theta_behind_frontier` | `warning` | `monthly` no procesó un θ; `details.family` es la pasada (`summaries`, `path`, `fit` o `spectrum`) y `details.reason` es `l3_frontier` (la serie de L3 de la familia tiene un hueco o no existe), `l2_missing` (L2 no tiene el mes) o `summaries_missing` (familia `path`, `fit` o `spectrum` sin `summaries.parquet` del mes) | `l3_frontier`: lanza `l3-backfill` de esa familia sin `from` ni `to`, que retoma desde la frontera de cada θ. `l2_missing`: completa L2 primero. `summaries_missing`: corre el backfill de `summaries`. No falla la unidad si otros θ avanzan |
| `theta_config_drift` | `info` | L3 tiene particiones de un θ que ya no está en el catálogo | Informa. Quitar un θ del catálogo no borra nada; si fue un error, restáuralo |
| `summaries_summary` | `info` | Uno por θ, mes y familia: filas, `content_hash` del archivo de la familia y de las entradas de L2 que usó | Es el linaje contra L2: sirve para comparar corridas y para detectar un mes obsoleto |
| `unit_timing` | `info` | Uno por unidad (mes): pared, tiempo por fase, CPU efectiva y consumida (`cpu_s`, `cpu_utilization`) y bytes leídos | Es la fuente de las cifras de "Volumen y costo" |
| `unit_process_died` | `error` | El proceso hijo de la unidad terminó sin resultado (`exit_signal` 9 es el OOM del cgroup, `signal_name` `SIGKILL`) | La unidad no se publicó y el rango se detuvo. Ver "Memoria acotada: un proceso por unidad y `L3_INFLIGHT_BYTES`" |
| `unit_profile` | `info` | Solo con `L3_PROFILE=1`, uno por unidad: las 40 funciones más caras por tiempo propio y acumulado | Es para proporciones, no para absolutos. Ver "Perfilar una unidad" |

Para leer los hallazgos de una corrida desde Cloud Shell, **baja primero solo las
carpetas de los días de la corrida y léelas en local**. Nunca abras un
`pyarrow.dataset` sobre `gs://<proyecto>-dq-findings/l3/` entero: descubre todos los
archivos del lago y lee el pie de cada uno por la red, y no termina (comprobado el
2026-10-17). Tampoco uses `pyarrow.fs` contra `gs://`: pide el token al servidor de
metadatos y falla si `gcloud` no tiene cuenta activa. (Desde `ops-script` aplica además
"La trampa del 403".)

Las particiones son **`detected_date=AAAA-MM-DD`** (el día en que corrió el job), no
el mes de los datos: el mes está en las columnas `year` y `month` de cada archivo. Por
eso se baja por la fecha de la corrida y se filtra por mes dentro del archivo.

```bash
# 1. Solo los días de la corrida (acepta comodines: detected_date=2026-10-1*).
rm -rf ~/dq-l3 && mkdir -p ~/dq-l3
gcloud storage cp -r "gs://<proyecto>-dq-findings/l3/detected_date=2026-10-17" ~/dq-l3/

# 2. Lee en local. MONTH es el mes de los datos; CHECK, el check_type.
DQ_LOCAL=~/dq-l3 MONTH=2026-09 CHECK=summaries_summary python3 - <<'PY'
import json
import os

import pyarrow.dataset as ds

year, month = (int(x) for x in os.environ["MONTH"].split("-"))
flt = (
    (ds.field("check_type") == os.environ["CHECK"])
    & (ds.field("year") == year)
    & (ds.field("month") == month)
)
table = ds.dataset(os.environ["DQ_LOCAL"], partitioning="hive").to_table(
    filter=flt, columns=["run_id", "detected_at", "details"]
)
for row in table.to_pylist():
    print(row["run_id"], row["detected_at"], json.dumps(json.loads(row["details"]))[:300])
PY
```

Variante para una corrida con perfil: imprime las claves de `unit_timing` del mes y las
15 primeras filas de `unit_profile`, por tiempo propio y por tiempo acumulado.

```bash
DQ_LOCAL=~/dq-l3 MONTH=2021-01 python3 - <<'PY'
import json
import os

import pyarrow.dataset as ds

year, month = (int(x) for x in os.environ["MONTH"].split("-"))
dataset = ds.dataset(os.environ["DQ_LOCAL"], partitioning="hive")


def details(check):
    flt = (
        (ds.field("check_type") == check)
        & (ds.field("year") == year)
        & (ds.field("month") == month)
    )
    table = dataset.to_table(filter=flt, columns=["detected_at", "details"])
    rows = sorted(table.to_pylist(), key=lambda r: r["detected_at"])
    return [json.loads(r["details"]) for r in rows]


for timing in details("unit_timing"):
    print("unit_timing:", ", ".join(timing))
    print({k: timing[k] for k in ("wall_s", "cpu_s", "cpu_utilization", "cores")})
for profile in details("unit_profile"):
    print(f"unit_profile: wall_s={profile['wall_s']}")
    for key in ("top_tottime", "top_cumtime"):
        print(key)
        for r in profile[key][:15]:
            print(
                f"  {r['tottime_s']:9.3f} {r['cumtime_s']:9.3f} {r['ncalls']:>10} "
                f"{r['function']} ({r['file']}:{r['line']})"
            )
PY
```

## Relanzar un mes

Un mes ya construido se reescribe con `force`, para los 50 θ, con el mismo
contenido si las entradas no cambiaron (`content_hash` idéntico: RNF-L3-03).

| Input | Valor |
| --- | --- |
| `job` | `l3-backfill` |
| `from` | el mes `M` |
| `to` | **el mismo mes `M`** |
| `force` | **marcado** |
| `series_start` | vacío |

**`to` no se deja vacío**: con `force` y `to` vacío el backfill reprocesaría de
`M` hasta el último mes. Debe dejar una sola línea `unidad <mes>: θ=50 eventos=… wall_s=…`. Si el mes
nunca falló y solo quieres que avance, no uses `force`: relanza los mismos inputs
y la frontera hace el resto.

## Agregar un θ

Sin PR ni reproceso de los θ existentes. Desde Cloud Shell, edita el catálogo
único como describe el [runbook de L2](operacion-l2.md#agregar-θ-nuevos), y en este
orden:

1. `l2-backfill` con todo vacío: solo el θ nuevo recorre la serie.
2. `l3-backfill` con todo vacío: los θ que ya llegaron al último mes se saltan y
   **solo el nuevo** recorre la serie desde `2017-08`. Mientras L2 no termine,
   `l3-monthly` deja `theta_behind_frontier` para el nuevo.

Un θ pequeño domina el volumen (`dc-descriptors` crece ≈ 45 B por evento y θ).

## Cascada cuando L1 reprocesa un mes

Si L1 corrige un mes `M`, quedan obsoletos L2 (cuyo carry-over encadena los
meses siguientes), los tiles de viz y las filas de L3 de los eventos que leyeron
ticks de `M`. El orden y los comandos están en el
[runbook de L1, "Ids repetidos"](operacion-l1.md#ids-repetidos-itsc-351):
`l1-backfill` con `force` sobre `M`; seam-check de L1; `l2-backfill` con `force`,
`from = M` y `to` = el último mes; `viz-tiles` con `force` en el mismo rango; y,
al final, **`l3-backfill` con `force`, `from = M` y `to` vacío**, que debe
completar sin `l2_state_inconsistent`. Cada paso con éxito antes del siguiente.

Caso real (ITSC-351): L1 había dejado 2 000 `agg_trade_id` repetidos en 2026-02
(3 000 filas sobrantes). L2 los procesó como precios reales sin error y fue la
compuerta de L3 la que los detectó (`l2_state_inconsistent`, rango 5 del
histórico). L2 no cambió de contenido; sí cambió L3 desde 2026-02.

## La cadena mensual

`monthly-close` de L1 dispara el workflow `l1-run-job`, que encadena
**`l1-monthly-close` → `l2-monthly` → `viz-tiles` → `l3-monthly` → `l3-monthly-path` → `l3-monthly-fit` → `l3-monthly-spectrum`**,
cada uno solo si el anterior terminó bien y sin overrides (cada job toma el mes
anterior). L3 va al final porque depende del cierre de L2 y de que viz no quede
detrás (decisión del 2026-10-13, [TRD-L3 §11](../TRD/l3.md#11-operaciones)).
`l3-monthly` escribe `summaries.parquet` (familia S) y `l3-monthly-path`, la pasada
de la familia T (`--mode monthly --family path`, ITSC-396), lo necesita como
esqueleto: por eso el workflow espera a `l3-monthly` y T corre solo si S terminó
con código 0. Desde ITSC-402 el workflow también espera a `l3-monthly-path`, y
`l3-monthly-fit`, la pasada de la familia A (`--mode monthly --family fit`), corre solo si T
terminó con código 0. A solo necesita `summaries.parquet`, no `path.parquet`, pero la cadena
es lineal y la Épica ITSC-397 fija ese orden. Desde ITSC-415 el workflow también espera a
`l3-monthly-fit`, y `l3-monthly-spectrum`, la pasada de la familia F (`--mode monthly --family spectrum`,
32 GiB y 8 vCPU), corre solo si A terminó con código 0. F tampoco necesita `path.parquet` ni
`fit.parquet`, solo `summaries.parquet`, pero el orden lo fija la Épica ITSC-410. El workflow no espera a
`l3-monthly-spectrum`: sigue su ejecución en *Cloud Run → Jobs → l3-monthly-spectrum*. Así `path.parquet`,
`fit.parquet` y `spectrum.parquet` del mes nuevo existen sin intervención y las fronteras de T, de A y de F
siguen a la de S mes a mes.

**Si `viz-tiles` falla un mes, `l3-monthly` no corre.** Costo asumido del diseño.
Qué hacer:

1. Resuelve `viz-tiles` con el [runbook de viz](operacion-viz.md) y relánzalo
   (*Run job*, `job` = `viz-tiles`, `from` = el mes).
2. Lanza **`l3-monthly` a mano** (*Run job*, `job` = `l3-monthly`, `from` = el
   mes, `to` y `force` vacíos). No vuelvas a lanzar `monthly-close`: relanzaría
   `l2-monthly`.
3. Lanza **`l3-monthly` con `family` = `path`** (mismo mes, `to` y `force` vacíos):
   la cadena no llegó a `l3-monthly-path`, y sin este paso la frontera de T
   queda un mes detrás de la de S.
4. Lanza **`l3-monthly` con `family` = `fit`** (mismo mes, `to` y `force` vacíos):
   la cadena tampoco llegó a `l3-monthly-fit`, y sin este paso la frontera de A
   queda un mes detrás.
5. Lanza **`l3-backfill-spectrum`**, sin `from` ni `to` (o con `from` = el mes): la cadena tampoco llegó a
   `l3-monthly-spectrum`, y sin este paso la frontera de F queda un mes detrás. No lo lances como
   `l3-monthly` con `family` = `spectrum`: corre en 4 GiB y F pide 32 GiB.
6. Verifica que no queden `theta_behind_frontier`, de S (`details.family` =
   `summaries`), de T (`path`), de A (`fit`) ni de F (`spectrum`): si los hay, `l3-backfill` (o
   `l3-backfill-spectrum` para F) sin `from`
   ni `to`, con la familia que corresponda, los pone al día.

**Si `l3-monthly-path` falla un mes, S no se ve afectada, pero A y F tampoco corren**: S
ya publicó, y el workflow termina con error en ese eslabón sin lanzar
`l3-monthly-fit` ni `l3-monthly-spectrum` (la cadena es lineal). El fallo se ve en *Cloud Run → Jobs →
l3-monthly-path* y en los hallazgos de T. Relánzalo a mano como `l3-monthly` con
`family` = `path` y el mes, después `l3-monthly` con `family` = `fit` y el mes, y al final `l3-backfill-spectrum` (F). Si el
mes quedó rezagado (`theta_behind_frontier` con `family` = `path`), `l3-backfill`
con `family` = `path`, sin `from` ni `to`, lo pone al día. `l3-monthly-path` termina
con código 1 en las mismas condiciones que `l3-monthly`: ningún θ listo y rezagados.

**Si `l3-monthly-fit` falla un mes, S y T no se ven afectadas, pero F tampoco corre**: ya
publicaron, y desde ITSC-415 el workflow espera a `l3-monthly-fit`: termina con error en ese eslabón
sin lanzar `l3-monthly-spectrum`. El fallo se ve en *Cloud Run → Jobs → l3-monthly-fit* y en los hallazgos
de A. Relánzalo a
mano como `l3-monthly` con `family` = `fit` y el mes, y después `l3-backfill-spectrum` (F). Si el mes quedó rezagado
(`theta_behind_frontier` con `family` = `fit`), `l3-backfill` con `family` = `fit`,
sin `from` ni `to`, lo pone al día. Termina con código 1 en las mismas condiciones
que `l3-monthly`. Su timeout es de 9 000 s (el mes más lento de A, 2023-03, tomó
1 240 s).

**Si `l3-monthly-spectrum` falla un mes, S, T y A no se ven afectadas**: ya publicaron, y el
workflow ya había terminado bien porque no espera al último eslabón; el fallo solo
se ve en *Cloud Run → Jobs → l3-monthly-spectrum* y en los hallazgos de F. Relánzalo desde
*Cloud Run → Jobs → l3-monthly-spectrum → Ejecutar* (toma el mes anterior) o, para un mes puntual,
`l3-backfill-spectrum` con `from` = el mes (*Run job*, `to` y `force` vacíos). Si el mes quedó rezagado
(`theta_behind_frontier` con `family` = `spectrum`), `l3-backfill-spectrum` sin `from` ni `to` lo pone al día.
Termina con código 1 en las mismas condiciones que `l3-monthly`. Su timeout es de 7 200 s (el mes más
lento de F, 2023-02, tomó 774 s en el backfill de 130 M). Un `event_over_budget` o un OOM de F se leen en la sección
«Leer un fallo»; no se arreglan subiendo el timeout.

Un `l3-monthly` solo termina con código 1 si ningún θ estaba listo y había
rezagados (un mes perdido no pasa como éxito); con algún θ al día o nada que
procesar termina con 0. El scheduler de `monthly-close` (día 8) está con
`paused = false` desde ITSC-353 (`infra/stacks/batch/l1/main.tf`); no lances a
mano `monthly-close` ni `l3-monthly` para el mismo mes y modo que Scheduler esté
ejecutando. El primer cierre programado es el 2026-11-08.

## Volumen y costo

Medidos sobre el histórico completo: el volumen y el núcleo original, en ITSC-335
(2026-10-15), el núcleo nuevo, en ITSC-364 (2026-10-22), y con el tamaño definitivo de
2 vCPU, en ITSC-378 (2026-10-25). Detalle en
[TRD-L3 §10.2, §10.4 y §10.5](../TRD/l3.md#104-tamaño-de-l3--estimación-por-fila).

| Medida | Valor |
| --- | --- |
| `dc-descriptors/l3/` | 46 742 260 408 B (**43,5 GiB**) en 5 500 `summaries.parquet`; 2,06 veces L2; ≈ 45 B por evento (1 042 M de filas) |
| Suma de `wall_s` de los 110 meses | **2 vCPU (ITSC-378): 6 556 s (job 6 638 s, 1,84 h); ≈ 13 100 vCPU-s nominales (10 575 con `cores` 1,613).** 4 vCPU, núcleo nuevo (ITSC-364): 4 828 s (1,34 h); 18 992 vCPU-s (19 312 con los 4 asignados). Núcleo original (ITSC-335): 41 256 s (11,5 h); ≈ 165 000 vCPU-s y GiB-s |
| Costo de lista (0,000018 USD por vCPU-s y 0,000002 por GiB-s) | **≈ 0,29 USD a 2 vCPU (ITSC-378)**; ≈ 0,4 USD a 4 vCPU; ≈ 3,3 USD con el original. Un cálculo sobre `wall_s`, no una cifra de Billing |
| Mes más pesado | **2 vCPU: 2022-11, 183,7 s**; 4 vCPU: 2022-11, 141,4 s. Original: 2021-01, 1 419 s (46,0 M de eventos); 2023-03, el máximo por ticks, 873 s |
| `cpu_utilization` | **2 vCPU (ITSC-378): p10 0,470, p50 0,637, mínimo 0,120 (2017-08); 99 meses bajo 0,80.** 4 vCPU (ITSC-364): p10 0,312, p50 0,510, mínimo 0,116 (2017-08); ningún mes llega a 0,80 |
| RSS pico máximo | **2 vCPU (ITSC-378): 2 054 MiB (2020-03), 50 % de 4 GiB.** 4 vCPU, núcleo nuevo: 3 545 MiB (2017-12), 86 % de 4 GiB. Original: 1 267 MiB (2018-01), 31 % |
| Cupo gratuito | Es de la cuenta de facturación, no de la capa: L3 fue el 41 % del CPU de octubre y los créditos cubrieron el costo (facturado 0) |
| Estado estacionario (`l3-monthly`) | Como máximo lo que el mes más pesado: menos de un centavo (183,7 s × 2 vCPU) |

Para repetir la medición:

```bash
gcloud storage du -s -h gs://<proyecto>-dc-descriptors/l3
```

Los `unit_timing` (pared y fases por mes) y los `summaries_summary` (filas y
`content_hash` por θ y mes) están en `gs://<proyecto>-dq-findings/l3/`; el
snippet de "Leer un fallo" (baja primero la carpeta `detected_date=` del día) con `CHECK=unit_timing` o `CHECK=summaries_summary` los lee, y
`details` de `unit_timing` trae la pared y el tiempo de cada fase. La pared
facturable de una tarea es la de la ejecución
(`gcloud run jobs executions describe <ejecución> --format='value(status.startTime,status.completionTime)'`),
que incluye el arranque. Billing tarda hasta 24 h en reflejar el consumo y no
separa por job.

## Perfilar una unidad

Para saber en qué funciones se gasta la pared de un mes (por ejemplo, cuánto de la
escritura es `_check_keys`, la compresión ZSTD o Python) se corre la unidad con
`L3_PROFILE=1`: corre bajo `cProfile` y deja, además de sus hallazgos de siempre, un
`unit_profile` con las 40 funciones más caras por tiempo propio (`top_tottime`) y por
tiempo acumulado (`top_cumtime`). Está en
[TRD-L3 §9.3](../TRD/l3.md#93-tipos-de-chequeo-check_type).

**Es para proporciones, no para absolutos.** `cProfile` instrumenta cada llamada y
añade entre 30 % y 100 % de pared, más a las funciones pequeñas y muy llamadas. No
compares el `wall_s` de una corrida perfilada con el de una sin perfil; el `unit_timing`
de la corrida perfilada también sale inflado.

`run-job.yml` no admite variables de entorno, así que el perfil se lanza **desde Cloud
Shell**. `--update-env-vars` en `execute` vale solo para esa ejecución: el job no
cambia. Los `--args` son los mismos que arma `run-job.yml` para `l3-backfill` con
`from = to = 2021-01` y `force` (los imprime
`.github/scripts/run-job-args.sh l3-backfill 2021-01 2021-01 true ""`):

```bash
gcloud run jobs execute l3-backfill \
  --project <proyecto> --region <región> \
  --update-env-vars L3_PROFILE=1 \
  --args="--mode,backfill,--from=2021-01,--to=2021-01,--force" \
  --wait
```

Un mes pesado como 2021-01 tarda unos 1 419 s sin perfil y hasta el doble con él
(≈ 5 700 vCPU-s sin perfil, ≈ 0,10 USD de lista). `force` reescribe el mes con el
mismo contenido: los `content_hash` de los 50 θ deben coincidir con los de la corrida
anterior. No lances otra ejecución de `l3-backfill` a la vez.

Para leer el resultado, baja la carpeta `detected_date=` del día y corre la variante con
perfil del snippet de "Leer un fallo": imprime las claves de `unit_timing` y las 15
primeras filas de `unit_profile`.

## Hilos y topes de la unidad: `L3_READERS`, `L3_INFLIGHT`, `L3_WRITERS`, `L3_ENGINE_THREADS` y `L3_THREADS`

Cada mes es un orquestador de E/S que alimenta al motor nativo
([ADR-L3-16](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa)):
Python lee, escribe y mide; los hilos nativos del motor calculan. Son opcionales y se dejan sin fijar:

| Variable | Qué fija | Por defecto |
|---|---|---|
| `L3_READERS` | R: row groups de L1 que se leen y decodifican a la vez. Entero ≥ 1 | 2 |
| `L3_INFLIGHT` | K: row groups empujados al motor que aún anclan sus ticks; el orquestador no pide el K + 1 hasta que uno termina. Entero ≥ 1 | 4 |
| `L3_WRITERS` | W: escritores de row groups de salida (cada θ en orden, uno a la vez por θ). Entero ≥ 1. 12 es el techo medido: con 24 la pared empeoró 17 % (T4c) | 12 |
| `L3_ENGINE_THREADS` | Hilos nativos del motor. Entero ≥ 1 | los vCPU efectivos redondeados (`round(cores)` de `unit_timing`): 2 en `l3-backfill` |
| `L3_THREADS` | Pool de E/S: lectura de las fronteras de L2 y conciliación. Entero ≥ 1; nunca se usan más que θ | `ceil(3 × cores)`, nunca más que θ: 7 a 2 vCPU, 12 a 4 y 26 a 8 (con los `cores` medidos en T5: 2,086, 3,945 y 8,342) |
| `L3_META_WORKERS` | Pool de metadatos (ITSC-369): pasada de entrada de cada θ (`events.parquet`, carry-over, huella), pie de L1, apertura de los escritores y publicación. Son esperas de red de un viaje, no CPU: no sigue a los vCPU. Entero entre 1 y 64; nunca se usan más que θ | 16 (nunca más que θ) |
| `L3_FRONTIER_WORKERS` | Lectores de la verificación de la frontera (ITSC-420, ITSC-424): una tarea por (θ, mes), solo pies. En `gs://` cada pie se baja con el cliente de Google (una petición de rango de los últimos 64 KiB y otra solo si el pie es mayor; 10 s por petición y 5 intentos con espera exponencial entre ellos, 0,5, 1, 2 y 4 s; si se agotan, o ante un error permanente como 403, el transporte falló y no el archivo: la verificación aborta, la corrida termina con código 1 diciendo qué archivo no pudo leer, sin procesar ninguna unidad, y hay que relanzarla; un 404 y un pie que llegó y no es Parquet válido siguen contando como «no se pudo leer», es decir, archivo inválido), porque el acceso de pyarrow a GCS tiene un tope de ≈ 12 a 16 archivos por segundo por proceso (ITSC-421) y más lectores no lo mueven; con 8 lectores el cliente midió 201,7 pies por segundo. Entero de 1 a 256 (0, negativo, mayor que 256 o no entero es error de uso, código 2; cada lector es un hilo y una conexión del cliente); se puede cambiar sin alterar el resultado, que no depende del número de lectores. Memoria: a lo sumo la cola de un pie por lector a la vez (64 KiB, o el pie si es mayor) más el caché de filas por row group de `events.parquet` (solo fuera de S, liberado al terminar la verificación; por entrada, 8 B por row group no vacío más ≈ 200 B fijos de ruta y objeto, ≈ 1,1 MB de costo fijo con 5 550 entradas) | 8 |

El stack `l3` no fija ninguna: los valores siguen a los vCPU y el resultado (tablas y
`content_hash`) es el mismo en cualquier combinación. Un valor que no sea un entero ≥ 1 termina
la corrida con código 2, sin escribir nada. `L3_THREADS=1` quita el pool de E/S (la compuerta, la
apertura, la conciliación y la publicación van en serie y las fronteras de L2 se leen en el hilo
principal); sirve de línea base. `L3_PREFETCH` ya no existe.

**Qué cuesta cada uno en memoria.** Cada row group de L1 en vuelo suma ≈ 48 MB anclados (K) o,
mientras se decodifica, ≈ 1,8 × 48 MB (R, por los temporales de Arrow). **Los escritores** pesan por lo
sellado que esperan: el orquestador no empuja otro row group mientras haya
`PENDING_PER_WRITER × W` row groups de salida sin escribir. Cada uno ocupa ≈ 8 MiB (256 B por
evento × ≈ 34 000 eventos por row group de L2 en 2021-01). Con `PENDING_PER_WRITER = 3` y
W = 12 el tope son 36 row groups ≈ 290 MiB, igual que los 8 × 4 de antes; con 8 y W = 12 eran
96 ≈ 770 MiB y T4b midió `rss_peak_mib` 2 331 contra 1 864 de T4 (W = 4). Si cambias W,
rehaz la cuenta: `3 × W × 8 MiB`. La cuenta completa está en
[TRD-L3 ADR-L3-16, «Memoria del orquestador»](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa).
Se acepta una combinación si `rss_peak_mib` queda < 3 500 a 4 vCPU con el asignador de la imagen (la
configuración por defecto mide 3 126 MiB); con el asignador de 16 KiB de L2 el criterio es ≤ 2 048.
El límite y su regla de retroceso están en [«Asignador por defecto de L3»](#el-asignador-malloc_mmap_threshold_-y-malloc_trim_threshold_-itsc-366-itsc-367).

**Cómo leer `unit_timing`** (todas las fases son pared; [TRD-L3 §9.3](../TRD/l3.md#93-tipos-de-chequeo-check_type)):

| Campo | Qué dice |
|---|---|
| `cpu_utilization` | `cpu_s / (wall_s × cores)`: la medida del objetivo (meta de T4: ≥ 0,90; objetivo de E6: 0,95) |
| `engine_busy` | Fracción del tiempo del bucle con ítems en la cola del motor. Si es baja, el motor espera entrada: mira `read_s` y `inflight_max` |
| `inflight_max` | Máximo de row groups en el motor. Si toca `inflight` y `engine_busy` es alto, el motor no es el que espera; si no lo toca, subir K no ayuda |
| `read_s` | Lo que el hilo principal esperó a las lecturas (L1 y fronteras de L2) |
| `read_wall_s`, `read_bytes` | Pared con alguna lectura en vuelo y bytes comprimidos que viajaron (L1 y L2). La regla del humano: leer a la velocidad del volumen (1,25 GB en 2021-01, ≤ 15 s). Con contrapresión crece sin que la lectura sea lenta: `read_bytes / read_wall_s` es la tasa mientras hay lecturas |
| `write_s` | Pared con algún escritor ocupado. Pegada a `aggregate_s` y con `engine_busy` bajo, los escritores son el cuello: sube `L3_WRITERS` |
| `gate_s`, `setup_s`, `aggregate_s`, `publish_s`, `reconcile_s` | Tramos seguidos del hilo principal; `other_s` es lo que falta hasta `wall_s`. `gate_s` es abrir `events.parquet` de los θ y arrancar la lectura de sus fronteras (una tarea por θ) y `setup_s`, el motor, el pie de L1 y la compuerta de carry-over (los escritores se abren en el pool en ese tramo, sin que nadie los espere); `lineage_s` ya no existe |
| `gate_open_s`, `gate_frontier_s`, `setup_carry_s`, `setup_carry_wait_s`, `setup_l1_s`, `setup_l1_wait_s`, `setup_engine_s`, `setup_writers_s`, `publish_work_s`, `publish_serial`, `meta_workers` | El desglose del costo fijo de la unidad (ITSC-369; [ADR-L3-16, «Costo fijo por unidad»](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa)). Cada paso por θ trae `*_s`, su pared, y `*_work_s`, la suma de lo que duró cada tarea: `work` ≫ pared es espera solapada; `work` ≈ pared es espera en serie, y lo que se busca es que no ocurra. `gate_open_*` es abrir `events.parquet`; `gate_frontier_*`, arrancar sus fronteras; `setup_carry_*`, la compuerta de carry-over (carry del mes y del anterior y huella: 3 viajes por θ); `setup_writers_*`, abrir los escritores (nadie los espera). Lo que el hilo principal esperó dentro de `setup_s` es `setup_carry_wait_s` + `setup_l1_wait_s` + `setup_engine_s`; el resto es armar el motor y el escritor. Con `L3_THREADS=1` (`meta_workers` = 0) no hay pool: la compuerta y los escritores corren en el hilo principal, `setup_carry_wait_s` es 0 y esa espera está en `setup_carry_s` y `setup_writers_s`. `publish_serial` son las publicaciones que empezaron sin otra en curso: ≈ 1 con el solape, igual a los θ si fue en serie. **Cómo leerlo:** un mes liviano con `gate_s + setup_s + publish_s` alto y `*_work_s` ≈ n_θ × el viaje: sube `L3_META_WORKERS` (tope 64); con `meta_workers` ya en 16 y `setup_carry_work_s ÷ setup_carry_s` ≈ 16, el pool es el límite y son los viajes por θ los que cuestan. Con `*_work_s` bajo y la pared alta, la espera está en otra parte (hilo principal ocupado o el pool de E/S). `meta_workers` = 0 es `L3_THREADS=1` |
| `minor_faults`, `major_faults`, `voluntary_switches`, `involuntary_switches` | Contadores del kernel de la unidad. Con `cpu_system_s` alto: muchos fallos de página (millones) apuntan a memoria y asignador; muchos cambios de contexto voluntarios, a candados o red; ninguno de los dos, a otra causa |
| `mmap_threshold` | Umbral de `mmap` de glibc con que corrió la unidad: `MALLOC_MMAP_THRESHOLD_` o 33554432; `null` si quedó dinámico. Dice con qué corrió cada fila del cuadro de §10.2 |
| `trim_threshold` | Umbral de recorte del heap con que corrió la unidad: `MALLOC_TRIM_THRESHOLD_` (1073741824 en la imagen); `null` si no está fijada y glibc recorta con su umbral dinámico |
| `rss_before_trim_mib`, `rss_after_trim_mib` | `VmRSS` (no el pico) justo antes y después de devolver la memoria al kernel al cerrar la unidad. La diferencia es lo que el trim devolvió; `rss_after_trim_mib` de mes a mes dice si el proceso acumula entre unidades |
| `mem_peak`, `mem_close_before_trim`, `mem_close_after_trim` | De qué está hecho el RSS (ITSC-375): la muestra del RSS más alto que vio el hilo `l3-memory-sampler` y las del cierre, antes y después del trim. Cada una trae `rss_mib`, `arena_mib` (lo que las arenas piden al sistema), `hblkhd_mib` (regiones `mmap`), `uordblks_mib` (en uso), `fordblks_mib` (libre que glibc retiene), `keepcost_mib`, `arrow_mib`, `engine_inflight` (tramos anclados; `null` al cerrar) y `elapsed_s`. Con `trims` = 0, si `fordblks_mib` es la mayor parte de `rss_mib` en `mem_peak` el pico es retención del asignador y no datos vivos. Con `trims` > 0 esa lectura engaña (`fordblks` cuenta páginas que el trim ya devolvió y puede pasar de `rss_mib`): se mira lo residente sin uso, `rss_mib − (uordblks_mib + hblkhd_mib)`, y la memoria viva en `uordblks_mib` y `arrow_mib`. Sin `mallinfo2` los campos de glibc son `null` |
| `mem_samples`, `mem_peak_coverage` | Ticks del muestreador y `rss_mib` de `mem_peak` ÷ `rss_peak_mib`. Bajo 0,9 el muestreador no vio el pico: baja `L3_MEMORY_SAMPLE_S` (ver «Variables») y repite; es un ajuste, no una falla |
| `trims`, `trim_s`, `trim_rss_mib` | El trim por marca de agua (ITSC-376): cuántos `malloc_trim(0)` hizo el muestreador durante la unidad, la suma de lo que tardaron (s) y la marca con que corrió (`L3_TRIM_RSS_MIB`; 0 si estaba desactivado). `trims` = 0 en los meses chicos es lo esperado: no llegan a la marca. En los densos, `trim_s` ÷ `wall_s` es lo que cuesta el trim; si estorba al motor (`trim_s` o `cpu_s` suben), sube `L3_TRIM_MIN_S`. `fordblks_mib` no mide lo que el trim devolvió: `malloc_trim(0)` entrega páginas con `madvise(MADV_DONTNEED)` sin sacar los chunks de las listas libres, así que con el trim funcionando `fordblks_mib` puede seguir alto. Lo que el trim sí mueve es lo residente sin uso, `mem_peak.rss_mib − (mem_peak.uordblks_mib + mem_peak.hblkhd_mib)`, y `rss_peak_mib` contra el de la misma unidad sin trim |
| `boundaries_peak_mib` | Máximo de fronteras de L2 que el motor tuvo en mano |

Para comparar dos corridas usa `wall_s`, `cpu_s` y `cpu_utilization`. `run-job.yml` no admite
variables de entorno: para fijarlas en una corrida suelta se lanza **desde Cloud Shell**
(`--update-env-vars` vale solo para esa ejecución; el job no cambia). Por ejemplo, un solo
lector y un solo escritor:

```bash
gcloud run jobs execute l3-backfill \
  --project <proyecto> --region <región> \
  --update-env-vars L3_READERS=1,L3_WRITERS=1 \
  --args="--mode,backfill,--from=2021-01,--to=2021-01,--force" \
  --wait
```

**La corrida T5 de ITSC-365** (los valores por defecto: R = 2, K = 4, W = 12, motor de 4 hilos a
4 vCPU, imagen 0.12.0) se lanza igual, y antes una corrida con `L3_PROFILE=1` para explicar
`cpu_system_s` (ver la tabla de arriba y la entrada de ITSC-365 en
[TRD-L3 ADR-L3-16](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa)).
Metas de T5: `cpu_utilization` ≥ 0,90 (objetivo 0,95), `wall_s` ≤ 100 s (el piso de T4b es
73 s), `rss_peak_mib` ≤ 2 048, `cpu_throttled_s` ≤ 25 y los 50 `content_hash` y los 50
`unassigned_ticks` idénticos a los de ITSC-335. El resultado va como comentario en ITSC-365 y
como fila en el cuadro de §10.2.

**La corrida T4 de ITSC-363** (los valores por defecto de entonces: R = 2, K = 4, W = 4, motor de 4 hilos a
4 vCPU) se lanza con *Actions → Run job*, `l3-backfill`, `from = to = 2021-01` y `force`, tras el
merge y el `apply` del stack `l3`; el resultado se registra como comentario en ITSC-363 y en el
cuadro de
[TRD-L3 §10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición).
Metas: `cpu_utilization` ≥ 0,90, `wall_s` ≤ 120 s, `rss_peak_mib` ≤ 2 048, `read_wall_s` ≤ 15 s y
los 50 `content_hash` idénticos a los de ITSC-335. Si `read_wall_s` no se cumple, antes de tocar
nada se mide el ancho de banda de GCS al job con la descarga de un objeto grande (un
`consolidated.parquet` entero) y se compara con `read_bytes / read_wall_s`. Para ajustar R, K y W
se repite la corrida con `--update-env-vars` y se anota cada una como una fila más del cuadro.
Un perfil con hilos (`L3_PROFILE=1`) ve todos los hilos y sus tiempos son de hilo, no de pared.

## El asignador: `MALLOC_MMAP_THRESHOLD_` y `MALLOC_TRIM_THRESHOLD_` (ITSC-366, ITSC-367)

**Qué corre por defecto.** La imagen de L3 (desde la 0.14.0) fija `MALLOC_MMAP_THRESHOLD_=33554432`
(32 MiB, el máximo de glibc) y `MALLOC_TRIM_THRESHOLD_=1073741824` (sin recorte del heap). Con el
umbral de 16 KiB que L3 heredó de L2, cada buffer grande era un `mmap`/`munmap` que se volvía a tocar
página por página: 32,6 M de fallos de página y ≈ 100 s de `cpu_system_s` por unidad. Con la
configuración nueva, en 2021-01 y a igual cuota de CPU, la unidad gasta **−31 % de CPU y −25 % de
pared** (376 a 260 s y 126 a 94 s) a cambio de **+1,1 GiB de RSS** (2 011 a 3 126 MiB, 900 MiB bajo
los 4 GiB del job). La decisión, las cifras de T5, T6 y T6b y la regla de retroceso están en
[ADR-L3-16](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa),
«Asignador por defecto de L3».

`memory.tune_allocators()` respeta `MALLOC_MMAP_THRESHOLD_` si es un entero entre 0 y 33 554 432; un
valor inválido deja un aviso en el log y rige 33 554 432. Sin la variable (en local y en pruebas)
rige el mismo valor. `MALLOC_TRIM_THRESHOLD_` la lee glibc al arrancar y no pasa por
`tune_allocators`. `unit_timing` dice con cuáles corrió la unidad (`mmap_threshold` y
`trim_threshold`).

**Qué mirar en una corrida.** `rss_peak_mib` ronda 3 100 y es lo esperado, no una fuga: glibc retiene
en el heap lo que la unidad libera, para reutilizarlo. Lo que sí es una alarma es que crezca con el
mes. Metas de la corrida T7 de ITSC-367 (valores por defecto, sin variables): `mmap_threshold`
33554432, `trim_threshold` 1073741824, `minor_faults` < 2 M, `cpu_system_s` < 20 s,
`rss_peak_mib` < 3 500 y los 50 `content_hash` idénticos a los de ITSC-335. Se lanza con *Actions →
Run job*, `l3-backfill`, `from = to = 2021-01` y `force`, tras el merge y el `apply` del stack
`l3`; el resultado va como comentario en ITSC-367 y como fila T7 del cuadro de
[§10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición).

**Regla de retroceso.** Si la validación de 110 meses (ITSC-364) muestra un mes sobre 3 500 MiB de
`rss_peak_mib`, se vuelve al umbral solo: se quita `MALLOC_TRIM_THRESHOLD_` del `ENV` del Dockerfile
(T6 midió 2 922 MiB con 4,2× menos fallos que el umbral de 16 KiB). No se midieron valores
intermedios de `MALLOC_TRIM_THRESHOLD_` y no se inventan.

**Entre unidades: se devuelve la memoria al cerrar (ITSC-371).** Un `backfill` corre decenas de
meses en un proceso y, sin recorte del heap, glibc no devuelve al kernel lo que cada mes libera (la
causa exacta es una hipótesis: TRD-L3 ADR-L3-16, «El RSS crece entre unidades»). Con la
imagen 0.15.0 el RSS crecía de 350 a 650 MiB por mes y el contenedor murió con signal 9 en el
quinto mes. Desde la 0.15.1 `process_unit` llama a `gc.collect()` y a `malloc_trim(0)` al terminar
cada unidad, con éxito o con error, y `unit_timing` registra el `VmRSS` de antes y de después
(`rss_before_trim_mib`, `rss_after_trim_mib`). **Qué mirar:** `rss_after_trim_mib` de mes a mes. Sin
alarma si queda casi plano (en local sube ≈ 2 MiB por unidad, por fragmentación); sí si crece
decenas de MiB por mes. `rss_peak_mib` es un pico y no lo ve.

**Si un backfill muere con signal 9 (OOM).** Desde la 0.16.0 no debería: cada unidad corre en un
proceso hijo y el tope de bytes acota los eventos abiertos (sección siguiente). Si pasa, el padre
sigue vivo y deja `unit_process_died` con `exit_signal` 9. Qué mirar, en orden: (0) los `trims` y el
`mem_peak` de los meses vecinos que sí terminaron (ITSC-376): si `trims` es 0 con un `rss_peak_mib`
sobre `trim_rss_mib`, el trim está desactivado (`L3_TRIM_RSS_MIB=0`) o el muestreador no lo vio
(`mem_peak_coverage` bajo); si `rss_peak_mib` queda sobre 2 000 con `trims` > 0, el resto es memoria
viva: mira `uordblks_mib` y `arrow_mib` de `mem_peak` (casillas del motor y salida sellada de Arrow)
y se baja con el diseño, no con el asignador. (1) el
`unit_timing` del mes que murió no existe (el hijo murió antes de emitirlo), así que la señal sale
de otros dos lados. En Cloud Logging, busca el aviso `L3_INFLIGHT_BYTES` del mes: el hijo lo emite
al empujar un tramo que por sí solo pasa del tope, antes de morir. Y mide la densidad del mes
con lo que sí existe: suma `metric_value` de los `events_summary` de L2 de ese mes (los eventos de
todos los θ, [`operacion-l2`](operacion-l2.md#paso-2-reproducibilidad)) y divídela por los ticks de
`consolidated.parquet` de L1 de ese mes: el tramo es `L3_LOT_EVENTS` ÷ esa densidad (ITSC-373), y si
trae más eventos que el tope, ese tramo no cabe: baja `L3_LOT_EVENTS` (el tramo sale de la densidad
media del mes y uno localmente denso puede pasar del tope) o sube la memoria del job (con
`L3_LOT_EVENTS=0` el corte no existe y el lote es el row group entero, peor). (2) Si es un mes normal, lo que cambió es el job o el asignador: compara `rss_peak_mib` con el de
los meses vecinos. (3) Relanza **desde Cloud Shell** con el asignador de T5, que devuelve la
memoria al kernel en cada `free`, o con más memoria en el job. Repite los `--args` del run que
murió, tal como los imprime `run-job-args.sh` (con `--force` si lo llevaba) y empieza en el mes
que murió: los meses anteriores ya quedaron publicados. Sin `--force` un mes ya publicado se
salta, así que quita la bandera solo si el run original no la llevaba.

```bash
gcloud run jobs execute l3-backfill \
  --project <proyecto> --region <región> \
  --update-env-vars MALLOC_MMAP_THRESHOLD_=16384,MALLOC_TRIM_THRESHOLD_=131072 \
  --args="--mode,backfill,--from=<AAAA-MM del mes que murió>,--to=<AAAA-MM>,--force" \
  --wait
```

Cuesta ≈ 100 s de CPU de sistema en los meses pesados, y los `content_hash` no cambian: no dependen
del asignador. (4) Abre una card con los `unit_timing` del run. Toda medición de memoria del
asignador se hace con **varias unidades** (`from` y `to` distintos), nunca con una sola: una
unidad no muestra lo que se acumula entre meses.

**La corrida de ITSC-371** (la lanza el humano tras el merge y el `apply` de `l3`): *Actions → Run
job*, `l3-backfill`, `from = 2017-08`, `to = 2018-01` y `force`, con los valores por defecto de la
imagen. Meta: `rss_peak_mib` de la última unidad ≤ 1,3 × el de la más grande del rango y
`rss_after_trim_mib` sin tendencia. El resultado va como comentario en ITSC-371 y en
[§10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición).

**Comparar con otro asignador.** `run-job.yml` no admite variables de entorno: una corrida suelta
con otra configuración se lanza **desde Cloud Shell**, sobre 2021-01 y con los `--args` de siempre;
`--update-env-vars` vale solo para esa ejecución. No lances otra ejecución de `l3-backfill` a la vez.
Por ejemplo, el umbral de 16 KiB de antes, para reproducir T5:

```bash
gcloud run jobs execute l3-backfill \
  --project <proyecto> --region <región> \
  --update-env-vars MALLOC_MMAP_THRESHOLD_=16384,MALLOC_TRIM_THRESHOLD_=131072 \
  --args="--mode,backfill,--from=2021-01,--to=2021-01,--force" \
  --wait
```

Compara `minor_faults`, `cpu_system_s`, `cpu_user_s`, `wall_s`, `cpu_throttled_s` y `rss_peak_mib`
con la fila de T7 y compara solo corridas con la misma cuota de CPU (`cores` de `unit_timing`): T6
corrió con 3,23 cores y su pared no se compara con la de T5. Si los fallos de página no bajan, la
fuente se busca con `strace -c -f` (conteo de `mmap`, `munmap`, `madvise` y `brk`) y `/usr/bin/time
-v` sobre el mes local 2020-01 en el contenedor.

## Memoria acotada: un proceso por unidad y `L3_INFLIGHT_BYTES` (ITSC-372)

Dos mecanismos, los dos por construcción y no por ajuste del asignador
([ADR-L3-16](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa),
«Memoria acotada por construcción»):

| Variable | Qué fija | Por defecto |
|---|---|---|
| `L3_UNIT_PROCESS` | `1`: cada unidad de `backfill` corre en un proceso hijo (`spawn`) y su memoria muere con ella; `0`: en el proceso de la CLI. `monthly` no la usa. Otro valor es código 2 | `1` |
| `L3_INFLIGHT_BYTES` | Tope de bytes de eventos entregados al motor que aún no cerraron, a una cifra por familia (ITSC-407): 337 B por evento en `summaries`, 769 B en `fit` y 369 B en `path` (cota inferior: T guarda una corrida por tramo suelto de un evento que cruza row groups); antes 337 B para las tres. `spectrum` (ITSC-412) cobra 217 B por evento más 4 B por cada retorno que el motor guarda de sus eventos abiertos (`Engine.buffered_ticks()`); aún no corre en la CLI. Entero ≥ 1 | 805 306 368 (768 MiB: ≈ 2,4 M de eventos de S, ≈ 1,0 M de A, ≈ 2,2 M de T) |
| `L3_LOT_EVENTS` | Eventos de un tramo: cada row group de L1 se parte en tramos de a lo más `L3_LOT_EVENTS ÷ densidad del mes` ticks (ITSC-373). Entero ≥ 0; `0` desactiva el corte | 1 000 000 (≈ 337 MB de casillas y fronteras en S, ≈ 769 MB en A y ≈ 369 MB en T y ≈ 217 MB más 4 B por retorno en vuelo en F; ITSC-375 probó 2 500 000 y no ganó nada, ITSC-376 lo revirtió) |
| `L3_MEMORY_SAMPLE_S` | Segundos entre ticks del hilo `l3-memory-sampler`, que lee `VmRSS` y, solo si supera su máximo, toma una muestra con `mallinfo2`. Número > 0; otro valor es código 2 (ITSC-375) | `0,25` |
| `L3_TRIM_RSS_MIB` | Marca de agua del trim periódico (ITSC-376): en cada tick, si `VmRSS` llega a estos MiB y pasó `L3_TRIM_MIN_S`, el hilo `l3-memory-sampler` llama a `malloc_trim(0)`. Entero ≥ 0; `0` lo desactiva (queda el del cierre); otro valor es código 2 | `1024` |
| `L3_TRIM_MIN_S` | Segundos mínimos entre dos trims periódicos. Número ≥ 0; otro valor es código 2 | `0,5` |

**Qué mirar en `unit_timing`.** `spawn_s` es el arranque del hijo (en local, 0,1 a 0,2 s; la
estimación para Cloud Run es ≈ 1 s por mes); `null` si la unidad corrió en el proceso de la CLI.
`rss_peak_mib` es el pico del hijo, de esa unidad sola: ya no hay deriva entre meses que mirar.
`inflight_events_max` e `inflight_bytes_max` son el máximo de eventos abiertos y su costo; el tope
se mira antes de empujar, así que `inflight_bytes_max` puede pasar de `inflight_bytes` hasta en un
tramo: es lo normal y no es una señal. La señal es `inflight_alone_bytes_max`, el máximo de
bytes abiertos tras empujar un tramo a un motor vacío: si pasa de `inflight_bytes`, un solo tramo
trajo más eventos que el tope (la unidad avanza igual y avisa en el log, con el tramo y los eventos
que trajo): el pico de ese mes es ≈ ese tramo, y se arregla con un lote más chico (`L3_LOT_EVENTS`) o
subiendo la memoria del job. Con el valor
por defecto (1 M de eventos ≈ 337 MB en S, ≈ 769 MB en A y ≈ 369 MB en T, contra un tope de 805 MB; en F, 217 MB más 4 B por cada retorno que el motor guarda en vuelo, `Engine.buffered_ticks()`, ADR-L3-19: sus tramos en vuelo dependen de los retornos guardados y no de una cifra fija) un tramo cabe con holgura en S y T y casi justo en A (ITSC-407: el tope se mira antes de empujar, así que caben a lo más `⌊tope ÷ (lote × cifra)⌋ + 1` tramos: 3 en S, 2 en A y 3 en T; antes A contaba a 337 B y admitía 3. `inflight_bytes_max` de la unidad de A sube con la cifra correcta y el pico de RSS no debe cambiar), y las
fronteras de L2 que `cover` trae por delante (hasta ≈ 1,6 M de eventos con 50 θ) se cuentan a 97 B,
lo que valen (ITSC-376, hoy 97 B con ITSC-399; antes de ITSC-376 se contaban a la tarifa entera (305 B entonces) e inflaban `inflight_alone_bytes_max`; las cifras de ITSC-376 son de cuando valían 65 B y 305 B; las de ITSC-393 en adelante, 81 B y 321 B): el aviso
no debe salir en S ni en T, y ahí si sale es una señal real. **En A puede salir** en los meses cuyo row group se parte en tramos de 1 M (ITSC-407): el lote ya ocupa 769 de los 805 MB del tope, y el aviso suma lo que sigue abierto de tramos anteriores y las fronteras que `cover` trae por delante, con un margen de ≈ 36 MB (un tramo ≈ 5 % más denso que la media basta); ahí no es una señal de falla y no hay que actuar. Ajustar el lote por familia es trabajo de otra card. `lot_events`
es el lote con que corrió (0 si no hay corte), `lot_ticks` el tamaño de tramo en ticks (`null` sin
corte) y `lots` los tramos empujados: en un mes normal `lots` es `row_groups_month` (más los de
meses anteriores que el lector entrega) y en uno denso es mayor. Con `L3_PROFILE=1` el perfil es del
hijo.

**El padre.** Su `VmRSS` es ≈ 80 MiB y no sube de un mes a otro: no importa lo que la unidad toca.
La memoria del job es la del padre más la del hijo de la unidad.

**Cuando un hijo muere.** El padre queda vivo, emite `unit_process_died` (`exit_signal` 9, `signal_name`
`SIGKILL`: el OOM del cgroup; `exit_code` -9) y termina con código 1 como con cualquier unidad
fallida: el mes no se publicó y los siguientes no se tocan. Una excepción que la unidad no tipó deja
el mismo hallazgo con `exit_code` 1 y el traceback en `error`.

**La corrida de ITSC-372** (la lanza el humano tras el merge y el `apply` de `l3`): *Actions → Run
job*, `l3-backfill`, `from = 2017-08`, `to = 2018-01` y `force`, con los valores por defecto de la
imagen. Metas: termina; `rss_peak_mib` de 2017-12 ≤ 1 500; el `VmRSS` del padre, plano; los
`content_hash` de los seis meses idénticos a los de ITSC-335 (`l3_compare_runs.py`). **Resultado:** terminó los
seis meses, pero 2017-12 picó a 3 002 MiB y 2018-01 a 3 400 MiB: un solo row group de 5,76 M de
eventos pasa solo del tope (`inflight_alone_bytes_max`) y el tope de bytes no lo acota. El aviso
`L3_INFLIGHT_BYTES` salió una vez por mes (uno en 2017-12 y uno en 2018-01), no en cada row group.
Lo cierra la corrida siguiente.

**La corrida de ITSC-373** (la lanza el humano tras el merge y el `apply` de `l3`): *Actions → Run
job*, `l3-backfill`, `from = 2017-08`, `to = 2018-01` y `force`, con los valores por defecto de la
imagen. Metas: termina; `rss_peak_mib` de 2017-12 y de 2018-01 ≤ 1 500; `lots` > `row_groups_month`
en 2017-12 (el mes se parte); `wall_s` de 2017-12 y 2018-01 no más de un 20 % peor que 26,0 y 38,8 s;
`l3_compare_runs.py` con `--from 2017-08 --to 2018-01` da 300 de 300. **Qué esperar de 2017-12:**
`lot_ticks` ≈ 164 000, ≈ 6 tramos por row group e `inflight_events_max` en pocos millones, no en
los 5,76 M de antes; sin aviso `L3_INFLIGHT_BYTES`. 2021-01 no se parte (`lots` = row groups).
Después, el humano decide si el backfill completo se relanza con los valores por defecto (ITSC-352
lo necesita para fijar el tamaño del job). El resultado va como comentario en ITSC-373 y en
[§10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición).

**La corrida de ITSC-375** (la lanza el humano tras el merge y el `apply` de `l3`): *Actions → Run
job*, `l3-backfill`, `from = 2017-08`, `to = 2018-01` y `force`, con los valores por defecto de la
imagen (lote de 2,5 M de eventos y `L3_MEMORY_SAMPLE_S` de 0,25). Metas: termina;
`l3_compare_runs.py` con `--from 2017-08 --to 2018-01` da 300 de 300; `lots` de 2017-11 vuelve a 1 y el
de 2017-12 sigue mayor que 3; `mem_peak_coverage` ≥ 0,9 en 2017-12 y 2018-01 (si no, baja
`L3_MEMORY_SAMPLE_S`, por ejemplo a 0,1, y repite: es un ajuste del muestreador); `wall_s` de 2017-12
no más de un 3 % peor que 29,9 s. **Qué esperar:** con tramos de 2,5 M el pico puede subir ≈ 100 MiB
sobre los 2 681 de 2017-12 (≈ 130 MiB por millón de eventos abiertos) y la CPU de los meses densos
debería recuperar parte del +38 %; si 2018-01 pasa de 3 072 MiB se anota, el job tiene 4 GiB y la
medición es el objetivo. El aviso `L3_INFLIGHT_BYTES` es esperable en 2017-12 y 2018-01: las
fronteras de L2 por delante del tramo (sobrestimadas a 321 B cuando valen 81 B; en esa corrida eran 305 B y 65 B) bastan para pasar el
tope. No es razón para bajar `L3_LOT_EVENTS`; se anota en la card. Un tramo que no cabe de verdad
sería `inflight_alone_bytes_max` mayor que el tope + 1,6 M × 321 B ≈ 1,32 GB (con 305 B, ≈ 1,29 GB). Si muere por memoria (`exit_signal` 9), relanza **desde Cloud Shell** con
`L3_LOT_EVENTS=1000000` (`--update-env-vars`) para obtener la medición igual; que 2,5 M no cabe entra
en la decisión. **Qué leer:** de `mem_peak` y `mem_close_before_trim` de 2017-12 y 2018-01, qué parte
del `rss_mib` es `fordblks_mib` (libre que glibc retiene), qué parte `uordblks_mib` + `hblkhd_mib` (en
uso) y qué parte `arrow_mib`. Lo que glibc retenía al cierre queda acotado:
`mem_close_before_trim.rss_mib − mem_close_after_trim.rss_mib` es una cota inferior (incluye lo que
soltó `gc.collect()`) y `fordblks_mib` antes del trim es la cota superior. Entre las dos muestras del
cierre la caída de `fordblks_mib` no pasa de la de `arena_mib`: es la cima devuelta de la arena
principal (el trim recorta solo ese top) más los heaps vacíos que `heap_trim` liberó de las
secundarias tras `gc.collect()`; las páginas interiores de los chunks libres de todas las arenas se
devuelven sin tocar `fordblks`, y `fordblks_mib` puede subir por lo que libera `gc.collect()`. Esa
diferencia es memoria devuelta, no retención que «desapareció» (README de la capa y TRD-L3 §6, fila
«Medición del pico»). Hasta TRD-L3 v2.11.0 se leía que `fordblks_mib` caía en ≈ `keepcost_mib`. El resultado va como comentario en ITSC-375 y en la entrada de decisión.

**Las corridas de ITSC-376** (las lanza el humano tras el merge y el `apply` de `l3`, **las dos
seguidas el mismo día** para que el host no cambie entre una y otra). (a) *Actions → Run job*,
`l3-backfill`, `from = 2017-08`, `to = 2018-01` y `force`, con los valores por defecto de la imagen
(lote de 1 M de eventos, trim en 1 024 MiB cada 0,5 s). (b) La misma desde Cloud Shell con el corte
en tramos apagado, y quitando la variable al terminar:

```bash
gcloud run jobs execute l3-backfill \
  --project <proyecto> --region <región> \
  --update-env-vars L3_LOT_EVENTS=0 \
  --args="--mode,backfill,--from=2017-08,--to=2018-01,--force" \
  --wait
```

`--update-env-vars` en `execute` vale solo para esa ejecución y el job no cambia (ver arriba), así que
no hay nada que quitar al terminar; si alguien la fijó con `gcloud run jobs update`, quítala con
`--remove-env-vars L3_LOT_EVENTS`.

Metas sobre (a): termina; `l3_compare_runs.py --from 2017-08 --to 2018-01` da 300 de 300;
`rss_peak_mib` de 2017-12 y 2018-01 ≤ 2 000; `cpu_s` de 2017-12 y 2018-01 no más de un 5 % sobre 55,9
y 103,6 s. Son las tres metas bloqueantes. Lo residente sin uso de `mem_peak`
(`rss_mib − (uordblks_mib + hblkhd_mib)`) es dato informativo, no meta: `mem_peak` se toma cuando el
RSS acaba de subir, justo antes del siguiente trim, así que lo retenido ahí está siempre en su máximo
(la card decía `fordblks_mib` < 30 %, que `malloc_trim(0)` no baja; ADR-L3-16, fila «Trim por marca
de agua»). Sobre (a) contra (b): si `cpu_s`
por mes difiere menos de 5 %, el corte en tramos no cuesta CPU y el +38 % de ITSC-373 se atribuye al
host o a otro cambio de 0.17.0 (se anota, sin card); si difiere más, se abre una card para encontrar
dónde paga el corte. Si 2018-01 queda sobre 2 000 MiB, la card siguiente (salida sellada de Arrow
acotada o asignador del motor) se crea con los `mem_*` de esta corrida. Compara solo corridas con la
misma cuota de CPU (`cores`). El resultado va como comentario en ITSC-376 y en la entrada de
decisión de ITSC-375.

## Lector de tramas: `DC_FRAMES_IO_THREADS` y `readers`

`dc_frames` lee cada row group de L1 con `pre_buffer=True`, en un archivo que abre y cierra por
row group, y las fronteras de L2 (`events.parquet`) por tramos de varios row groups sobre un
archivo abierto una vez (`EventFile`, [TRD-L3 ADR-L3-16](../TRD/l3.md#616-adr-l3-16--motor-de-agregación-nativo-ítems-por-row-group-y-θ-casillas-por-evento-fusión-asociativa)):
Arrow junta los rangos de bytes y los pide a la vez, en vez de una petición por columna y por página. Cuántas peticiones viajan en paralelo lo fija el pool de E/S de Arrow:

| Variable | Qué fija | Por defecto |
|---|---|---|
| `DC_FRAMES_IO_THREADS` | Hilos del pool de E/S de Arrow. Entero ≥ 1; un valor inválido hace fallar el import de `dc_frames` con `ValueError`, antes de leer nada | 8 |

Se lee al importar `dc_frames`, que solo importan `l3_dc_descriptors` y `ops_tools`. Los `VERSION` de L1, L2 y viz suben igual, porque `shared/` entra en cada imagen.
Como `L3_THREADS`, solo se sobrescribe lanzando desde Cloud Shell con `--update-env-vars`.
Más hilos de E/S no aceleran un row group suelto (es un solo rango de ≈ 15 MB): ayudan
cuando varios row groups se leen a la vez: los `L3_READERS` lectores de L1 y los tramos de
L2 de los 50 θ comparten este pool. Si `read_wall_s` de T4 no cumple, subir este valor es la
primera prueba. Cada lector de más cuesta ≈ 48 MB de RSS (≈ 1,8 × mientras decodifica) ([README de dc_frames](../../shared/dc_frames/README.md#lectura-pre_buffer-pool-de-es-y-readers)).

### Sonda del lector con `readers` (ITSC-362)

Los agentes no lanzan jobs: las dos corridas las lanza el humano con `ops-script`, después de
que el apply del stack `ops` lo publique (verifica con `gcloud storage ls
gs://<proyecto>-ops/scripts/l3_probe_reader.py`). Se pide `--sin-contar-io` porque envolver el
archivo para contar bytes serializa las lecturas (cada lectura toma el candado del archivo de
Python) y taparía lo que se quiere medir:

| Corrida | `args` |
|---|---|
| `readers = 1` | `--theta all --from 2021-01 --modo row-groups --readers 1 --sin-contar-io` |
| `readers = 2` | `--theta all --from 2021-01 --modo row-groups --readers 2 --sin-contar-io` |
| Línea base, opcional | `--theta all --from 2021-01 --modo row-groups --readers 1 --sin-contar-io --sin-pre-buffer` |

De la última línea (`sonda lector: …`) se copian `pared_s`, `s_por_row_group`, `rss_pico_mib`,
`arrow_pico_mib`, `s_read_row_group_l1` y `readers=`/`pre_buffer=`; la línea `pico del pool de Arrow=…` dice si quedó bajo el
umbral del lector, `(K + 1,5)` row groups (informativo; no es una cota: con `readers` > 1 el peor caso es `1 + readers × 2,1`); de `row groups de L1: …`, los decodificados. Los bytes salen por
metadatos (`bytes por metadatos`), porque `--sin-contar-io` no los mide. Con `readers` > 1 las
fases por hilo no se reportan (los hilos se solapan): decide la pared. Metas
([TRD-L3 §10.3](../TRD/l3.md#103-sonda-del-lector-de-tramas--umbrales-de-aceptación-se-escriben-antes-de-medir)):
`s_read_row_group_l1` ≤ 1,0 con `readers = 1` (es el tiempo medio de un `read_row_group` de L1, la misma métrica que la línea base de ≈ 2,3 s; `s_por_row_group` es la pared total, con L2 y la selección, y no se compara con ella) y `pared_s` ≤ 60 con `readers = 2`. Con `readers = 2`
se decodifican a lo sumo 2 row groups más que con 1, al final.

## Scripts de operación

Dieciséis scripts de `layers/ops_tools/scripts/`, para el job `ops-script`
([runbook de operación ad hoc](operacion-ops.md)). El apply del stack `ops` los publica en
`gs://<proyecto>-ops/scripts/` (ya no se suben a mano) y se lanzan con `job` = `ops-script`. Todos solo
leen, toman las raíces del proyecto de `OPS_RESULTS_URI` y también aceptan rutas
locales (`uv run`).

| Script | Para qué | `args` típicos |
| --- | --- | --- |
| `l3_probe_reader.py` | Mide el lector de tramas (pared por fase, RSS, bytes, row groups) contra los umbrales de TRD-L3 §10.3 | `--theta all --from 2023-03`; con lectores, `--theta all --from 2021-01 --modo row-groups --readers 2 --sin-contar-io` |
| `l3_check_month.py` | Verificación cruzada: agrega por su cuenta las tramas de cada evento del mes y compara fila a fila con `summaries.parquet` | `--month 2026-09` |
| `l3_compare_runs.py` | Compara dos corridas por sus hallazgos (`content_hash` y `rows` de cada θ y mes) y, con `--timing`, mide la nueva | `--base-dates 2026-10-14:2026-10-15 --new-dates 2026-10-22 --timing` |
| `l3_derived_check.py` | Prueba la vista `derived` (familia D) sobre un θ y un mes: resumen por columna, conteo de banderas e invariantes en un CSV | `--theta 0.00098052 --month 2026-09` |
| `l3_gap_probe.py` | Mide los huecos entre ticks consecutivos de L1 en un mes (cuantiles, máximo y conteos por umbral, con los huecos entre row groups) para fijar `silence_us` de la familia T | `--month 2018-02` |
| `l3_path_check.py` | Prueba `path.parquet` (familia T) contra `summaries.parquet` sobre un θ y un mes: resumen por columna, esqueleto, invariantes y regla de nulos en un CSV | `--theta 0.00098052 --month 2023-03` |
| `l3_fit_bridge_probe.py` | Sonda de la familia A (ITSC-397): compara `c_accel` y `c_jump_share` observados con 20 puentes brownianos por evento sobre un θ y un mes; da D de Kolmogorov-Smirnov y el veredicto `sigue\|retirada` | `--theta 0.00098052 --month 2023-03` |
| `l3_fit_check.py` | Prueba `fit.parquet` (familia A) contra `summaries.parquet` y `events.parquet` sobre un θ y un mes: resumen por columna, esqueleto, invariantes, regla de nulos y cifras informativas en un CSV | `--theta 0.00098052 --month 2023-03` |
| `l3_spectrum_probe.py` | Sonda doble de la familia F (ITSC-410, ITSC-416): energía por banda de retornos y de precios por fase contra sus nulos, Haar contra Fourier, ubicación en el tiempo de la energía por nivel de Haar y total, redundancia con A y T, fases bajo 16 ticks por θ y pico de ticks en vuelo desde L2; da D y ρ, la regla de la ubicación y el veredicto `sigue\|retirada` | `--theta 0.00098052 --month 2023-03` |
| `l3_spectrum_check.py` | Prueba `spectrum.parquet` (familia F) contra `summaries.parquet` y `events.parquet` sobre un θ y un mes: resumen por columna, esqueleto, invariantes, regla de nulos y presupuesto en un CSV | `--theta 0.00098052 --month 2023-03` |
| `l3_spectrum_xcheck.py` | Verifica los **valores** de `spectrum.parquet` (familia F) contra el oráculo (ITSC-422): lee L1, `events.parquet` y `spectrum.parquet` de un θ y un mes, recalcula las 30 columnas de cada fase con la aritmética del motor y compara con tolerancia 1e-9; cuenta las colas de Haar planas en `float64` y en `float32` | sin `args` (por defecto `--theta 0.00098052 --month 2023-03`) |
| `l3_version_audit.py` | Audita las versiones de las cuatro familias (ITSC-419): lee solo el pie de cada archivo de cada θ y mes con `events.parquet` en L2, anota `state_version` (y `budget_ticks` en `spectrum`) y dice si cada familia tiene una sola versión y si falta algún archivo; da `veredicto=ok\|mezcla\|faltantes` | sin `args` |
| `l3_frontier_probe.py` | Mide en la nube por qué la verificación de la frontera no escala con los lectores (ITSC-421): sobre 600 `(θ, mes)` repite la secuencia de `invalid_reason` por etapa con 1, 8 y 64 hilos y tres variantes (solo pie, cliente de GCS sin `GcsFileSystem`, los 64 lectores repartidos en 4 procesos); da CPU ÷ pared, pies por segundo y `veredicto=cpu\|gil\|espera\|mixto` | sin `args` |
| `l3_io_probe.py` | Mide si el tope de pyarrow contra GCS también frena las lecturas de datos y las escrituras (ITSC-425): baja una muestra fija de row groups de `consolidated.parquet` con 1, 2, 8 y 32 hilos (pyarrow compartido, pyarrow por hilo y cliente de Google) y sube objetos de 4 MiB con 1, 4 y 12 escritores (pyarrow y cliente de Google); da `lecturas`, `escrituras` y `candado` | sin `args`; el humano borra después el prefijo `io_probe/` (≈ 300 MiB) |
| `l3_phase_sizes.py` | Cuenta, por θ y por fase (`c` y `os`), cuántas fases alcanzan cada tamaño en ticks (ITSC-431): lee solo `c_ticks` y `os_ticks` de cada `summaries.parquet`, un row group a la vez, con lectores en paralelo; da `fases`, `ge_<N>`, `puntos` y `pares` | sin `args`; por tramos, `--from 2018-01 --to 2020-12` |
| `l3_complexity_probe.py` | Sonda de la familia X (ITSC-432): Hurst (DFA-1) y entropía de permutación de una ventana de cada fase contra el barajado y contra un sustituto que conserva el espectro (IAAFT), redundancia con las columnas de F, T y `c_ticks` y costo por punto; lee L1, `events`, `summaries`, `path` y `spectrum` sobre un θ y una lista de meses; da D, piso, ρ y el veredicto `sigue\|retirada` por medida | `--theta <θ> --months YYYY-MM,YYYY-MM` |
| `l3_tick_pairs.py` | Sonda previa de la familia J (ITSC-433): sobre los pares de ticks seguidos de L1 de una lista de meses cuenta cuántos comparten hora (misma `transact_time` y mismo milisegundo), arma la tabla de transición de lado por cambio de precio y da la fracción de escalera, la reversión y la autocorrelación del cambio de precio | `--months YYYY-MM,YYYY-MM` |
| `l3_overshoot_census.py` | Censo del recorrido del overshoot en veces umbral, `osv` (ITSC-443): lee solo `events.parquet` de L2 y cuenta, por θ, semana, mes y dirección, los eventos por tramo de `osv` y los que cubren el costo y la comisión; escribe tres tablas y una ficha en `analysis/` de viz | `--cost 0.00200200 --fee 0.00100000` |
| `l2_exit_entry_census.py` | Censo de salir o entrar al final del overshoot según lo que se conoce en la confirmación (ITSC-445): lee solo `events.parquet` de L2, agrupa los eventos por `excess`, `c_span` y `prev_osv` y guarda, por grupo, las sumas de los resultados de salir (`ga`, `follow`, `a_k`) y de entrar (`b1`, `b2`, `b_k`); escribe dos tablas y una ficha en `analysis/` de viz | `--min-theta 0.002`; por tramos, añade `--from 2018-01 --to 2020-12` |
| `l3_event_table.py` | Tabla ancha de eventos (ITSC-454): une por posición `events.parquet` de L2 y `summaries`, `path`, `fit` y `spectrum` de L3 de cada `(θ, mes)` y escribe una fila por evento con las 82 columnas, por θ y año; solo une y copia, no calcula ni convierte; deja las tablas, `files.parquet` y una ficha en `analysis/` de viz | `--min-theta 0.0109 --from 2017-08 --to 2026-10` |

El apply del stack `ops` publica todos estos scripts en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/`.

### `l3_check_month.py`

Cierra el criterio 7 de [TRD-L3 §13](../TRD/l3.md#13-criterios-de-aceptación) sobre
un mes real. Para cada θ recorre con `dc_frames` las tramas de cada evento
cerrado del mes y las agrega con NumPy (conteos, cantidad por lado según
`is_buyer_maker`, precio máximo y mínimo, duración, `confirm_instant_*` y VWAP
con la suma en entero de Python y redondeo half-even a 10⁻⁸). Compara por
`(theta, confirm_agg_trade_id)` con el `summaries.parquet` de la misma partición:
mismas filas, mismo orden, mismos valores en las 17 columnas de datos. **No
importa `l3_dc_descriptors`**: la agregación es propia, porque importar la capa
cambiaría `uv.lock` y subiría los `VERSION` de todas.

| `args` | Efecto |
| --- | --- |
| `--month 2026-09` | Los θ del catálogo `manifest/l2/thetas.yaml` |
| `--month 2023-03 --thetas 0.00010000,0.00011352` | Solo esos θ (para partir una corrida) |
| `--month 2026-09 --thetas all` | Los θ que tienen `summaries.parquet` del mes |
| `--l1-root`, `--l2-root`, `--l3-root`, `--catalog` | Otras raíces, también locales |
| `--max-diffs 100` | Cuántas diferencias imprime por θ (las cuentas las cuentan todas) |

Salida: una línea `DIFERENCIA θ=… confirm_agg_trade_id=… columna=… oráculo=… L3=…`
por diferencia, la tabla por θ (filas comparadas, diferencias, segundos) y la
última línea `check mes: mes=… thetas=… filas=… diferencias=… pared_s=…
veredicto=ok|diferencias|fallo`. La tabla queda también en `results/` como
`l3_check_month_<mes>_<fecha>.csv`. Códigos: **0** sin diferencias, **1** con
diferencias (o si el lector falla), **2** por uso. Una diferencia **nunca se
tolera**: es un defecto del núcleo o del lector; abre una card de bug con la
línea, y no relances el backfill esperando que desaparezca.

**Cuánto tarda (medido, ITSC-336, 2026-10-16).** El job `ops-script` tiene
3 600 s y `max_retries = 0`: un timeout cuesta una corrida. El script lee L1 una
vez para todos los θ. Los segundos por θ de la tabla son su cómputo; la lectura
compartida no se reparte.

| Mes | θ | Filas | Pared | Run |
| --- | --- | --- | --- | --- |
| 2026-09 | los 50 | 774 210 | 302,1 s | [38857887813](https://github.com/byroncz/intrinsica/actions/runs/38857887813) |
| 2023-03, parte A | los 5 menores (`0.00010000` a `0.00016608`) | 14 454 943 | 1 688,4 s | [38858924852](https://github.com/byroncz/intrinsica/actions/runs/38858924852) |
| 2023-03, parte B | los otros 45 (`0.00018854` a `0.05000000`) | 5 116 218 | 2 051,4 s | [38858999447](https://github.com/byroncz/intrinsica/actions/runs/38858999447) |

Cero diferencias en los tres. Las dos partes de 2023-03 suman 19 571 161 filas
(todos los eventos del mes, [TRD-L3 §10.3](../TRD/l3.md#103-sonda-del-lector-de-tramas--umbrales-de-aceptación-se-escriben-antes-de-medir))
y 3 739,8 s de pared, pero cada parte paga la lectura completa de L1 y L2. Con el
cómputo por θ de sus tablas (1 082,5 s y 1 740,7 s) y una sola lectura (310,7 s a
605,9 s, según la corrida), una corrida única habría tardado **≈ 3 130 a 3 430 s**.
Es una estimación: no se intentó. Queda demasiado cerca de los 3 600 s del job para
arriesgarla con `max_retries = 0`. De ahí la regla:

- **2026-09 (y cualquier mes de ≈ 1 M de eventos o menos) va en una sola
  corrida.**
- **2023-03 y los meses de su tamaño se verifican en dos corridas por
  `--thetas`, con los 5 θ menores aparte.** Es prudencia, no un límite medido:
  una corrida única habría quedado a ≈ 170 s del timeout. Los 5 θ menores son el 74 % de las filas y el 45 %
  de la pared; los otros 45 pagan, además de sus eventos, por cada tick que leen.

Para partir, toma del catálogo (`manifest/l2/thetas.yaml`) los θ en orden
ascendente: los cinco primeros, de `0.00010000` a `0.00016608`, van en `--thetas`
de la parte A, separados por coma, y los otros 45 en la B. La tabla por θ de cada corrida queda en `results/<ejecución>/`.

**Dónde está el costo.** Los θ pequeños pagan por evento: ≈ 0,12 a 0,14 ms por
evento (308 s para 4,5 M de filas en 2023-03). Los θ grandes tienen decenas de
filas y pagan por tick: 6 a 10 s cada uno en 2026-09 y 60 a 75 s en 2023-03.
Para un mes nuevo, extrapola de 2026-09 con la relación de ticks (7,3 × a
2023-03) y de eventos (25 ×), y parte la corrida si la suma pasa de ≈ 3 000 s.

### `l3_compare_runs.py`

Prueba que dos corridas de L3 produjeron lo mismo **sin releer los Parquet**: compara, por
`(θ, mes)`, el `content_hash` y las `rows` del hallazgo `summaries_summary` de una corrida
**base** con los de una **nueva**. Mismo `content_hash` es mismo contenido lógico
([RNF-L3-03](../TRD/l3.md)), así que 5 500 pares iguales (110 meses × 50 θ) son la prueba de
que el núcleo nuevo no cambió ningún archivo. La referencia es la corrida de ITSC-335, que
sigue en `dq-findings/l3/` aunque `force` reescriba L3: comparar es leer dos conjuntos de
hallazgos.

| `args` | Efecto |
| --- | --- |
| `--base-dates A:B --new-dates C:` | Cada lado por su `detected_date=` (UTC): `A`, `A:B`, `A:` o `:B`; los dos extremos entran |
| `--base-run <run_id> --new-run <run_id>` | Cada lado por `run_id` (repetible); se combina con las fechas. Solo con `run_id` lee **todos** los días del lago: usa fechas |
| `--from 2017-08 --to 2026-09` | Solo esos meses, en los dos lados |
| `--timing` | Resume los `unit_timing` de la corrida nueva (abajo) |
| `--baseline-vcpu-s 165000` | Con `--timing`: contra cuántos vCPU-s se compara |
| `--dq-root`, `--provider`, `--market`, `--asset`, `--max-diffs 100` | Otra raíz (también local), otra serie, cuántas diferencias imprime |

Un backfill se lanza por rangos y cada ejecución tiene su `run_id`, por eso el lado se elige
por fechas. El día es el UTC de `detected_at`: una ejecución que cruza la medianoche UTC deja
hallazgos en dos carpetas, y el rango debe incluir ambas. Si un `(θ, mes)` aparece en varias
corridas de un lado, vale la última por `detected_at`; si esas corridas discrepan entre sí, el
par sale `INCONSISTENTE` (una diferencia más): acota el lado con fechas o `run_id` hasta que
solo quede la corrida que quieres comparar.

Salida: una línea por diferencia (`DIFERENCIA θ=… 2021-01: content_hash base=… nueva=…`,
`SOLO EN BASE`, `SOLO EN NUEVA`, `INCONSISTENTE`) y, al final, `compare runs: pares=… coinciden=…
difieren=… solo_base=… solo_nueva=… inconsistentes=… veredicto=ok|diferencias`. Códigos: **0**
si todo coincide, **1** si hay una sola diferencia, un lado sin hallazgos o el lago no se
lee, **2** por uso. Una diferencia **nunca se tolera**: bloquea la épica hasta explicarla, y
no se relanza el backfill esperando que desaparezca.

Con `--timing` imprime después, de la corrida nueva y con el `unit_timing` más reciente de
cada mes: la tabla por mes (`wall_s`, `cpu_utilization`, `rss_peak_mib`, `engine_busy`,
`cores`), `cpu_utilization` p10, p50 y mínimo con el mes del mínimo, los meses bajo 0,80, la
suma de `wall_s`, los vCPU-s (`Σ wall_s × cores`, contra `--baseline-vcpu-s`), el
`rss_peak_mib` máximo y el `engine_busy` p50. La tabla queda en `results/` como
`l3_compare_runs_timing_<fecha>.csv`. Es informativo: no cambia el código de salida. Los
vCPU-s son el cómputo de las unidades; lo facturable es la pared de la ejecución, que incluye
el arranque (`gcloud run jobs executions describe`).

**Validar el núcleo nuevo (ITSC-364).** Todo lo dispara el humano; los agentes no lanzan
jobs:

1. Con el stack `l3` aplicado con la imagen vigente, *Actions → Run job*: `job` =
   `l3-backfill`, `from` = `2017-08`, `to` vacío y `force` marcado. Rehace los 110 meses
   (`force` exige `from`, y con `to` vacío llega al último mes con consolidado). Con la pared
   nueva (a 2 vCPU se midieron 183,7 s el mes más pesado, 2022-11, y 6 638 s el job; ITSC-378) cabe en una sola ejecución
   y bajo las 6 h de Actions. Anota la fecha UTC de inicio y de fin.

   **Con la imagen 0.16.0 (ITSC-372) basta con los valores por defecto.** La corrida de
   2017-08 a 2018-01 con ellos terminó (run 39886368319). El `--update-env-vars` con el asignador
   de T5 (`MALLOC_MMAP_THRESHOLD_=16384`, `MALLOC_TRIM_THRESHOLD_=131072`) fue el rodeo de ITSC-364
   cuando la imagen anterior moría por memoria, y ya no hace falta. El backfill completo con los
   valores por defecto y 2 vCPU ya se corrió (ITSC-378, 6 638 s; ver «Timeouts» arriba).
2. Lanza `ops-script` (el apply del stack `ops` publica el script; verifica con `gcloud storage ls
   gs://<proyecto>-ops/scripts/l3_compare_runs.py`),
   con las fechas de ITSC-335 como base y las del paso 1 como nueva:

   ```
   --base-dates <primer día de ITSC-335>:<último día> --new-dates <día del paso 1>: --timing --baseline-vcpu-s 165000
   ```

   El `--new-dates` queda abierto por el final para cubrir la medianoche UTC; si ya hubo
   otras corridas después, ciérralo con el último día del backfill.
3. Pega la última línea de la comparación (debe ser `pares=5500 coinciden=5500 …
   veredicto=ok`) y las líneas de `--timing` como comentario de ITSC-364. Con eso se
   escriben [TRD-L3 §10.2](../TRD/l3.md#102-dimensionamiento--hipótesis-de-partida-y-primera-medición)
   y la decisión «Núcleo de L3 al 95 %».

**Resultado de ITSC-364 (ejecución `ops-script-pc4wp`, run de Actions 39877759318,
2026-10-23 00:23 UTC; backfill `l3-backfill-jgfrj`, base ITSC-335):**
`--base-dates 2026-10-14:2026-10-15 --new-dates 2026-10-22 --timing --baseline-vcpu-s 165000`.

```
compare runs: pares=5500 coinciden=5500 difieren=0 solo_base=0 solo_nueva=0 inconsistentes=0 veredicto=ok
cpu_utilization: p10=0.312 p50=0.510 mínimo=0.116 (2017-08); meses bajo 0.80: 110
wall_s: suma=4828 p50=37.9 máximo=141.4 (2022-11)
vCPU-s (Σ wall_s × cores): 18992 contra 165000 (11.5 %)
rss_peak_mib: máximo=3545.3 (2017-12). engine_busy: p50=0.525
```

La equivalencia se cumple; las metas de utilización (p50 ≥ 0,90, ningún mes bajo 0,80) no, y
siguen en [TRD-L3 §14, ítem 10](../TRD/l3.md#14-ítems-abiertos-y-a-validar). Esa corrida
usó el asignador de T5 (`MALLOC_MMAP_THRESHOLD_=16384` y `MALLOC_TRIM_THRESHOLD_=131072`)
porque la imagen con sus valores por defecto murió por memoria en el quinto mes (ITSC-371,
ITSC-372).

### `l3_derived_check.py`

Prueba la vista `derived` (familia D, [`derived.sql`](../../shared/dc_views/src/dc_views/derived.sql);
contrato en [data-contracts](../data-contracts.md#vista-derived)) sobre **un θ y un mes** reales
(ITSC-386). Abre el `summaries.parquet` de L3 y el `events.parquet` de L2 de esa partición por su
ruta completa, los registra en DuckDB como datasets de PyArrow, ejecuta `derived.sql` y cuenta
todo con consultas de agregación: ninguna fila pasa por Python. **No importa `dc_views`**: la
imagen de `ops_tools` no lo trae e importarlo cambiaría `uv.lock`; por eso el `.sql` se sube
aparte y `derived_version` sale de su primera línea (`-- derived_version: X.Y.Z`).

Hacen falta **dos** archivos en `scripts/` (el `.sql` es de lectura, como el script). El apply del
stack `ops` publica los dos; verifica con `gcloud storage ls gs://<proyecto>-ops/scripts/`.
Si cambias `derived.sql`, el siguiente apply de `ops` lo actualiza (un cambio en esa ruta dispara el
Deploy): la sonda usa la copia de `scripts/`, no la del repo.

| `args` | Efecto |
| --- | --- |
| `--theta 0.00098052 --month 2026-09` | Obligatorios: un θ (8 decimales como máximo) y un mes `YYYY-MM` |
| `--summaries-root`, `--events-root` | Otras raíces, también locales (por defecto `<proyecto>-dc-descriptors/l3` y `<proyecto>-dc-events/l2`) |
| `--sql gs://<proyecto>-ops/scripts/derived.sql` | Otra copia de la vista, local o `gs://` (por defecto, la de `scripts/` bajo `ops-script` y la del repo en local) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**El CSV** (`l3_derived_check_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,columna,filas,nulos,min,mediana,max,verdaderas,violaciones` y una fila por cosa medida:

- `doble`: las 16 columnas `DOUBLE` de D, con `filas`, `nulos`, `min`, `mediana` y `max`.
- `bandera`: `atomic_sweep`, `empty_overshoot` y `provider_gap`, con `filas` y `verdaderas`.
- `invariante`: una fila por invariante con sus `violaciones` (0 es lo esperado): filas de la
  vista = filas de `summaries`; unión 1:1 por `(theta, confirm_agg_trade_id)` (sin huérfanas ni
  claves repetidas); `|c_flow_imbalance| ≤ 1`; `|os_flow_imbalance| ≤ 1`; `c_range ≥ 0`;
  `c_instant_bias ≥ 0` (tolerancia 1e-9 por el redondeo de `DOUBLE`); la cota de confirmación;
  `atomic_sweep` ⇔ `c_duration = 0` ⇔ `c_tick_rate` nulo; `empty_overshoot` ⇔ todos los `os_*`
  de D nulos; banderas sin nulos; columnas «nunca nulas» sin nulos; sin `±inf` ni `NaN`.

La **cota de confirmación** se calcula sobre `summaries` unido a `events`, porque D no trae
`c_price_max` ni `c_price_min`: en un upturn `(c_price_max − reference_price) / reference_price ≥ θ`
y en un downturn `(reference_price − c_price_min) / reference_price ≥ θ`. **`c_range ≥ θ` no es
invariante**: el tick de referencia no pertenece a la fase
([TRD-L3 §6.1 (ADR-L3-01)](../TRD/l3.md#61-adr-l3-01--pertenencia-de-un-tick-a-una-fase-por-agg_trade_id-no-por-tiempo-ni-por-posición), consecuencia 3), así que
`c_price_min` puede quedar por encima de `p_R` en un upturn y `c_range` por debajo de θ en esa
distancia.

**Última línea:** `derived check: mes=… theta=… derived_version=… filas=… atomic_sweep=…
empty_overshoot=… provider_gap=… violaciones=… pared_s=… veredicto=ok|violaciones|fallo`. Los
tres conteos son las banderas verdaderas; `violaciones` suma todos los invariantes. Con
`veredicto=fallo` (falta un archivo, el `.sql` no se lee o DuckDB falla) los conteos salen `-`.

**Códigos:** **0** sin violaciones; **1** con violaciones, sin alguno de los dos archivos, si el
`.sql` no se lee o si DuckDB falla; **2** por uso (`--theta` o `--month` ausentes o inválidos, sin
raíces ni `OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Si el CSV no se puede
escribir, la sonda sale con **0** (si no hay violaciones) y lo avisa en el log con
`no se guardó la tabla en …`. Una violación **nunca se
tolera**: es un defecto de `derived.sql` o del dato de entrada; abre una card de bug con la línea.

**Cómo correrla.** *Actions → Run job*: `job` = `ops-script`, `script` = `l3_derived_check.py`,
`args` = `--theta <θ> --month <mes>`. Un θ y un mes por corrida: la memoria es O(partición) (las
medianas retienen los valores de las 16 columnas). Para el primer mes real elige un θ con
decenas de miles de filas, no el más fino.

**Corrida real (ITSC-386, 2026-10-29).**

| Mes | θ | Filas | `atomic_sweep` | `empty_overshoot` | `provider_gap` | Violaciones | Pared | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2023-03 | `0.00098052` | 36 239 | 1 872 | 2 706 | 0 | 0 | 2,2 s | [40804620149](https://github.com/byroncz/intrinsica/actions/runs/40804620149) |

### `l3_gap_probe.py`

Mide los **huecos entre ticks consecutivos de L1** de un mes (ITSC-392): la diferencia entre
`transact_time` contiguos del `consolidated.parquet`, con el hueco entre el último tick de un row
group y el primero del siguiente. Con los resúmenes de varios meses el arquitecto fija `silence_us`,
el umbral de silencio de la familia T: separa «mercado en silencio» de «proveedor caído». Mide
**ticks, no eventos**: el hueco del proveedor de 2018-02 sale como el máximo de ese mes. La corrida
real lo midió en 33,5 h y lo cierra un tick del 2018-02-09 10:00 UTC (tabla de «Corrida real»).
**No importa ninguna capa** (una importación cambiaría `uv.lock`) y abre el archivo por su
ruta completa, por la [trampa del 403](#la-trampa-del-403-por-prefijo).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_gap_probe.py`.

| `args` | Efecto |
| --- | --- |
| `--month 2018-02` | Obligatorio: el mes `YYYY-MM` |
| `--landing-root` | Otra raíz de L1, también local con la misma disposición hive (por defecto `gs://<proyecto>-landing/l1`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Memoria.** Lee un row group a la vez y solo `transact_time`; el último tiempo de cada grupo se
conserva para medir el hueco con el primero del siguiente. Los huecos de hasta 1 s van a un
histograma exacto de una cuenta por µs (10⁶ + 1 enteros, 8 MB) y los mayores se guardan uno a uno.
El pico es O(row group): no crece con los ticks del mes. Al final lee `agg_trade_id` de **un** row
group, el del tick que cierra el hueco máximo. Sobre un mes sintético de 6 M ticks en 8 row groups
tarda 0,1 s y el RSS sube 54 MB.

**Cuantil.** Rango más cercano: con N huecos, el cuantil q es el que ocupa el lugar ⌈N·q⌉ al
ordenarlos. Es exacto y siempre es un hueco que ocurrió, nunca una interpolación.

**El CSV** (`l3_gap_probe_<mes>.csv`, en `results/<ejecución>/`) tiene el encabezado
`medida,valor,legible,agg_trade_id,transact_time` y una fila por medida, en este orden:

- `ticks` y `huecos` (`ticks − 1`).
- `p50_us`, `p90_us`, `p99_us`, `p999_us`, `p9999_us` y `max_us`: `valor` en µs y `legible` en
  segundos, minutos u horas. `max_us` trae además el `agg_trade_id` y el `transact_time` (µs) del
  tick que **cierra** el hueco máximo; si el máximo se repite, el primero.
- `ge_1s`, `ge_10s`, `ge_60s` y `ge_600s`: cuántos huecos son ≥ 1 s, ≥ 10 s, ≥ 60 s y ≥ 600 s.

**Última línea:** `gap probe: mes=… ticks=… p50_us=… p90_us=… p99_us=… p999_us=… p9999_us=…
max_us=… ge_1s=… ge_10s=… ge_60s=… ge_600s=… pared_s=… veredicto=ok|fallo`. Con
`veredicto=fallo` las medidas salen `-`; un mes de un solo tick sale `ok` con los cuantiles y el
máximo en `-`.

**Códigos:** **0** si midió; **1** sin `consolidated.parquet` del mes, si la lectura falla o si
`transact_time` decrece; **2** por uso (`--month` ausente o inválido, sin `--landing-root` ni
`OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Si el CSV no se puede escribir, sale con
**0** y lo avisa en el log con `no se guardó la tabla en …`. Solo lee; lo único que escribe es el CSV.

**Cómo correrla.** *Actions → Run job*: `job` = `ops-script`, `script` = `l3_gap_probe.py`,
`args` = `--month <mes>`. Un mes por corrida. Las corridas las lanza y aprueba el humano; pega las
tres últimas líneas en ITSC-392.

**Corrida real (ITSC-392), 2026-10-29.** Las cifras son las de la última línea de cada corrida;
las de 2026-08 vienen del CSV, porque su salida llegó a Cloud Logging después del paso de logs del
run. Antes de 2025, L1 viene de milisegundos convertidos a µs: los huecos de 2018-02 y 2023-03 son
múltiplos de 1 000 µs y el p50 de 2023-03 sale en 0 por los ticks del mismo ms. Con estas cifras
`silence_us` quedó en 10 000 000 (10 s), escrito en la Épica ITSC-391.

| Mes | Ticks | p50 | p99 | p99,99 | Máximo | ≥ 1 s | ≥ 10 s | ≥ 60 s | ≥ 600 s | Pared | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018-02 | 9 811 197 | 36 ms | 2,482 s | 9,708 s | 33,5 h | 550 420 | 830 | 3 | 3 | 3,0 s | [40869457621](https://github.com/byroncz/intrinsica/actions/runs/40869457621) |
| 2023-03 | 190 227 841 | 0 | 234 ms | 1,593 s | 2,5 h | 89 008 | 1 | 1 | 1 | 38,1 s | [40869510256](https://github.com/byroncz/intrinsica/actions/runs/40869510256) |
| 2026-08 | 23 939 440 | 68 µs | 1,62 s | 5,489 s | 13,5 s | 631 803 | 22 | 0 | 0 | pendiente | [40869570000](https://github.com/byroncz/intrinsica/actions/runs/40869570000) |

### `l3_path_check.py`

Prueba `path.parquet` (familia T, [contrato](../data-contracts.md#esquema-de-pathparquet); [TRD-L3 §7.2.1](../TRD/l3.md#721-salida--pathparquet-familia-t))
sobre **un θ y un mes** reales (ITSC-395). Abre el `path.parquet` y el `summaries.parquet` de L3 de
esa partición por su ruta completa, los registra en DuckDB como datasets de PyArrow y cuenta todo
con consultas de agregación: ninguna fila pasa por Python. `state_version` y `silence_us` salen de
los metadatos de `path.parquet`, leídos con PyArrow. **No importa ninguna capa** (una importación
cambiaría `uv.lock`). A diferencia de `l3_derived_check.py`, no necesita un `.sql` ni `events.parquet`
de L2: todo lo que cruza sale de `summaries.parquet`.

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_path_check.py`.

| `args` | Efecto |
| --- | --- |
| `--theta 0.00098052 --month 2023-03` | Obligatorios: un θ (8 decimales como máximo) y un mes `YYYY-MM` |
| `--summaries-root` | Otra raíz de L3, también local, donde viven los dos archivos (por defecto `gs://<proyecto>-dc-descriptors/l3`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**El CSV** (`l3_path_check_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,columna,filas,nulos,min,mediana,max,violaciones` y una fila por cosa medida:

- `columna`: las 13 columnas de datos de T (T-01 a T-13), con `filas`, `nulos`, `min`, `mediana` y `max`.
- `invariante`: una fila por invariante con sus `violaciones` (0 es lo esperado). Los límites con
  tolerancia 1e-9 por el redondeo de `DOUBLE`:
  - **Esqueleto:** filas de `path` = filas de `summaries`; unión 1:1 por `(theta, confirm_agg_trade_id)`
    (sin huérfanas ni claves repetidas); mismos row groups y filas por row group según los pies de
    los dos archivos.
  - **Rangos:** `c_realized_var ≥ 0` y `os_realized_var ≥ 0`; `c_tortuosity ≥ 1` y `os_tortuosity ≥ 1`;
    `|c_sign_autocorr| ≤ 1` y `|os_sign_autocorr| ≤ 1`; `0 ≤ c_max_gap ≤ c_duration` y
    `0 ≤ os_max_gap ≤ os_duration` (las duraciones de `summaries`); `0 ≤ *_idle_fraction ≤ 1`;
    `c_idle_fraction = 0` donde `silence_us > c_duration`; `0 ≤ c_t25 ≤ c_t50 ≤ c_t75 ≤ 1`.
  - **Regla de nulos**, una invariante `nulos_<columna>` por cada una de las 13: cuenta las filas
    donde la columna es nula y la regla dice que no, o al revés. `os_realized_var` y `os_max_gap` ⇔
    `os_ticks = 0`; `c_sign_autocorr` ⇔ `c_ticks < 2` **o todos los ticks del mismo lado**
    (`c_quantity_buy = 0` o `c_quantity_sell = 0`), y `os_sign_autocorr` igual con `os_*`;
    `c_idle_fraction` y `c_t25` a `c_t75` ⇔ `c_duration = 0`; `os_idle_fraction` ⇔ `os_ticks = 0` o
    `os_duration = 0`; `c_realized_var`, `c_tortuosity` y `c_max_gap` nunca nulas.
  - **`doubles_finitos`:** ni `±inf` ni `NaN` en las once columnas `DOUBLE`.

Dos precisiones sobre la regla de nulos, ambas del contrato:

- **`*_sign_autocorr`.** La nulidad no es solo `ticks < 2`: con dos o más ticks todos del mismo lado la
  varianza de los lados es 0 y el contrato la deja nula ([TRD-L3 §7.2.1](../TRD/l3.md#721-salida--pathparquet-familia-t)).
  Un mismo lado se lee de `summaries` como una cantidad de compra o de venta igual a 0 (todo tick tiene
  cantidad positiva).
- **`os_tortuosity`.** Es nula con `os_ticks = 0` y también con `p_E = p_C`, pero `summaries` no trae
  `confirm_price` ni `extreme_price` y la sonda no lee L2. Comprueba lo que sí ve: una no nula con
  `os_ticks = 0` es violación, y una nula con `os_ticks > 0` solo es válida si el extremo del
  overshoot toca el de la confirmación (`os_price_max = c_price_max` u `os_price_min = c_price_min`,
  necesario para `p_E = p_C`). Es una comprobación laxa a propósito, sin falsos positivos: un `inf` o
  `NaN` donde `p_E = p_C` lo atrapa `doubles_finitos`.

**Última línea:** `path check: mes=… theta=… state_version=… silence_us=… filas=… violaciones=…
pared_s=… veredicto=ok|violaciones|fallo`. `violaciones` suma todas las invariantes. Con
`veredicto=fallo` (falta un archivo, no se lee un pie, `path.parquet` no trae `silence_us` o DuckDB
falla) lo que no se pudo medir sale `-`.

**Códigos:** **0** sin violaciones; **1** con violaciones, sin alguno de los dos archivos, si un pie
no se lee o si DuckDB falla; **2** por uso (`--theta` o `--month` ausentes o inválidos, sin
`--summaries-root` ni `OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Si el CSV no se puede
escribir, la sonda sale con **0** (si no hay violaciones) y lo avisa en el log con
`no se guardó la tabla en …`. Una violación **nunca se tolera**: es un defecto del motor de T o del
dato de entrada; abre una card de bug con la línea.

**Memoria.** Un θ y un mes por corrida: el pico es O(partición), porque las medianas retienen los
valores de las 13 columnas. Para el primer mes real elige un θ con decenas de miles de filas, no el
más fino.

**Cómo correrla.** Necesita `path.parquet` del θ y el mes, o sea el backfill de T de ITSC-394.
*Actions → Run job*: `job` = `ops-script`, `script` =
`gs://<proyecto>-ops/scripts/l3_path_check.py` (la URI completa: `run-job-tasks.sh` rechaza otra
cosa con código 2), `args` = `--theta <θ> --month <mes>`. Las corridas las lanza y aprueba el humano; pega la última
línea en ITSC-395.

**Corrida real (ITSC-395, 2026-10-30).** Las 29 invariantes dieron 0 violaciones; las 36 239 filas
coinciden con las de `summaries.parquet` del mismo θ y mes (`l3_derived_check.py`, ITSC-386). El CSV
quedó en `results/ops-script-pd47c/l3_path_check_2023-03_0.00098052.csv`.

| Mes | θ | `state_version` | `silence_us` | Filas | Violaciones | Pared | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023-03 | `0.00098052` | 1.0.0 | 10 000 000 | 36 239 | 0 | 2,4 s | [41052835807](https://github.com/byroncz/intrinsica/actions/runs/41052835807) |

### `l3_fit_bridge_probe.py`

Decide si la familia A (Forma, Épica ITSC-397) vale la pena construirla (ITSC-398). Sobre **un θ y un
mes** reales calcula, de cada evento, `c_accel` y `c_jump_share` observados y los compara con los mismos
registros sobre 20 puentes brownianos simulados por evento. Si `c_accel` observado se distribuye igual
que el de un puente, la forma de la trayectoria no dice nada que `c_realized_var` y el tiempo no digan, y
la familia se retira. **No importa ninguna capa** (una importación cambiaría `uv.lock`).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_fit_bridge_probe.py`.

| `args` | Efecto |
| --- | --- |
| `--theta 0.00098052 --month 2023-03` | Obligatorios: un θ (8 decimales como máximo) y un mes `YYYY-MM` |
| `--l1-root`, `--l2-root`, `--l3-root` | Otras raíces, también locales (por defecto `gs://<proyecto>-landing/l1`, `-dc-events/l2` y `-dc-descriptors/l3`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--bridges 20` | Puentes por evento |
| `--seed` | Semilla del generador de NumPy (por defecto la fija del script, `397398`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Qué mide.** En la fase de confirmación `(R, C]` de cada evento, con `τ = (t − t_R) / (t_C − t_R)` y
`y = (p − p_R) / (p_C − p_R)` (el ancla y el cierre salen de `events.parquet`):

- `c_accel`: coeficiente `a` del ajuste `y = a·τ² + b·τ` sin intercepto, por mínimos cuadrados. Positivo
  si el recorrido se concentra al final de la fase; cercano a 0 si es parejo.
- `c_jump_share`: `(p_C − p_prev) / (p_C − p_R)`, con `p_prev` el último tick con `t < confirm_time`.
  Cuánto del recorrido hace el último instante.
- **El puente**, por evento: `n = c_ticks` (`summaries.parquet`), `σ² = c_realized_var / n`
  (`path.parquet`) y `ℓ_k = ℓ_R + (ℓ_C − ℓ_R)·k/n + σ·(W_k − (k/n)·W_n)`, con `W` un paseo gaussiano
  estándar, en los **tiempos reales** de los ticks: así la comparación aísla la forma del precio de la
  del reloj. Mismo `--seed`, mismos archivos y mismos argumentos dan el mismo CSV, byte a byte.
- Un evento con `c_accel` nulo (menos de 2 ticks, todos en el mismo `t`, o `t_C = t_R`) queda fuera de
  las dos muestras y se cuenta en `excluidos`. También el que arranca en el mes anterior y no cabe
  entero en el L1 del mes (a lo sumo uno por mes y θ).

**D (cómo leerla).** Es la distancia de Kolmogorov-Smirnov: el mayor desfase vertical entre las
distribuciones acumuladas empíricas observada y simulada, `sup |F_obs − F_sim|`, de 0 (idénticas) a 1
(sin solapamiento). Es un tamaño del efecto, no un valor p: con decenas de miles de eventos, hasta una
diferencia irrelevante sería «significativa». El umbral se fijó **antes de medir** (decisión 1 de la
Épica): **`D_accel ≥ 0,10` → `veredicto=sigue`** (siguen las hijas 2 a 5); **`D_accel < 0,10` →
`retirada`** (la familia A no se construye). `D_jump` se reporta para interpretar, pero no decide.
Referencia de la prueba local: con trayectorias de forma `D_accel ≈ 0,92`; con puentes puros ≈ 0,03.

**El CSV** (`l3_fit_bridge_probe_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`registro,fuente,medida,valor`:

- Por cada `registro` (`c_accel`, `c_jump_share`) y `fuente` (`observado`, `simulado`): las medidas
  `p1`, `p5`, `p10`, `p25`, `p50`, `p75`, `p90`, `p95` y `p99` (rango más cercano: con N valores, el
  que ocupa el lugar ⌈N·q⌉ al ordenarlos) y `N` (observado: eventos medidos; simulado: puentes·N).
- Por cada `registro`, con `fuente=ambas`: `D`.
- Con `registro` y `fuente` vacíos: `excluidos`, `puentes` y `semilla`.

**Última línea:** `fit probe: mes=… theta=… eventos=… excluidos=… puentes=… semilla=… D_accel=…
D_jump=… pared_s=… veredicto=sigue|retirada|fallo`. `eventos` son los N de las muestras. Con
`veredicto=fallo` lo que no se pudo medir sale `-`.

**Códigos:** **0** si midió (con `sigue` o con `retirada`: ambos son resultados); **1** si falta alguno
de los cuatro archivos, la lectura falla, los archivos no cuadran entre sí (otro número de filas o de
ticks, otro `confirm_agg_trade_id`, eventos más allá de los ticks del mes) o no queda ningún evento
medible; **2** por uso (`--theta` o `--month` ausentes o inválidos, `--bridges` o `--seed` no enteros o
`--bridges` menor que 1, sin las tres raíces ni `OPS_RESULTS_URI`, `--out` `gs://` fuera de
`results/`). Si el CSV no se puede escribir, la sonda sale con **0** y lo avisa con
`no se guardó la tabla en …`. Solo lee; lo único que escribe es el CSV.

**Memoria.** Los ticks se leen un row group a la vez (`agg_trade_id`, `transact_time` y `price`) y los
tres archivos por evento en lotes de 32 768 filas; el estado del evento abierto son unos pocos KB. Lo
único que crece con el mes son los resultados, necesarios para que D y los cuantiles sean exactos:
≈ 336 B por evento con 20 puentes (≈ 12 MB para los 36 239 eventos de 2023-03).

**Cómo correrla.** Necesita `events.parquet` de L2 y `summaries.parquet` y `path.parquet` de L3 del θ y
el mes (backfill de T), más el `consolidated.parquet` del mes. *Actions → Run job*: `job` = `ops-script`,
`script` = `gs://<proyecto>-ops/scripts/l3_fit_bridge_probe.py` (la URI completa), `args` =
`--theta 0.00098052 --month 2023-03`. Las corridas las lanza y aprueba el humano; pega la última línea y
los cuantiles en ITSC-398. El veredicto lo escribe el arquitecto en la Épica ITSC-397, sección
«Veredicto de la sonda».

**Corrida real (ITSC-398, 2026-11-05).** `D_accel` = 0,278658, por encima del umbral de 0,10: la forma
de la trayectoria no es la de un puente, así que `veredicto=sigue`. El veredicto completo y su lectura
están en la Épica ITSC-397, sección «Veredicto de la sonda».

| Mes | θ | Eventos | Excluidos | `D_accel` | `D_jump` | Pared | Veredicto | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2023-03 | `0.00098052` | 34 207 | 2 032 | 0,278658 | 0,408690 | 120,9 s | sigue | [41951296143](https://github.com/byroncz/intrinsica/actions/runs/41951296143) |

### `l3_fit_check.py`

Prueba `fit.parquet` (familia A, [contrato](../data-contracts.md#esquema-de-fitparquet); [TRD-L3 §7.2.2](../TRD/l3.md#722-salida--fitparquet-familia-a))
sobre **un θ y un mes** reales (ITSC-401). Abre el `fit.parquet` y el `summaries.parquet` de L3 y el
`events.parquet` de L2 de esa partición por su ruta completa, los registra en DuckDB como datasets de
PyArrow y cuenta todo con consultas de agregación: ninguna fila pasa por Python. `state_version` sale de
los metadatos de `fit.parquet`, leídos con PyArrow. **No importa ninguna capa** (una importación
cambiaría `uv.lock`). Necesita `events.parquet` porque la regla de nulos de A depende del ancla y el
cierre de cada fase, que son datos de L2 (`reference_time`, `confirm_time`, `extreme_time` y los tres
precios).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_fit_check.py`.

| `args` | Efecto |
| --- | --- |
| `--theta 0.00098052 --month 2023-03` | Obligatorios: un θ (8 decimales como máximo) y un mes `YYYY-MM` |
| `--summaries-root` | Otra raíz de L3, también local, donde viven `fit.parquet` y `summaries.parquet` (por defecto `gs://<proyecto>-dc-descriptors/l3`) |
| `--l2-root` | Otra raíz de L2, también local, para `events.parquet` (por defecto `gs://<proyecto>-dc-events/l2`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**El CSV** (`l3_fit_check_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,columna,filas,nulos,min,mediana,max,q01,q05,q95,q99,violaciones,conteo,fraccion` y una fila por
cosa medida:

- `columna`: las 9 columnas de datos de A (A-01 a A-09), con `filas`, `nulos`, `min`, `mediana` y `max`;
  las tres `*_accel` traen además los cuantiles 1, 5, 95 y 99 %.
- `invariante`: una fila por invariante con sus `violaciones` (0 es lo esperado), con tolerancia 1e-9 por
  el redondeo de `DOUBLE`:
  - **Esqueleto:** filas de `fit` = filas de `summaries`; unión 1:1 por `(theta, confirm_agg_trade_id)`
    con `summaries` (`union_1a1`) y con `events` (`union_events_1a1`), sin huérfanas ni claves
    repetidas; mismos row groups y filas por row group según los pies de `fit` y `summaries`.
  - **Leyes de una fila** (decisión 7 de la Épica, corregida el 2026-11-06): `0 < c_jump_share ≤ 1`,
    `os_jump_share ≥ 0` y cuatro leyes de `ev_jump_share`, una invariante por caso
    (`ev_jump_share_caso_1` a `_4`), que `summaries` y `events` permiten decidir
    ([TRD-L3 §7.2.2](../TRD/l3.md#722-salida--fitparquet-familia-a)): (1) `os_ticks = 0`:
    `ev_jump_share = c_jump_share`; (2) `os_ticks > 0` y `os_duration > 0`: `0 ≤ ev_jump_share ≤ 1 + θ`;
    (3) `os_ticks > 0`, `os_duration = 0` y `extreme_time = confirm_time`: `0 < ev_jump_share ≤ 1 + θ`
    (imposible por ADR-L3-01, que pone el instante de confirmación entero en la fase `c`; queda como guarda);
    (4) `os_ticks > 0`, `os_duration = 0` y `extreme_time > confirm_time`: `ev_jump_share` entre
    `(p_E − confirm_instant_price_best)/(p_E − p_R)` y `(p_E − confirm_instant_price_worst)/(p_E − p_R)`
    (puede ser negativo). La primera versión de la sonda exigía `ev_jump_share ≥ 0` siempre; en 2023-03
    dio 240 violaciones, todas de esa ley, porque estaba mal derivada y no por un error del motor.
  - **Regla de nulos**, una invariante `nulos_<columna>` por cada `*_slope`, `*_accel` y `*_jump_share`:
    - `*_jump_share` es nula **exactamente** cuando `p_fin = p_0` de su fase (y, en `os`, con
      `os_ticks = 0`); nula donde no toca o no nula donde toca es violación.
    - `*_slope` es nula si la fase tiene menos de dos ticks (`c_ticks`, `os_ticks` o su suma) o si el
      cierre cae en el instante del ancla (`confirm_time = reference_time`, `extreme_time =
      confirm_time` o `extreme_time = reference_time`). Una `*_slope` **no nula** donde la regla manda
      nula es violación.
    - `*_accel`, además, si `p_fin = p_0`. Misma lectura.
  - **`doubles_finitos`:** ni `±inf` ni `NaN` en las nueve columnas.
- `informativo`: cifras que **no** suman a `violaciones`, porque la sonda no ve los ticks:
  - `mismo_t_{c,os,ev}_slope`: una `*_slope` nula con ticks suficientes y tiempos distintos. Es el caso
    «todos los ticks en el mismo `transact_time`»: no se puede decidir sin los ticks, así que se cuenta
    aparte. Su suma es el `mismo_t` de la última línea.
  - `accel_sin_explicar_{c,os,ev}_accel`: una `*_accel` nula con `*_slope` no nula, ticks suficientes,
    tiempos distintos y `p_fin ≠ p_0`. Lo explican un único `τ` positivo distinto o la singularidad
    numérica del sistema normal tras cuantizar (`det ≤ 0`), que `summaries` no permite predecir.
    Esperado: cerca de 0.
  - `ev_caso_{1_sin_overshoot,2_overshoot_con_duracion,3_overshoot_en_el_instante,4_instante_de_confirmacion}`:
    cuántos eventos caen en cada caso de las leyes de `ev_jump_share`. Los cuatro casos parten todas las
    filas, así que suman `filas`.
  - `abs_{c,os,ev}_accel_mayor_2`: filas con `|*_accel| > 2` y su `fraccion` sobre las no nulas.
    `|a| ≤ 2` **no es una ley**: el ajuste de dos parámetros sobre pocos ticks apiñados da cualquier
    coeficiente. Si la fracción cambia mucho entre meses, es una señal para mirar, no un fallo.

**Última línea:** `fit check: mes=… theta=… state_version=… filas=… violaciones=… mismo_t=… pared_s=…
veredicto=ok|violaciones|fallo`. `violaciones` suma todas las invariantes y ninguna cifra informativa.
Con `veredicto=fallo` (falta un archivo, no se lee un pie o DuckDB falla) lo que no se pudo medir sale `-`.

**Códigos:** **0** sin violaciones; **1** con violaciones, sin alguno de los tres archivos, si un pie no
se lee o si DuckDB falla; **2** por uso (`--theta` o `--month` ausentes o inválidos, sin las dos raíces ni
`OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Si el CSV no se puede escribir, la sonda sale
con **0** (si no hay violaciones) y lo avisa en el log con `no se guardó la tabla en …`. Una violación
**nunca se tolera**: es un defecto del motor de A o del dato de entrada; abre una card de bug con la
línea.

**Memoria.** Un θ y un mes por corrida: el pico es O(partición), porque las medianas y los cuantiles
retienen los valores de las 9 columnas.

**Cómo correrla.** Necesita `fit.parquet` del θ y el mes, o sea el backfill de A de ITSC-400.
*Actions → Run job*: `job` = `ops-script`, `script` = `gs://<proyecto>-ops/scripts/l3_fit_check.py` (la URI
completa: `run-job-tasks.sh` rechaza otra cosa con código 2), `args` = `--theta <θ> --month <mes>`. Las
corridas las lanza y aprueba el humano; pega la última línea en ITSC-401.

**Corrida real (ITSC-401).** La primera corrida (ley `ev_jump_share ≥ 0` siempre) dio 240 violaciones, las
240 de esa ley; las otras 16 invariantes dieron 0. El arquitecto corrigió la ley (cuatro casos) el
2026-11-06 y la sonda cambió con ella. La segunda corrida dio `violaciones=0`, con las 20 invariantes en 0.
Eventos por caso de `ev_jump_share`: 2 706 (caso 1), 32 278 (caso 2), 0 (caso 3) y 1 255 (caso 4). El caso 3
queda en 0 porque no puede darse (ADR-L3-01 pone el instante de confirmación entero en la fase `c`): es una
guarda, y un valor mayor que 0 sería un defecto del motor o de L2. Informativos de la segunda corrida:
`mismo_t` 1 083 / 595 / 513 (`c`, `os`, `ev`), `accel_sin_explicar` 159 / 0 / 116 y `|a| > 2` en
1 566 / 8 749 / 1 365 filas. El CSV quedó en `results/ops-script-x8xqb/l3_fit_check_2023-03_0.00098052.csv`.

| Corrida | Mes | θ | `state_version` | Filas | Violaciones | `mismo_t` | Pared | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (ley antigua) | 2023-03 | `0.00098052` | no pegada | 36 239 | 240 (`ev_jump_share_no_negativo`) | 2 191 | 4,3 s | [42147884536](https://github.com/byroncz/intrinsica/actions/runs/42147884536) |
| 2 (cuatro leyes) | 2023-03 | `0.00098052` | 1.0.0 | 36 239 | 0 | 2 191 | 4,1 s | [42242276494](https://github.com/byroncz/intrinsica/actions/runs/42242276494) |

### `l3_spectrum_probe.py`

Decide qué registros de la familia F (Frecuencia, Épica ITSC-410) valen la pena construir (ITSC-411). Sobre
**un θ y un mes** reales calcula, de cada fase de cada evento (`c` = `(R, C]` y `os` = `(C, E]`), cuánta
energía de la serie de ticks cae en cada una de 7 bandas de período, con dos candidatos (retornos y precios)
y con la descomposición de Haar, y la compara con sus nulos. Si la distribución observada se parece a la del
nulo, o repite lo que `c_accel` (A) o `c_t50` (T) ya dicen, el registro no se construye. Además estima, solo
con L2 y L3, el pico de ticks en vuelo de los 50 θ a la vez y la fracción de fases bajo 16 ticks por θ.
**No importa ninguna capa** (una importación cambiaría `uv.lock`).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_spectrum_probe.py`.

| `args` | Efecto |
| --- | --- |
| `--theta 0.00098052 --month 2023-03` | Obligatorios: un θ (8 decimales como máximo) y un mes `YYYY-MM` |
| `--l1-root`, `--l2-root`, `--l3-root` | Otras raíces, también locales (por defecto `gs://<proyecto>-landing/l1`, `-dc-events/l2` y `-dc-descriptors/l3`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--nulls 20` | Nulos por fase y evento (retornos barajados y puentes brownianos) |
| `--seed` | Semilla del generador de NumPy (por defecto la fija del script, `410411`) |
| `--inflight-months 2017-12,2021-01,2023-03` | Meses del pico de ticks en vuelo; vacío omite ese pase |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Qué mide.** Por fase, con `n` ticks y el ancla `p_0` (`p_R` en `c`, `p_C` en `os`, como T), en tiempo-tick
sin remuestrear:

- **Retornos:** `r_k = ln(p_k / p_{k−1})`, con el primer paso desde el ancla; los retornos cero se conservan.
  Nulo: los retornos de la fase barajados.
- **Precios:** `(p_k − recta_k) / p_0`, con la recta del ancla (índice 0) al último tick (índice `n`). Nulo:
  el puente browniano de ITSC-398 en los `n` ticks, con `σ² = c_realized_var / n` (`c`) o
  `os_realized_var / os_ticks` (`os`) de `path.parquet`, llevado a precios con la misma recta.
- **Espectro:** serie centrada, ventana de Hann periódica, `numpy.fft.rfft`, energía `|X_k|²` de los bins
  `k = 1..⌊n/2⌋` y fracción de la energía total por banda de período `n/k`: `[2, 4)`, `[4, 8)`, `[8, 16)`,
  `[16, 32)`, `[32, 64)`, `[64, 128)` y `128 o más` (bandas 1 a 7; suman 1). Ejemplo para entender la ventana:
  una senoide de período 8 con `n = 64` deja 5/6 en la banda 3 y 1/6 en la 2.
- **Haar** (decisión 2): sobre los últimos `2^⌊log₂ n⌋` retornos de la fase, centrados, energía por nivel
  `Σ d²` con la transformada ortonormal; los niveles 1 a 6 son las escalas 2 a 64 ticks y el séptimo junta de
  128 en adelante, alineados con las 7 bandas. Es la convención que la hija 2 escribe en el contrato.
- **Fases excluidas** (todas contadas): menos de 16 ticks; evento con `extreme_agg_trade_id −
  reference_agg_trade_id > 20 000 000` (sus dos fases); energía cero (todos los retornos iguales, o precios
  sobre su recta); y el evento que arranca en el mes anterior y no cabe en el L1 del mes. Una fase `os` con
  `os_ticks = 0` no existe y se cuenta aparte (`fases_vacias`).

**Cómo leer D y ρ.** `D` es la distancia de Kolmogorov-Smirnov, `sup |F_obs − F_sim|`, de 0 (idénticas) a 1
(sin solapamiento), de la fracción de energía en la banda más rápida (período 2 a 4, banda 1) y en la más
lenta (128 o más, banda 7). Es un tamaño del efecto, no un valor p. `ρ` es el coeficiente de Spearman entre
las fracciones, banda a banda: precios contra retornos, Haar contra Fourier de retornos y cada candidato
contra `c_accel` y `c_t50`; una columna constante da `nan`, que no cuenta como redundancia. Los umbrales se
fijaron **antes de medir** (decisión 1): **`veredicto=sigue`** si y solo si algún candidato tiene
`D_fast ≥ 0,10` o `D_slow ≥ 0,10` sobre `c` y su |ρ| máximo contra `c_accel` y `c_t50` no pasa de 0,9; si no,
`retirada`. Qué registros de F-01 a F-04 entran lo decide el arquitecto con las cifras, en la Épica ITSC-410
(«Veredicto de la sonda»). `f32_err` es el mayor |fracción en f32 − fracción en f64| sobre las fases del mes
(decisión 5: si cabe en `f32` el búfer de retornos es de 4 B por tick).

**Ubicación de la energía en el tiempo (ITSC-416).** F guarda cuánta energía hay por nivel de Haar y pierde
*dónde* ocurre. El mapa completo (un coeficiente por tick y nivel) pesa lo mismo que los ticks y no se guarda;
el candidato es un número por nivel y fase, el centro de masa de la energía. Sobre la misma serie de Haar (los
últimos `2^m` retornos, `m = ⌊log₂ n⌋`, centrados), el coeficiente de detalle `d_{j,i}` del nivel `j`
(`i = 0..N_j − 1`) está en el centro de su bloque dentro de la fase:

- `t_{j,i} = (n − 2^m + (i + 0,5)·2^j) / n`, en [0, 1] (0 es el comienzo de la fase y 1 el final);
- `loc_j = Σ t_{j,i}·d_{j,i}² / Σ d_{j,i}²`. El nivel 7 junta los niveles de escala 128 en adelante, cada
  coeficiente con su posición. Es nulo (y se cuenta en `nulos`) si el nivel tiene menos de 2 coeficientes o
  energía cero: con `n` entre 16 y 31 solo existen los niveles 1 a 3 con ubicación.
- `loc_total = Σ t_k·r_k² / Σ r_k²` con `t_k = (k − 0,5)/n` sobre los `n` retornos de la fase: dónde ocurrió la
  agitación sin separar por nivel. Es la línea base: si todos los niveles se mueven con ella, la ubicación por
  nivel no agrega nada.

Ejemplo para entender la posición: con `n = 10`, Haar mira los últimos 8 retornos y el nivel 1 tiene 4
coeficientes en `t = 0,3 / 0,5 / 0,7 / 0,9`: los dos primeros retornos no cuentan, y por eso la ubicación de
ruido iid sale cerca de `0,5 + (n − 2^m)/(2n)` y no de 0,5.

El nulo son los mismos retornos barajados de siempre (la sonda no pide números nuevos al generador: las cifras
del CSV de ITSC-411 no cambian con la misma semilla). `D` es la de Kolmogorov-Smirnov exacta entre observado y
simulado, sin los nulos, por nivel y fase y para `loc_total`; además la corrida calcula la `D` de las
**fracciones** de Haar por nivel, que la primera corrida no calculó.

**Redundancia nueva** (Spearman, fase c; `nan` no cuenta; el máximo de una matriz no cuenta la diagonal):
`loc_j` contra `loc_total`, contra `c_jump_share` y `c_accel` (`fit.parquet`) y contra `c_t50`; `loc_total`
contra esos tres; `loc_j` entre niveles (7 × 7). Y las que la primera corrida no midió (consecuencia 6 del
veredicto de ITSC-410): cada banda de Fourier de retornos y cada nivel de Haar contra `c_sign_autocorr` y
`c_realized_var` (`path.parquet`) y `c_ticks` (`summaries.parquet`), y las bandas de Fourier entre sí (7 × 7).

**Regla de la ubicación** (fijada antes de medir; no cambia el `veredicto`):

- la ubicación de un nivel **pasa** si su `D ≥ 0,10` en c y su |ρ| máximo contra `loc_total`, `c_jump_share`,
  `c_accel` y `c_t50` no pasa de 0,9;
- `loc_total` **pasa** si su `D ≥ 0,10` y su |ρ| máximo contra `c_jump_share`, `c_accel` y `c_t50` no pasa de
  0,9;
- un `nan` no pasa en `D` y no cuenta en ρ. `locs_pasan` es cuántos de los 7 niveles pasan.

Qué entra lo decide el arquitecto con las cifras, en la Épica ITSC-410 bajo el veredicto. Si la ubicación pasa,
entra al motor como columnas nuevas de `spectrum.parquet` en una card aparte, antes del backfill de F; si no,
queda documentado y F sigue con sus 28 columnas. (ITSC-417 lo hizo para la ubicación de la energía total,
`c_energy_loc` y `os_energy_loc`; la ubicación por nivel de Haar no entra.)

**El CSV** (`l3_spectrum_probe_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,candidato,fase,banda,fuente,medida,valor`:

- `cuantiles`: por `candidato` (`retornos`, `precios`, `haar`), `fase` (`c`, `os`), `banda` (1 a 7) y `fuente`
  (`observado`, `simulado`): `p1`, `p5`, `p10`, `p25`, `p50`, `p75`, `p90`, `p95`, `p99` (rango más cercano:
  con N valores, el que ocupa el lugar ⌈N·q⌉) y `N` (simulado: nulos·N). Los simulados se guardan en `float32`.
- `ubicacion`: por `candidato` (`ubicacion` con `banda` 1 a 7, y `ubicacion_total` con `banda` vacía), `fase` y
  `fuente` (`observado`, `simulado`): `p1` … `p99` de los valores no nulos, `N` (no nulos) y `nulos`.
- `D`: por `candidato` (`retornos`, `precios`) y `fase`, `D_fast` y `D_slow`; y, por `banda` (nivel 1 a 7) y
  `fase`, `D` de `haar` (fracciones por nivel) y de `ubicacion`, más `D` de `ubicacion_total`. Sin muestras
  no nulas, `D` es `nan`.
- `rho`: por par (`precios_retornos`, `haar_fourier`, `retornos_accel`, `retornos_t50`, `precios_accel`,
  `precios_t50`), `fase` y `banda`, más `max_abs_rho` por par. Los pares con A y T son solo de `c`. Pares de
  ITSC-416, solo de `c`: por nivel o banda, `loc_loctotal`, `loc_jump`, `loc_accel`, `loc_t50`,
  `retornos_sign`, `retornos_rvar`, `retornos_ticks`, `haar_sign`, `haar_rvar` y `haar_ticks`; de una sola
  cifra (`banda` vacía), `loctotal_jump`, `loctotal_accel` y `loctotal_t50`; y las matrices `loc_loc` y
  `retornos_retornos` (49 filas, `banda` = fila y `fuente` = `con=<columna>`).
- `regla`: `pasa` (0 o 1) por nivel de `ubicacion` y para `ubicacion_total`, y `locs_pasan`.
- `f32`: `f32_err`.
- `fases_lt16`: por θ del mes (en `fuente`, `theta=<θ>`), `eventos` y, por fase, `lt16` y `fraccion_lt16`; en
  `os` además `vacias`. Una fase `os` vacía cuenta como bajo 16 (decisión 4: sus columnas serían nulas igual).
- `ticks_en_vuelo`: por mes de `--inflight-months` (en `fuente`, `mes=<mes>`), `thetas` (cuántos θ entraron
  al pico ese mes), `inflight_peak_ticks` y su equivalente en bytes a 8 B y a 4 B por tick (`bytes_8B`,
  `bytes_4B`).
- `excluidos`: `fases_cortas`, `fases_vacias` y `energia_cero` por fase (y por candidato), más
  `eventos_sobre_presupuesto` y `evento_mes_anterior`. `muestras`: las N por fase. `config`: `nulls` y `semilla`.

**Pico de ticks en vuelo** (decisión 6; no lee L1). Con `R`, `C` y `E` de `events.parquet` de todos los θ que
tienen L2 en el mes, la fase abierta de un θ en el tick `x` es `c` si `R < x ≤ C` (cuenta `x − R`) y `os` si
`C < x ≤ E` (cuenta `x − C`); un evento sobre el presupuesto cuenta 0 porque no guarda retornos. El pico de
la suma sobre θ está siempre en un fin de fase, así que se recorre una mezcla ordenada de los archivos por
lotes (estado O(θ), memoria O(lote × θ)). Es una cota superior: los ids del proveedor tienen huecos. Con el
pico el arquitecto fija el tamaño del job de F (≤ 1 GiB: job de 4 GiB; entre 1 y 4 GiB: 8 GiB; más: plan B).

**Última línea:** `spectrum probe: mes=… theta=… eventos=… D_ret_fast=… D_ret_slow=… D_price_fast=…
D_price_slow=… rho_price_ret=… rho_haar_fourier=… rho_ret_accel=… rho_ret_t50=… rho_price_accel=…
rho_price_t50=… f32_err=… n_lt16=… inflight_peak_ticks=… D_haar_fast=… D_haar_slow=… D_loc_fast=…
D_loc_slow=… D_loc_total=… rho_loc_total=… rho_loc_jump=… rho_ret_sign=… rho_ret_ticks=… locs_pasan=…
pared_s=… veredicto=sigue|retirada|fallo`. `eventos` son los N de `c`; cada `rho_*` es el máximo de |ρ| de las
7 bandas o niveles; `n_lt16` es el número de fases `c` del θ bajo 16 ticks; `inflight_peak_ticks` es el mayor
de los meses. Los campos de ITSC-416, todos de la fase `c`: `D_haar_*` y `D_loc_*` son `D` de las fracciones de
Haar y de `loc_j` en el nivel 1 (`fast`) y el 7 (`slow`); `D_loc_total` la de `loc_total`; `rho_loc_total` y
`rho_loc_jump`, el máximo de |ρ| de los 7 niveles de `loc_j` contra `loc_total` y `c_jump_share`;
`rho_ret_sign` y `rho_ret_ticks`, el de las 7 bandas de Fourier de retornos contra `c_sign_autocorr` y
`c_ticks`; `locs_pasan`, cuántos de los 7 niveles pasan la regla. Con `veredicto=fallo` lo que no se pudo
medir sale `-`.

**Códigos:** **0** si midió (con `sigue` o con `retirada`: ambos son resultados); **1** si falta alguno de los
archivos, un listado de GCS o la lectura falla (la API de GCS devuelve un error: sale como `veredicto=fallo`,
sin traceback), los archivos no cuadran entre sí (otro número de filas o de ticks, otro
`confirm_agg_trade_id`, eventos más allá de los ticks del mes), un mes de `--inflight-months` no tiene L2 o
no queda ningún evento medible. Los listados corren antes de medir, para fallar barato. **2** por uso
(`--theta` o `--month` ausentes o inválidos, `--nulls` o `--seed` no enteros o `--nulls` menor que 1,
`--inflight-months` inválido, sin las tres raíces ni `OPS_RESULTS_URI`, `--out` `gs://` fuera de
`results/`). Si el CSV no se puede escribir, la sonda sale con
**0** y lo avisa con `no se guardó la tabla en …`. Solo lee; lo único que escribe es el CSV.

**Memoria.** Los ticks se leen un row group a la vez (`agg_trade_id` y `price`) y los cuatro archivos por
evento en lotes de 32 768 filas. El estado es la serie de la fase abierta (`n` precios en f64, a lo sumo el
presupuesto: 160 MB), que se libera al cerrar la fase; el cálculo suma varias copias transitorias (retornos,
serie centrada, espectro) y los nulos se generan en grupos de a lo sumo 2²⁰ valores. Medido en local: ≈ 2 ms
por fase típica; una fase de 2 M ticks sube el pico unos 130 MiB y una de 20 M ticks (el presupuesto) llega a
1,7 GiB (≈ 9 veces la serie), dentro de los 8 GiB del job `ops-script`. Lo único que crece con el mes son los resultados por
evento, necesarios para que D y los cuantiles sean exactos: ≈ 3,7 KB por evento con 20 nulos, más 8 números
`float32` por fase y por nulo de la ubicación (≈ 1,3 KB), bajo 10 KB por evento (≈ 180 MB para los 36 239
eventos de 2023-03). El estado sigue siendo la fase abierta. El pase del pico en vuelo usa 8 192 filas por θ.

**Cómo correrla.** Necesita `events.parquet` de L2, `summaries.parquet`, `path.parquet` y `fit.parquet` de L3
del θ y el mes, el `consolidated.parquet` del mes de L1, y L2 de los meses de `--inflight-months` (los θ que
tengan L2 en cada mes). *Actions → Run job*: `job` = `ops-script`, `script` =
`gs://<proyecto>-ops/scripts/l3_spectrum_probe.py` (la URI completa), `args` =
`--theta 0.00098052 --month 2023-03`. Las corridas las lanza y aprueba el humano; pega la última línea y los
cuantiles en ITSC-411. El veredicto lo escribe el arquitecto en la Épica ITSC-410, sección «Veredicto de la
sonda».

**Corrida real (ITSC-416):** la lanza el humano con `ops-script` sobre 2023-03, θ `0.00098052`, con los
mismos `args` (el apply de `ops` publica el script). Pega la última línea en ITSC-416; la decisión sobre la
ubicación la escribe el arquitecto en la Épica ITSC-410, bajo el veredicto.

**Corrida real (ITSC-411):** pendiente. La tabla se llena con la última línea cuando el humano la corra.

| Mes | θ | Eventos | `D_ret_fast` | `D_ret_slow` | `D_price_fast` | `D_price_slow` | `f32_err` | `n_lt16` | Pico en vuelo | Pared | Veredicto | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2023-03 | `0.00098052` | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente |

### `l3_spectrum_check.py`

Prueba `spectrum.parquet` (familia F, [contrato](../data-contracts.md#esquema-de-spectrumparquet);
[TRD-L3 §7.2.3](../TRD/l3.md#723-salida--spectrumparquet-familia-f)) sobre **un θ y un mes** reales
(ITSC-414). Abre el `spectrum.parquet` y el `summaries.parquet` de L3 y el `events.parquet` de L2 de esa
partición por su ruta completa, los registra en DuckDB como datasets de PyArrow y cuenta todo con consultas
de agregación: ninguna fila pasa por Python. `state_version`, `n_min`, `bands`, `window` y `budget_ticks`
salen de los metadatos de `spectrum.parquet`, leídos con PyArrow, y la sonda usa esos valores: no tiene
constantes propias (un archivo con otro `n_min` se mide contra ese `n_min`). **No importa ninguna capa**
(una importación cambiaría `uv.lock`). Necesita `events.parquet` porque el presupuesto se decide con la fila
de L2 (`extreme_agg_trade_id − reference_agg_trade_id`), y `summaries.parquet` porque la regla de nulos
depende de `c_ticks` y `os_ticks`.

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_spectrum_check.py`.

| `args` | Efecto |
| --- | --- |
| `--theta 0.00098052 --month 2023-03` | Obligatorios: un θ (8 decimales como máximo) y un mes `YYYY-MM` |
| `--summaries-root` | Otra raíz de L3, también local, donde viven `spectrum.parquet` y `summaries.parquet` (por defecto `gs://<proyecto>-dc-descriptors/l3`) |
| `--l2-root` | Otra raíz de L2, también local, para `events.parquet` (por defecto `gs://<proyecto>-dc-events/l2`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**El CSV** (`l3_spectrum_check_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,columna,filas,nulos,min,mediana,max,violaciones,conteo` y una fila por cosa medida:

- `columna`: las columnas de datos de F, en el orden del archivo, con `filas`, `nulos`, `min`, `mediana` y
  `max`. Son **30 con `bands` = 7** (F-01 a F-04 y, al final, `c_energy_loc` y `os_energy_loc`, desde
  `state_version` 1.1.0), pero el número **no es una constante de la sonda**: sale del esquema del archivo.
  Las dos de ubicación son opcionales (un 1.0.0 de 28 columnas se verifica sin ellas); cualquier otra
  columna que falte o sobre es `fallo`, porque una columna que la sonda no conoce no se verificaría.
- `invariante`: una fila por invariante con sus `violaciones`, contadas en filas (0 es lo esperado):
  - **Esqueleto:** `filas_spectrum_igual_summaries`; unión 1:1 por `(theta, confirm_agg_trade_id)` con
    `summaries` (`union_1a1`) y con `events` (`union_events_1a1`), sin huérfanas ni claves repetidas;
    `row_groups_iguales`: mismos row groups y mismas filas por row group según los pies.
  - **`fracciones_en_0_1`:** cada fracción no nula está en `[0, 1]`, sin tolerancia (el motor divide una
    suma de términos no negativos entre una suma que los contiene, así que no puede pasar de 1). Incluye
    `c_energy_loc` y `os_energy_loc`, que están en `(0, 1)`.
  - **`suma_bandas_{c,os}_{fourier,haar}`:** las fracciones no nulas de una fase y un registro suman 1 con
    tolerancia 1e-9. Las `*_energy_loc` no entran: dicen **dónde** está la energía, no cómo se reparte.
  - **Presupuesto:** `nulos_presupuesto` cuenta los eventos con `extreme_agg_trade_id −
    reference_agg_trade_id > budget_ticks` (130 000 000 en 1.2.0, leído del pie) que no traen todas las
    columnas de datos nulas.
  - **Regla de nulos**, en los eventos que **no** superan el presupuesto y por fase `{c,os}` y registro
    `{fourier,haar}`, con `ticks` = `c_ticks` u `os_ticks`:
    - `nulos_<fase>_<registro>_valor_donde_nulo`: una columna no nula donde la regla manda nula, o sea toda
      la fase si `ticks < n_min` (incluido `os_ticks = 0`) y, con `ticks ≥ n_min`, la banda o el nivel `b`
      sin bins: `ticks < 2^b` (la 5 con menos de 32, la 6 con menos de 64 y la 7 con menos de 128 retornos).
    - `nulos_<fase>_<registro>_nulo_donde_valor`: con `ticks ≥ n_min`, un registro con algunas columnas con
      bins nulas y otras no. Con bins, o están todas o ninguna.
    - `nulos_<fase>_energy_loc_valor_donde_nulo`: `<fase>_energy_loc` no nula con `ticks < n_min`. Con
      `ticks ≥ n_min` es nula solo si Σ r² = 0 (informativo, abajo).
  - **`doubles_finitos`:** ni `±inf` ni `NaN` en las columnas de datos.
- `informativo`: cifras que **no** suman a `violaciones`, porque la sonda no ve los ticks:
  - `energia_cero_{c,os}_{fourier,haar}`: con `ticks ≥ n_min`, el registro entero nulo. Es la serie (o la
    cola de Haar) sin energía, porque todos sus retornos son iguales: la quinta causa de nulo de
    [TRD-L3 §7.2.3](../TRD/l3.md#723-salida--spectrumparquet-familia-f). No se decide sin los ticks.
  - `energia_total_cero_{c,os}`: con `ticks ≥ n_min`, `<fase>_energy_loc` nula: todos los retornos de la
    fase son cero (Σ r² = 0). Tampoco se decide sin los ticks.
  - `fase_corta_{c,os}`: fases con `ticks < n_min`; explican sus nulos.
  - `sobre_presupuesto`: eventos sobre `budget_ticks`; es el `over_budget` de la última línea y debe
    coincidir con los `event_over_budget` y el `over_budget_events` del backfill de F.

**Última línea:** `spectrum check: mes=… theta=… state_version=… filas=… violaciones=… over_budget=…
pared_s=… veredicto=ok|violaciones|fallo`. `violaciones` suma todas las invariantes y ninguna cifra
informativa. Con `veredicto=fallo` (falta un archivo o un metadato, no se lee un pie o DuckDB falla) lo que
no se pudo medir sale `-`.

**Códigos:** **0** sin violaciones; **1** con violaciones, sin alguno de los tres archivos, con un metadato
de `spectrum.parquet` que falta o no es entero, con un esquema que no cuadra con `bands` (columna de F que
falta o que sobra), si un pie no se lee o si DuckDB falla; **2** por uso (`--theta` o `--month` ausentes o inválidos, sin las dos raíces ni
`OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Si el CSV no se puede escribir, la sonda sale con
**0** (si no hay violaciones) y lo avisa en el log con `no se guardó la tabla en …`. Una violación **nunca
se tolera**: es un defecto del motor de F o del dato de entrada; la card se bloquea con las cifras y el
arquitecto decide.

**Memoria.** Un θ y un mes por corrida: el pico es O(partición), porque las medianas retienen los valores de
las 30 columnas (≈ 36 000 filas × 30 × 8 B ≈ 9 MB para 2023-03).

**Cómo correrla.** Necesita `spectrum.parquet` del θ y el mes: el backfill de F a 1.2.0 (presupuesto de
130 M, ITSC-418) ya cubre los 111 meses y los 50 θ. `ops-script` solo ve los scripts que el apply del stack
`ops` publicó tras el merge, así que se corre después del merge de ITSC-414 y de ese apply.
*Actions → Run job*: `job` = `ops-script`, `script` = `gs://<proyecto>-ops/scripts/l3_spectrum_check.py` (la
URI completa: `run-job-tasks.sh` rechaza otra cosa con código 2), `args` = `--theta <θ> --month <mes>`. Las
corridas las lanza y aprueba el humano; pega la última línea en ITSC-414.

**Corrida real (ITSC-414):** pendiente. La tabla se llena con la última línea cuando el humano la corra
sobre 2023-03 con θ `0.00098052`.

| Mes | θ | `state_version` | Filas | Violaciones | `over_budget` | Pared | Run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2023-03 | `0.00098052` | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente |

### `l3_spectrum_xcheck.py`

Verifica los **valores** de `spectrum.parquet` (familia F) contra el oráculo, sobre **un θ y un mes** reales
(ITSC-422). [`l3_spectrum_check.py`](#l3_spectrum_checkpy) comprueba la forma del archivo (esqueleto, rangos,
sumas, regla de nulos); esta sonda recalcula en Python las 30 columnas de cada fase y las compara con lo que
escribió el motor. Lee `consolidated.parquet` de L1, `events.parquet` de L2 y `spectrum.parquet` de L3 por su
ruta completa, **no importa ninguna capa** (el oráculo de `l3_spectrum_probe.py` va copiado: el script se
publica suelto en GCS) y solo lee; lo único que escribe es el CSV. No cambia el motor ni ningún
comportamiento de L3.

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_spectrum_xcheck.py`.

| `args` | Efecto |
| --- | --- |
| `--theta`, `--month` | Un θ (8 decimales como máximo) y un mes `YYYY-MM`; por defecto `0.00098052` y `2023-03` |
| `--max-ticks` | Las fases con más ticks se omiten y se cuentan (por defecto `2000000`) |
| `--l1-root`, `--l2-root`, `--l3-root` | Otras raíces, también locales (por defecto `gs://<proyecto>-landing/l1`, `…-dc-events/l2` y `…-dc-descriptors/l3`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Qué recalcula.** Por evento, la fase `c` son los ticks de L1 en `(R, C]` con ancla `reference_price` y la
`os` los de `(C, E]` con ancla `confirm_price`. La **aritmética es la del motor**, no la de la sonda
exploratoria: el retorno es `ln_1p(Δp / p_previo)` sobre los precios enteros, guardado como `float32` y
llevado después a `float64`, como el búfer del motor. La sonda exploratoria calcula `ln(p_k / p_{k−1})` en
`float64`. La regla de nulos es la del contrato: una banda o un nivel sin bins (`ticks < 2^b`) es nulo, y
una fase con menos de `n_min` ticks o vacía debe traer sus 15 columnas nulas (también se compara).
`n_min`, `bands` y `budget_ticks` salen del pie de `spectrum.parquet`.

**Veredicto (la regla se fijó antes de medir).** Tolerancia absoluta 1e-9 por columna. `ok` si y solo si
`fuera_tolerancia = 0` y `nulos_distintos = 0` en las 30 columnas; si no, `revisar`. `fallo` si no se pudo
medir (falta un archivo, un metadato o una columna, los archivos no cuadran o no quedó ninguna fase por
comparar). Las cifras de energía cero **no** cambian el veredicto.

**El CSV** (`l3_spectrum_xcheck_<mes>_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,columna,comparadas,fuera_tolerancia,nulos_distintos,max_diff,conteo,detalle`:

- `columna`: una fila por cada una de las 30 columnas, con las fases `comparadas`, las `fuera_tolerancia`
  (`|a − b| > 1e-9` o un `NaN`), los `nulos_distintos` (uno nulo y el otro no) y la `max_diff`.
- `informativo`: `filas` (las del `spectrum.parquet`) y `comparadas` (fases), y lo que **no** se comparó:
  `omitidas_max_ticks` (más de `--max-ticks` ticks; es el `omitidas` de la última línea),
  `antes_del_mes` (empiezan antes del primer tick de L1 del mes: a lo sumo una por mes y θ),
  `despues_del_mes`, `sobre_presupuesto` (el motor no leyó ningún tick). Además `fases_vacias` y
  `fases_cortas` (comparadas: deben traer todo nulo) y la **energía cero de Haar**.
- **Energía cero de Haar.** La cola de Haar de una fase con `n ≥ n_min` son sus últimos `2^⌊log₂ n⌋`
  retornos; si es plana, el registro de Haar es nulo. `haar_cero_f64` y `haar_cero_f32` cuentan las colas
  planas con cada aritmética (`…_motor_nulo` y `…_motor_valor`: qué tiene el motor en esas filas).
  `haar_discrepancias` cuenta las fases en que el motor y alguna de las dos aritméticas no coinciden, y
  `haar_discrepancia` lista hasta 20 con el `event_id` (`columna`), la fase, `n`, los dos indicadores y los
  dos valores del primer nivel (`motor` y `oraculo`, este con la aritmética del motor).

**Última línea:** `spectrum xcheck: mes=… theta=… filas=… comparadas=… omitidas=… fuera_tolerancia=…
nulos_distintos=… max_diff=… haar_cero_f64=… haar_cero_f32=… veredicto=ok|revisar`. Con `veredicto=fallo`,
lo que no se pudo medir sale `-`.

**Códigos:** **0** con `ok`; **1** con `revisar` o `fallo`; **2** por uso (`--theta`, `--month` o `--max-ticks`
inválidos, sin las tres raíces ni `OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Si el CSV no se
puede escribir, la sonda lo avisa en el log y no cambia el código.

**Memoria.** Una fase a la vez, liberada al terminar: L1 se lee un row group a la vez y de la fase abierta
solo se guardan sus precios enteros (8 B por tick, a lo sumo `--max-ticks`); `events.parquet` y
`spectrum.parquet` se leen en lotes. El pico es O(lote + `--max-ticks`), nunca el mes.

**Cómo correrla.** `ops-script` solo ve los scripts que el apply del stack `ops` publicó tras el merge. *Actions
→ Run job*: `job` = `ops-script`, `script` = `gs://<proyecto>-ops/scripts/l3_spectrum_xcheck.py` (la URI
completa: `run-job-tasks.sh` rechaza otra cosa con código 2), sin `args`. Las corridas las lanza y aprueba el
humano; pega la última línea en ITSC-422. El arquitecto cierra con ella los dos huecos (los valores de F y
las fases de energía cero de Haar) o abre la card del arreglo; la interpretación va en la Épica ITSC-410.

**Corrida real (ITSC-422):** pendiente. La tabla se llena con la última línea cuando el humano la corra
sobre 2023-03 con θ `0.00098052`.

| Mes | θ | Filas | Comparadas | Omitidas | Fuera de tolerancia | Nulos distintos | `max_diff` | `haar_cero_f64` | `haar_cero_f32` | Veredicto | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2023-03 | `0.00098052` | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente |

### `l3_version_audit.py`

Dice si **cada familia de L3 tiene una única versión** y si no falta ningún archivo (ITSC-419). Para
cada familia (`summaries`, `path`, `fit`, `spectrum`), cada θ del catálogo y cada mes con
`events.parquet` en L2, lee **solo el pie** del archivo (los metadatos de Parquet; ningún dato) y
anota `state_version` y, en `spectrum`, `budget_ticks`. Se corre tras un backfill, o cuando la línea
`backfill: N meses procesados…` no cuadra. **No importa ninguna capa** (una importación cambiaría
`uv.lock`) y abre cada pie por su ruta completa, por la [trampa del 403](#la-trampa-del-403-por-prefijo).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_version_audit.py`.

| `args` | Efecto |
| --- | --- |
| (vacío) | Deduce el proyecto de `OPS_RESULTS_URI` y usa el catálogo `gs://<proyecto>-manifest/l2/thetas.yaml`, `gs://<proyecto>-dc-events/l2` y `gs://<proyecto>-dc-descriptors/l3` |
| `--catalog`, `--l2-root`, `--l3-root` | Otras rutas (también locales, con la misma disposición hive) |
| `--provider`, `--market`, `--asset` | Por defecto `binance`, `spot`, `BTCUSDT` |
| `--out` | Dónde deja el CSV (por defecto, `l3_version_audit.csv` en `results/<ejecución>/`) |

**El CSV** (`l3_version_audit.csv`) trae una fila `version` por familia y versión (en `archivos`,
cuántos archivos la tienen) y una fila `excepcion` por cada `(familia, θ, mes)` que falte o que no
tenga la versión mayoritaria de su familia, con el `motivo`. La versión de `spectrum` incluye
`budget_ticks`: cambiar el presupuesto es versión nueva. Un archivo que no se lee cuenta como la
versión `ilegible`.

**La última línea** es `version audit: familias=4 archivos=… faltantes=… versiones_mezcladas=…
veredicto=ok|mezcla|faltantes`. `archivos` son los que existen y se leyeron; `faltantes`, los
`(familia, θ, mes)` con `events.parquet` en L2 y sin archivo de la familia; `versiones_mezcladas`,
cuántas familias tienen más de una versión. El veredicto es `faltantes` si falta algún archivo, si no
`mezcla` si alguna familia mezcla versiones, si no `ok`. Código **0** solo con `ok`; **1** con
`mezcla` o `faltantes`, o si no se puede listar o leer el catálogo; **2** por uso.

**Cómo correrla.** *Actions → Run job*: `job` = `ops-script`, `script` =
`gs://<proyecto>-ops/scripts/l3_version_audit.py` (la URI completa) y sin `args`. El humano pega la
última línea en la card. Esperado tras el backfill de F a 1.2.0: `veredicto=ok`. Con `mezcla` o
`faltantes`, las filas `excepcion` del CSV dicen qué familia y qué meses reprocesar; el rango lo
decide el arquitecto, y se relanza el backfill de esa familia con `from` en el primer mes de la
excepción.

### `l3_frontier_probe.py`

Mide **dónde se va el tiempo** de la verificación de la frontera y **qué la limita** (ITSC-421). Desde
ITSC-419 la frontera verifica cada mes de la serie de cada θ (`invalid_reason`: abrir el archivo de la
familia y el `events.parquet` del mes, leer sus pies, recorrer las estadísticas de `theta` por row group
y comparar las filas). Con 64 lectores tarda 1 316 s, casi lo mismo que con 8 y con 8 vCPU: ≈ 12 pies por
segundo sin importar los lectores. Dos diagnósticos previos estimaron en vez de medir; esta sonda mide.
**No arregla nada:** no cambia `frontier.py` ni ningún comportamiento de L3, **no importa ninguna capa** y
solo lee pies; lo único que escribe es el CSV. La memoria la acota la muestra, no el lago.

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_frontier_probe.py`.

| `args` | Efecto |
| --- | --- |
| `--sample`, `--seed` | Cuántos `(θ, mes)` y la semilla del sorteo (por defecto `600` y `421`) |
| `--readers` | Lectores de las corridas con hilos (por defecto `1,8,64`) |
| `--variants` | Qué corridas (por defecto `base,a,b,c`; `base` siempre) |
| `--processes` | Procesos de la variante `c` (por defecto `4`); `c` corre con el mayor de `--readers` repartido entre ellos |
| `--budget-s` | Pasado ese tiempo no empieza más corridas (por defecto `2700`; `ops-script` corta a los 3 600 s) |
| `--l3-root`, `--l2-root` | Otras raíces, también locales (por defecto `gs://<proyecto>-dc-descriptors/l3` y `…-dc-events/l2`) |
| `--provider`, `--market`, `--asset`, `--family` | Otra serie o familia (por defecto `binance`, `spot`, `BTCUSDT`, `path`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**La muestra.** Los `(θ, mes)` con archivo de la familia y `events.parquet`, en cuatro estratos: θ chicos
o grandes (la mitad de los θ por valor) × meses viejos o recientes (la mitad de los meses por fecha), un
cuarto de la muestra de cada uno, sorteados con la semilla; el estrato que no llena su cuota la cede a los
demás. Con la misma semilla y el mismo lago sale la misma muestra.

**Qué cronometra.** Cada tarea, por etapa y en pared y en CPU del hilo (`time.thread_time`); las etapas
suman la pared de la tarea:

| Etapa | Qué es |
| --- | --- |
| `abrir` | `fs.open_input_file` de los dos archivos: el viaje de metadatos |
| `pie` | `pq.ParquetFile(handle)`: leer y decodificar el pie de los dos archivos |
| `estadisticas` | `schema_arrow`, `state_version` y las estadísticas de `theta` de cada row group |
| `filas` | filas por row group de `events.parquet` y de la familia, y su comparación |
| `cierre` | cerrar los dos archivos |

En la variante `b` las etapas no son las mismas: `abrir` es la descarga de la cola de cada objeto (una
petición de rango, o dos si el pie es mayor) y `pie` es `pq.read_metadata` sobre ese búfer; no hay
`estadisticas`, `filas` ni `cierre`. No compares sus `abrir` y `pie` con los de `base` como si fueran
el mismo trabajo.

`invalid_reason` hace `abrir` y `pie` en una sola llamada (`pq.ParquetFile(ruta, filesystem=fs)`); la sonda
las separa para verlas. No compara el esquema con el de la imagen (sería importar una capa); el costo de
`schema_arrow` sí está. Un sistema de archivos por raíz y por corrida, como `FooterReader`.

**Las corridas.** Todas sobre la misma muestra y en este orden, para que lo que decide el veredicto no se
pierda si se acaba el tiempo: `base`, `c`, `a`, `b`.

| Corrida | Qué hace | Qué aísla |
| --- | --- | --- |
| `base` (1, 8 y 64 hilos) | la secuencia completa | la línea de comparación |
| `c` (`N` lectores en 4 procesos) | la base con los mismos `N` lectores (el mayor de `--readers`), repartidos en `--processes` procesos: cada uno corre un trozo de la muestra con `N ÷ procesos` hilos | si el límite está dentro de un proceso (el GIL o un candado de pyarrow o del cliente): `c` y `base` comparan `N` lectores contra `N`, y solo cambia que haya un GIL o varios |
| `a` (1, 8 y 64 hilos) | solo abrir y leer el pie, sin el recorrido por row group | si el recorrido por row group pesa |
| `b` (1, 8 y 64 hilos) | la cola del objeto con el cliente de `google-cloud-storage` (`bytes=-65536`, otra petición si el pie es mayor) y el pie decodificado con `pq.read_metadata` sobre un búfer, sin `GcsFileSystem`; el grupo de conexiones del cliente se ajusta a los lectores (el de `requests` trae 10) | si el límite es `GcsFileSystem` |

**Qué reporta por corrida.** La pared, los pies por segundo (dos por tarea, el de la familia y el de L2),
la CPU del proceso (`time.process_time`; en `c`, la suma de los procesos hijos, medida al terminar su trozo y desde la línea base que cada hijo toma al arrancar), su razón con la pared
(`cpu_ratio`: ≈ 1 es un hilo ocupado, ≈ número de vCPU es CPU saturada, mucho menos es espera de red o de
un candado), la **ocupación** de los lectores (suma de las paredes de las tareas ÷ pared × lectores; ≈ 1 es que los lectores
siempre están dentro de una tarea, y baja si hay poco que repartir) y, por etapa, mediana y p95 por tarea, el total y
la CPU del hilo. La razón CPU del hilo ÷ pared de una etapa dice si esa etapa trabaja o espera. De la
muestra: row groups y tamaño del pie por archivo (mediana, p95 y máximo), cores del contenedor (el menor
entre las CPU permitidas y la cuota de cgroup) y versión de pyarrow.

**Veredicto (la regla se fijó antes de medir).** Con `N` el mayor número de lectores, `r` el `cpu_ratio`
de `base` con `N`, `A` sus pies por segundo, `escala` el mejor de `base` ÷ el de `base` con 1 lector y `C`
los pies por segundo de `c`:

1. `cpu` si `r ≥ 0,7 × cores`.
2. `mixto` si `escala ≥ 4` (la base sí escala: el problema no se reproduce) o si `c` no corrió.
3. `gil` si `C ≥ 2 × A`: el límite está dentro de un proceso (el GIL o un candado) y los procesos lo levantan.
4. `espera` si `r < 0,7` y `C < 2 × A`: ni un núcleo ocupado y los procesos no ayudan; el límite está fuera
   del proceso (red, servidor, cuotas).
5. `mixto` en cualquier otro caso.

`mejor_variante` es la corrida con más pies por segundo, sin contar las que superan el 5 % de fallas: orienta el arreglo, no cambia el veredicto. Qué
etapa carga el tiempo lo dicen las filas `etapa` del CSV.

**El CSV** (`l3_frontier_probe.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,variante,lectores,etapa,medida,valor`: `entorno` (cores, pyarrow, python, muestra, semilla),
`muestra` (tareas por estrato), `archivo` (row groups y bytes del pie de `familia` y `events`: mediana, p95
y máximo), `corrida` (`pared_s`, `pies_por_s`, `cpu_s`, `cpu_ratio`, `ocupacion`, `errores`) y `etapa`
(`mediana_ms`, `p95_ms`, `total_s`, `cpu_hilo_s` por corrida y etapa).

**Última línea:** `frontier probe: muestra=… base_1=…s base_8=…s base_64=…s cpu_ratio_64=… mejor_variante=…
pies_por_s_mejor=… veredicto=cpu|gil|espera|mixto`. Con `veredicto=fallo`, lo que no se pudo medir sale `-`.

**Códigos:** **0** si midió; **1** si el listado falla, la muestra queda vacía, falta alguna corrida `base`
o más del 5 % de las tareas de `base` o de `c` falla (las corridas que deciden el veredicto; cada tarea
fallida se cuenta y el primer error se imprime); **2** por uso (`--readers`, `--variants` o `--sample` inválidos, sin las dos raíces ni
`OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`). Una `a` o una `b` con más del 5 % de fallas (la `b`
usa el cliente de GCS, que no se probó en la nube) se avisa en el log (`AVISO`), queda fuera de
`mejor_variante` y no tumba la medición. Una variante que no arranca (por ejemplo `c`) se avisa en el log
y la medición sigue; el veredicto sale `mixto` sin ella. Si el CSV no se puede escribir, la
sonda lo avisa y no cambia el código.

**Cómo correrla.** `ops-script` solo ve los scripts que el apply del stack `ops` publicó tras el merge.
*Actions → Run job*: `job` = `ops-script`, `script` = `gs://<proyecto>-ops/scripts/l3_frontier_probe.py` (la
URI completa: `run-job-tasks.sh` rechaza otra cosa con código 2), sin `args`. Las corridas las lanza y
aprueba el humano; pega la última línea en ITSC-421. Con ella el arquitecto decide el arreglo y, si procede,
abre su card. Duración esperada: a ≈ 12 pies por segundo, cada corrida con hilos de 600 tareas tarda
≈ 100 s y la sonda entera, 15 a 20 minutos; el job `ops-script` corta a los 3 600 s y `--budget-s` lo
protege. Un caché de verificación por huella del listado (tamaño y fecha de cada objeto) queda fuera de esta
card: se decide después con la medición.

**Corrida real (ITSC-421):** pendiente. La tabla se llena con la última línea cuando el humano la corra.

| Muestra | `base_1` | `base_8` | `base_64` | `cpu_ratio_64` | Mejor variante | Pies por segundo | Veredicto | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente |

### `l3_io_probe.py`

Mide si el tope de pyarrow contra GCS que halló ITSC-421 al leer pies **también frena lo caro de una
unidad: leer los datos y escribir** (ITSC-425). El indicio viejo (TRD-L3 §10.2: con 8 vCPU el motor trabajó el
13,6 % del tiempo y `write_s` y `read_wall_s` fueron casi toda la pared) es un indicio, no una prueba:
nadie midió el transporte aislado. **No arregla nada ni decide la migración:** no cambia ninguna capa, **no
importa ninguna capa** y mide solo transporte (baja y sube bytes; no decodifica ni comprime). Es una cota
superior: en producción la escritura también comprime (ZSTD) y la lectura decodifica. Si el transporte no
limita ni siquiera aislado, migrarlo no sirve.

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_io_probe.py`.

| `args` | Efecto |
| --- | --- |
| `--month`, `--groups`, `--seed` | Mes de L1 y cuántos row groups sortear de su `consolidated.parquet` (por defecto `2023-03`, `24` y `425`) |
| `--read-threads` | Hilos de las lecturas (por defecto `1,2,8,32`; `1`, `2` y `8` siempre corren, la regla los necesita) |
| `--write-threads` | Escritores (por defecto `1,4,12`; `12` siempre corre) |
| `--objects`, `--object-mib` | Objetos por corrida de escritura y su tamaño (por defecto `12` y `4`) |
| `--budget-s` | Pasado ese tiempo no empieza más corridas (por defecto `2700`; `ops-script` corta a los 3 600 s) |
| `--max-inflight-mib` | Una lectura cuyo peor caso en vuelo (el rango mayor × sus hilos) pasa de esto no corre (por defecto `2048`) |
| `--l1-root`, `--write-root` | Otra raíz de L1 y otro lugar para los objetos de prueba, también locales (por defecto `gs://<proyecto>-landing/l1` y `OPS_RESULTS_URI`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Lecturas.** Del pie del `consolidated.parquet` del mes toma los rangos de bytes de una muestra fija de row
groups (sorteados con la semilla) y los baja, un rango por tarea, de tres formas:

| Forma | Qué hace | Qué aísla |
| --- | --- | --- |
| `a` | pyarrow con **un** sistema de archivos compartido por todos los hilos (`open_input_file` por rango y `read_at`) | la línea de comparación (pyarrow con un solo sistema de archivos) |
| `a2` | pyarrow con **un sistema de archivos por hilo**, creados antes de cronometrar | si el tope es de cada sistema de archivos o del proceso |
| `b` | `google-cloud-storage`, una petición de rango por row group, con tiempo límite de 30 s y tantas conexiones como hilos | si el límite es el transporte de pyarrow |

**Escrituras.** Sube `--objects` objetos de `--object-mib` MiB de bytes aleatorios bajo
`<OPS_RESULTS_URI>io_probe/<fecha>-<sufijo>/` con 1, 4 y 12 escritores: `a` con pyarrow (`open_output_stream`,
por trozos de 1 MiB) y `b` con `google-cloud-storage` (`upload_from_string`, 30 s). Los nombres no se
repiten (el prefijo lleva un sufijo único por corrida y `b` sube con `if_generation_match=0`): el job
`ops-script` solo puede crear objetos, no pisarlos ni borrarlos. Con los valores por defecto son 6 corridas de
48 MiB: ≈ 300 MiB.

**Qué reporta por corrida.** La pared, los **MiB por segundo** (solo lo que bajó o subió sin error), la CPU del
proceso ÷ pared (`cpu_ratio`: ≈ 1 es un hilo ocupado, ≈ número de vCPU es CPU saturada, mucho menos es espera de
red o de un candado), la **ocupación** de los hilos (suma de las paredes de las tareas ÷ pared × hilos efectivos;
los efectivos son `min(hilos, tareas)`: con 32 hilos y 24 rangos solo hay 24) y los errores. Del entorno: cores
del contenedor, versión de pyarrow y tamaño de la muestra en MiB. Cada forma, de lectura o de escritura, hace una lectura de
un byte de L1 antes de cronometrar (el SA de `ops-script` no puede leer `results/`; la creación del cliente y la credencial no cuentan; el resto del costo de conexión sí, igual para
todas).

**Veredicto (la regla se fijó antes de medir).** Con `R(x, n)` y `W(x, n)` los MiB por segundo de la forma `x` con
`n` hilos al leer y al escribir; la concurrencia de producción es 2 lectores y 12 escritores:

| Veredicto | Valor |
| --- | --- |
| `lecturas` | `limita` si `R(b, 2) ≥ 2 × R(a, 2)`; si no, `no_limita` |
| `escrituras` | `limita` si `W(b, 12) ≥ 2 × W(a, 12)`; si no, `no_limita` |
| `candado` | `sistema_de_archivos` si `R(a2, 8) ≥ 2 × R(a, 8)`; si no, `proceso` si ni (a) ni (a2) escalan (`R(x, 8) < 2 × R(x, 1)`) y (b) sí; si no, `ninguno` |

«Limita» quiere decir que migrar el transporte de esa dirección al cliente de Google rendiría al menos el doble
con la concurrencia de producción. `sistema_de_archivos` quiere decir que el tope es de cada sistema de archivos
de pyarrow y el arreglo del resto del transporte sería trivial y sin dependencias nuevas. Una corrida con más del
5 % de tareas fallidas, o que no corrió, no vale: cada veredicto que la necesita sale `fallo`.

**Memoria (eficiencia de memoria ante todo).** Cada hilo retiene a lo más un rango o un objeto a la vez y lo suelta
al terminar: las lecturas cuentan los bytes y los sueltan; las escrituras comparten un único búfer de solo
lectura de `--object-mib` MiB (nadie lo copia) y lo envían por trozos. Nada se acumula entre corridas. Si el
peor caso en vuelo de una lectura (el rango mayor × sus hilos) pasa de `--max-inflight-mib`, la corrida se omite
y se avisa en el log.

**El CSV** (`l3_io_probe.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,direccion,forma,hilos,medida,valor`: `entorno` (cores, pyarrow, google_cloud_storage, python, mes,
row groups del archivo y de la muestra, `muestra_mib`, semilla, objetos, `prefijo_objetos`), `corrida` (`pared_s`,
`mib_movidos`, `mib_por_s`, `cpu_s`, `cpu_ratio`, `ocupacion`, `hilos_efectivos`, `tareas`, `errores`) y
`veredicto`.

**Última línea:** `io probe: mes=… lecturas_mib=… a_2=… b_2=… escrituras_mib=… a_12=… b_12=… lecturas=…
escrituras=… candado=…` (los `a_*` y `b_*` en MiB por segundo; `-` si no se midió).

**Códigos:** **0** si midió y ningún veredicto es `fallo`; **1** si el pie no se lee, el mes no tiene row groups o
algún veredicto sale `fallo` (corrida omitida por presupuesto o por memoria, o con más del 5 % de fallas); **2**
por uso (`--read-threads`, `--write-threads`, `--month` o los conteos inválidos; sin `--l1-root` ni
`OPS_RESULTS_URI`; sin `--write-root` ni `OPS_RESULTS_URI`; `--out` o `--write-root` `gs://` fuera de `results/`).
Si el CSV no se puede escribir, la sonda lo avisa y no cambia el código.

**Cómo correrla.** *Actions → Run job*: `job` = `ops-script`, `script` = `gs://<proyecto>-ops/scripts/l3_io_probe.py`
(la URI completa: `run-job-tasks.sh` rechaza otra cosa con código 2), sin `args`. Las corridas las lanza y aprueba
el humano. Al terminar, **pega la última línea en ITSC-425 y borra el prefijo `io_probe/` de la carpeta de
resultados de la ejecución** (el job solo puede crear objetos). Con ella el arquitecto decide si migrar el resto
del transporte vale la pena; esa decisión es otra card.

**Corrida real (ITSC-425):** pendiente. La tabla se llena con la última línea cuando el humano la corra.

| Mes | Lecturas (MiB) | `a_2` | `b_2` | Escrituras (MiB) | `a_12` | `b_12` | `lecturas` | `escrituras` | `candado` | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente | pendiente |

### `l3_phase_sizes.py`

Cuenta **cuántas fases de cada θ tienen cada tamaño en ticks** (ITSC-431). Para cada θ del catálogo y
cada mes con `summaries.parquet` en L3, lee **solo** `c_ticks` y `os_ticks`, un row group a la vez, y
suma por θ y por fase (`c` es la fase de confirmación; `os`, la de overshoot). No lee ticks ni calcula
ninguna medida. **No importa ninguna capa** (una importación cambiaría `uv.lock`) y abre cada archivo
por su ruta completa, por la [trampa del 403](#la-trampa-del-403-por-prefijo).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_phase_sizes.py`.

| `args` | Efecto |
| --- | --- |
| (vacío) | Deduce el proyecto de `OPS_RESULTS_URI` y usa el catálogo `gs://<proyecto>-manifest/l2/thetas.yaml` y `gs://<proyecto>-dc-descriptors/l3` |
| `--catalog`, `--l3-root` | Otras rutas (también locales, con la misma disposición hive) |
| `--provider`, `--market`, `--asset` | Por defecto `binance`, `spot`, `BTCUSDT` |
| `--from`, `--to` | Meses `YYYY-MM`, ambos incluidos. Por defecto, todo el histórico: del primer al último mes con archivo |
| `--sample` | Tope de ticks por fase para `puntos` y `pares` (por defecto `10000`; de 1 a 1 000 000) |
| `--readers` | Archivos leídos a la vez, uno por lector (por defecto `8`) |
| `--out` | Dónde deja el CSV (por defecto, `l3_phase_sizes.csv` en `results/<ejecución>/`) |

**Qué significa cada columna.** El CSV (`l3_phase_sizes.csv`) trae dos filas por θ, una por fase, y
dos de `total`:

| Columna | Significado |
| --- | --- |
| `theta`, `fase` | El θ (o `total`) y la fase: `c` u `os` |
| `archivos`, `faltantes` | Los `summaries.parquet` leídos del θ y los meses del rango sin archivo o ilegibles (se repiten en las dos filas del θ) |
| `fases` | En `c`, todas las filas. En `os`, las de `os_ticks > 0` |
| `os_vacias` | Solo en `os`: las filas con `os_ticks = 0` (overshoot vacío); no entran en `fases` |
| `ge_16`, `ge_64`, `ge_256`, `ge_1024`, `ge_4096`, `ge_10000`, `ge_16384`, `ge_65536` | Fases con ticks ≥ N (exacto) |
| `puntos` | Σ min(ticks, `--sample`) sobre las fases |
| `pares` | Σ min(ticks, `--sample`)² sobre las fases |

**La salida.** Una línea por θ en cuanto lo cierra (`θ=… archivos=… faltantes=… c: … | os: …`), una
línea `total` y la ruta del CSV. Como **última línea**: `phase sizes: thetas=… archivos=… faltantes=…
fases_c=… fases_os=…`. `thetas` son los θ con al menos un archivo leído; `archivos`, los leídos;
`faltantes`, los `(θ, mes)` del rango sin archivo o que no se pudieron leer (cada ilegible deja antes
una línea `FALLO`). El rango va de `--from` (o el primer mes con archivo) a `--to` (o el último).
Código **0** si leyó al menos un archivo; **1** si ninguno, o si no se puede listar o leer el
catálogo; **2** por uso (mes mal escrito, `--from` posterior a `--to`, `--readers` o `--sample` fuera
de rango, sin `--catalog` ni `--l3-root` y sin `OPS_RESULTS_URI`, `--out` `gs://` fuera de `results/`).

**Memoria.** A lo sumo un row group de dos columnas por lector; ningún dato sobrevive a su archivo,
solo sus conteos. La suma de los conteos de cada archivo la hace el hilo principal: los lectores no
comparten estado.

**Cómo correrla.** *Actions → Run job*: `job` = `ops-script`, `script` =
`gs://<proyecto>-ops/scripts/l3_phase_sizes.py` (la URI completa) y sin `args`. Son unos 5 550
archivos y `ops-script` vence a los 3 600 s: si no alcanza, lo ya impreso queda en el log y se relanza
por tramos con `--from` y `--to` (por ejemplo, un tramo por año). El CSV de cada tramo cubre solo los
meses de ese tramo: los conteos de varios tramos se suman a mano. Las corridas las lanza y aprueba el
humano.

### `l3_complexity_probe.py`

Mide si **Hurst** y la **entropía de permutación** dicen algo de una fase que L3 no diga ya (ITSC-432).
Sobre **un θ y una lista de meses** toma, de cada fase (`c` es la de confirmación; `os`, la de
overshoot) con al menos `--min-ticks` puntos, un tramo seguido de a lo sumo `--window`: los **últimos**
de `c` y los **primeros** de `os`. Mide las dos cosas sobre ese tramo y las compara con dos nulos: el
**barajado** de los pasos y un **sustituto IAAFT**, que conserva los valores y el espectro de los
pasos (lo que F ya guarda). El tamaño del efecto es la distancia de Kolmogorov-Smirnov `D`; nunca se
reporta un valor p. **No importa ninguna capa** (una importación cambiaría `uv.lock`) y abre cada archivo
por su ruta completa, por la [trampa del 403](#la-trampa-del-403-por-prefijo).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_complexity_probe.py`.

| `args` | Efecto |
| --- | --- |
| `--theta <θ> --months YYYY-MM,YYYY-MM` | Obligatorios: un θ (8 decimales como máximo) y meses `YYYY-MM` separados por comas, sin repetir |
| `--l1-root`, `--l2-root`, `--l3-root` | Otras raíces, también locales (por defecto `gs://<proyecto>-landing/l1`, `-dc-events/l2` y `-dc-descriptors/l3`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--step` | Un precio de cada `k` ticks (por defecto `1`; al menos `1`); el mismo `k` para todas las fases de la corrida. `--min-ticks` y `--window` se cuentan en puntos, no en ticks: la ventana cubre a lo sumo `window × k` ticks |
| `--min-ticks` | Mínimo de puntos (`n // k`) de una fase para medirla (por defecto `1024`; al menos `128`) |
| `--window` | Máximo de puntos (pasos) de la ventana (por defecto `10000`; al menos `128`) |
| `--nulls` | Nulos de cada tipo por fase (por defecto `10`) |
| `--max-phases` | Tope de fases por fase (`c` u `os`) y corrida (por defecto `600`; al menos `2`) |
| `--seed` | Semilla del generador de NumPy (por defecto la fija del script, `432432`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Qué mide.** Todo en **enteros exactos**: los precios son los enteros sin escalar de L1 (`lows`, como el
modelo) y nada pasa por `ln` ni `exp`. Los pasos son `d_k = p_k − p_{k−1}`. Con `n` ticks, el ancla `p_0`
(`p_R` en `c`, `p_C` en `os`) y `--step k`, la fase tiene `n // k` puntos: se usa un precio de cada `k`.
Con `w = min(n // k, --window)`, la ventana de `c` son los precios de los ticks `n, n−k, …, n−w·k` (el
ancla es el tick 0) y la de `os`, los de los ticks `0, k, …, w·k`; los `w` pasos entre ellos son los de la
ventana.

- **Hurst (DFA-1)** sobre los pasos `d` de la ventana: perfil = suma acumulada de `d − media`; escalas
  `s` = 16, 32, 64… hasta `w/4`; en cada ventana no solapada de tamaño `s` se resta la recta de mínimos
  cuadrados y `F(s)` es la raíz de la media de los cuadrados del residuo. `H` es la pendiente de `log F`
  contra `log s`: cerca de 0,5 en ruido blanco y baja en una serie que alterna de signo. Es nulo si algún
  `F(s)` es 0.
- **Entropía de permutación** de orden 4 y retardo 1 sobre los precios enteros de la ventana, en lo
  observado y en los nulos: la frecuencia de cada uno de los 24 órdenes de cuatro precios seguidos (un
  empate se ordena por aparición), dividida por `ln 24`. Va de 0 (precios monótonos) a 1.
- **Nulos:** el barajado (pasos permutados) y el sustituto IAAFT: parte del barajado y repite a lo
  sumo 20 veces imponer las amplitudes de Fourier de los pasos originales y reasignar por rango los
  valores originales, así que conserva exactamente su distribución. Los precios de un nulo son
  `p_0 + suma acumulada de sus pasos`, exactos: así un precio que se repite a distancia es un empate
  tanto en lo observado como en el nulo (con `ln` y `exp` dejaba de serlo y la entropía medía el
  redondeo).
- **Discreción**, por fase medida: la fracción de pasos iguales a cero y el número de valores distintos de
  `d`. Con muchos ceros o pocos valores distintos la rejilla de precios pesa y un `D` se lee con cautela.
- **`D`, `N`, `M` y `piso`:** `D` entre el observado (`N` fases) y el simulado (`M = N · nulls` valores);
  `piso = 1,36 · √((N + M) / (N · M))`.
- **Redundancia**, en la fase `c`: |ρ| de Spearman de cada medida contra `c_fourier_band_1` a
  `c_fourier_band_7` (`spectrum.parquet`), `c_sign_autocorr` (`path.parquet`) y `c_ticks`
  (`summaries.parquet`). Una columna constante da ρ indefinida (`nan`), que no cuenta.
- **Tope de trabajo:** si entre todos los meses hay más de `--max-phases` fases con al menos `--min-ticks`
  puntos, se toman espaciadas de forma pareja por posición (la j-ésima es la de índice
  `⌊j · total / max⌋`). Un primer pase lee solo `summaries.parquet` para contarlas.

**El CSV** (`l3_complexity_probe_<θ>.csv`, en `results/<ejecución>/`) tiene el encabezado
`seccion,medida,nulo,fase,estadistico,valor`. `medida` es `hurst` o `pe` (entropía de permutación):

| `seccion` | Filas |
| --- | --- |
| `cuantiles` | Por medida, fase y muestra (`nulo` = `observado`, `barajado` o `sustituto`): `p5`, `p50`, `p95` (rango más cercano) y `N` |
| `D` | Por medida, fase y nulo: `D`, `N`, `M` y `piso` |
| `rho` | Por medida, en `c`: el ρ contra cada columna (`estadistico` es su nombre) y `max_abs_rho` |
| `veredicto` | Por medida, en `c`: `sigue` o `retirada` según la regla del script |
| `discrecion` | Por fase medida, `medida` = `ceros` (fracción de pasos iguales a cero) o `distintos` (valores distintos de `d`), `nulo` = `observado`: `p5`, `p50` y `p95` |
| `excluidos` | Por fase: `overshoot_vacio` (`os_ticks = 0`), `bajo_minimo` (`n // k` bajo `--min-ticks`), `tope` (las que `--max-phases` no toma) y `nulas` (algún `F(s)` en 0 en el observado o en un nulo); y `evento_mes_anterior` |
| `muestras`, `config` | `N` de fases medidas por fase y los argumentos de la corrida (incluido `step`) |

Con la misma semilla, los mismos archivos y los mismos argumentos el CSV es idéntico byte a byte: por eso el
costo (que depende del reloj) no va al CSV.

**La salida.** Una línea por mes en cuanto lo cierra (`mes <mes>: fases_c=… fases_os=… saltadas …`), las
fases saltadas en total, el costo de cada medida sobre la serie observada (µs por punto y ms por fase), la
tabla, la ruta del CSV, una línea `complexity probe os: …` con los `D` y el piso de la fase `os` y, como
**última línea**: `complexity probe: theta=… meses=… fases_c=… fases_os=… ceros_c=… step=… D_hurst_sub=…
D_pe_sub=… D_hurst_bar=… D_pe_bar=… piso_c=… rho_hurst=… rho_pe=… us_hurst=… us_pe=… pared_s=…
veredicto_hurst=… veredicto_pe=…`. `sub` es el sustituto y `bar` el barajado; los `D_*`, `piso_c` y `rho_*`
son los de la fase `c`; `ceros_c` es la mediana en `c` de la fracción de pasos iguales a cero; `us_*` son
microsegundos por punto. Un fallo imprime `FALLO …` y deja los `veredicto_*` en
`fallo`.

Código **0** si midió; **1** si falta un archivo, la lectura falla, los archivos no cuadran entre sí o no
queda ninguna fase `c` medible; **2** por uso (θ o meses mal escritos, meses repetidos, `--step` bajo 1,
`--min-ticks` o `--window` bajo 128, `--nulls` bajo 1, `--max-phases` bajo 2, `--out` `gs://` fuera de `results/`).

**Memoria.** Los ticks se leen un row group a la vez (`agg_trade_id` y `price`) y los archivos por evento,
por lotes. El estado de una fase abierta es su ventana (a lo sumo `--window + 1` precios), que se libera al
cerrarla (solo se guarda un precio de cada `k` ticks); los nulos suman `--nulls` copias de la ventana por
tipo, transitorias.

**Cómo correrla.** Necesita `events.parquet` de L2, `summaries.parquet`, `path.parquet` y
`spectrum.parquet` de L3 del θ en cada mes, y el `consolidated.parquet` de L1 de cada mes. *Actions → Run
job*: `job` = `ops-script`, `script` = `gs://<proyecto>-ops/scripts/l3_complexity_probe.py` (la URI
completa), `args` = `--theta <θ> --months YYYY-MM,YYYY-MM`. Las corridas las lanza y aprueba el humano.

### `l3_tick_pairs.py`

Mide, sobre los **pares de ticks seguidos** de L1 (ITSC-433), cuántos comparten hora, de qué lado son y
hacia dónde se mueve el precio entre uno y otro. Para cada mes de `--months` lee del
`consolidated.parquet` `agg_trade_id`, `price`, `is_buyer_maker` y `transact_time`, un row group a la
vez y en una sola pasada; el par que une el último tick de un row group con el primero del siguiente
también cuenta. Mide el mes entero: no mira eventos ni fases, y no lleva veredicto. **No importa
ninguna capa** (una importación cambiaría `uv.lock`) y abre cada archivo por su ruta completa, por la
[trampa del 403](#la-trampa-del-403-por-prefijo).

El apply del stack `ops` lo publica en `scripts/`; verifica con
`gcloud storage ls gs://<proyecto>-ops/scripts/l3_tick_pairs.py`.

| `args` | Efecto |
| --- | --- |
| `--months 2023-03,2026-08` | Obligatorio: la lista de meses `YYYY-MM`, sin repetidos |
| `--landing-root` | Otra raíz de L1, también local con la misma disposición hive (por defecto `gs://<proyecto>-landing/l1`) |
| `--provider`, `--market`, `--asset` | Otra serie (por defecto `binance`, `spot`, `BTCUSDT`) |
| `--out` | Otra ruta del CSV; una ruta que termina en `/` es un directorio |

**Qué significa cada medida.** Un par es un tick y el siguiente. `is_buyer_maker` verdadero es que el
agresor vendió (`venta`); falso, que compró (`compra`). El precio se compara en enteros exactos (el
`decimal128(18, 8)` sin escalar).

| Medida | Significado |
| --- | --- |
| `ticks`, `pares` | Los ticks del mes y sus pares (`ticks − 1`) |
| `espera_cero` | Pares con la misma `transact_time` |
| `mismo_ms` | Pares en el mismo milisegundo (`transact_time // 1000`); incluye los de `espera_cero`. Hasta 2023 L1 viene de milisegundos convertidos a µs y las dos medidas coinciden |
| `frac_cero`, `frac_mismo_ms` | `espera_cero` y `mismo_ms` sobre `pares` |
| `frac_escalera_cero`, `frac_escalera_ms` | De los pares de su conjunto (`espera_cero` o `mismo_ms`), la fracción del mismo lado con el precio en el sentido del lado: `compra→compra` y `sube`, o `venta→venta` y `baja` |
| `reversion` | De los cambios de precio distintos de cero, tomados en orden y saltando los ceros, la fracción cuyo signo es contrario al del anterior (el signo se arrastra entre row groups) |
| `autocorr_1` | Autocorrelación de un rezago del cambio de precio sobre todos los pares: Σ (dᵢ − m)(dᵢ₊₁ − m) / Σ (dᵢ − m)², con m la media de todos los cambios. Va en float64; los conteos son exactos |
| `<conjunto>.<transición>.<cambio>` | Una celda de la tabla de pares: `conjunto` es `todos`, `cero` (los pares de `espera_cero`) o `ms` (los de `mismo_ms`); `transición`, `compra_compra`, `compra_venta`, `venta_compra` o `venta_venta` (lado del tick previo y del siguiente); `cambio`, `baja`, `igual` o `sube`. Doce celdas por conjunto, 36 por mes |

Una fracción sin denominador sale vacía en el CSV y `-` en el log: un mes de un solo tick, o un conjunto
sin pares. `autocorr_1` también sale así si todos los cambios de precio son iguales (varianza cero).

**El CSV** (`l3_tick_pairs.csv`, en `results/<ejecución>/`) tiene el encabezado `mes,medida,valor` y,
por cada mes medido, una fila por medida (en el orden de la tabla) y una por celda de las tres tablas.

**La salida.** Una línea por mes en cuanto lo cierra (`mes <mes>: ticks=… pares=… espera_cero=…
mismo_ms=… frac_cero=… frac_mismo_ms=… frac_escalera_cero=… frac_escalera_ms=… reversion=…
autocorr_1=… pared_s=…`), seguida de las doce líneas de su tabla de pares (`todos`, `cero` y `ms`, con
las cuentas de `baja`, `igual` y `sube` por transición); al final, la ruta del CSV y, como **última
línea**: `tick pairs: meses=… ticks=… pared_s=…`, con los meses medidos y la suma de sus ticks. Un mes
que no se puede medir imprime `FALLO mes <mes>: …` y la corrida sigue con el siguiente.

**Códigos:** **0** si midió todos los meses; **1** si falta el `consolidated.parquet` de un mes, la
lectura falla, `agg_trade_id` no crece o `transact_time` decrece; **2** por uso (`--months` ausente,
mal escrito o con repetidos, sin `--landing-root` ni `OPS_RESULTS_URI`, `--out` `gs://` fuera de
`results/`). Si el CSV no se puede escribir, sale con **0** y lo avisa en el log con `no se guardó la
tabla en …`. Solo lee; lo único que escribe es el CSV.

**Memoria.** Un row group a la vez, con sus cuatro columnas; de un row group al siguiente solo se
conserva el último tick. Las tablas y los acumuladores son unos pocos números por mes: el pico es
O(row group), no O(mes).

**Cómo correrla.** *Actions → Run job*: `job` = `ops-script`, `script` =
`gs://<proyecto>-ops/scripts/l3_tick_pairs.py` (la URI completa), `args` = `--months
YYYY-MM,YYYY-MM`. Las corridas las lanza y aprueba el humano.

### `l3_overshoot_census.py`

Cuenta qué tan largo es el overshoot de cada evento **en veces umbral** (ITSC-443). Ese número es `osv`
de la vista `derived`: `abs(extreme_price − confirm_price) / (reference_price × theta)`. El script no crea
ningún indicador: reparte los eventos en 25 tramos de `osv` y guarda tablas pequeñas. Dibujar va aparte
(los mapas umbral × mes los hace el arquitecto en el tablero). **No lee L3 ni ticks:** solo
`events.parquet` de L2, un row group a la vez y con siete columnas (`reference_price`, `confirm_price`,
`extreme_price`, `confirm_time`, `confirm_agg_trade_id`, `extreme_agg_trade_id` y `direction`). No importa
ninguna capa y abre cada archivo por su ruta completa, por la
[trampa del 403](#la-trampa-del-403-por-prefijo). `ops-script` ya lee L2 y ya crea objetos bajo
`analysis/` de viz: no pide permisos nuevos.

1. Comprueba que el script está publicado (el apply del stack `ops` lo sube tras el merge):
   `gcloud storage ls gs://<proyecto>-ops/scripts/l3_overshoot_census.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l3_overshoot_census.py
   args   = --cost 0.00200200 --fee 0.00100000
   ```

   `--cost` y `--fee` son **obligatorios y no tienen valor por defecto**: se validan `0 < valor < 1` y
   exactos a 8 decimales (un `0.123456789` o un `1e-3` sale con código 2). `--cost` es la fracción del
   precio de confirmación que el extremo debe superar para cubrir el costo (la regla de L2e);
   `--fee`, la comisión por lado. Sin más `args` lee todo el histórico de L2 y deja:

   ```text
   gs://<proyecto>-viz/analysis/l3/provider=binance/market=spot/asset=BTCUSDT/overshoot-census/<desde>_<hasta>/
   ├── weekly.parquet
   ├── monthly.parquet
   ├── files.parquet
   └── meta.json
   ```

   | Argumento | Para qué |
   |---|---|
   | `--from YYYY-MM`, `--to YYYY-MM` | Meses, ambos incluidos. Por defecto, del primer al último mes con `events.parquet` |
   | `--sample` | Nombre de la subcarpeta. Por defecto `<desde>_<hasta>`, los meses del rango |
   | `--readers N` | `(θ, mes)` leídos a la vez (8 por defecto) |
   | `--min-theta <fracción>` | Solo los θ del catálogo **estrictamente mayores** (`0 ≤ valor < 1`); sin él, todos. La ficha trae `min_theta`. Con `0.002`, un θ de `0.00200000` queda fuera y uno de `0.00209867` entra |
   | `--analysis-root` | Raíz de la salida (`gs://<proyecto>-viz/analysis` por defecto; también una ruta local) |
   | `--catalog`, `--events-root` | Catálogo y raíz de L2, para correr en local. `--l3-root` se acepta por compatibilidad con `l3_duration_census.py` y no se usa |
   | `--provider`, `--market`, `--asset` | La serie (binance, spot, BTCUSDT) |

   **Corrida con el neto tras el costo (ITSC-446).** La carpeta `2017-08_2026-10` de ITSC-443 ya tiene
   ficha y el script no pisa: la corrida nueva usa otro nombre.

   ```text
   script = gs://<proyecto>-ops/scripts/l3_overshoot_census.py
   args   = --cost 0.00200200 --fee 0.00100000 --sample 2017-08_2026-10_net --min-theta 0.002
   ```

   Las columnas que ya existían deben igualar, casilla por casilla en los θ que entran, a las de
   `2017-08_2026-10`, en `weekly`, `monthly` y `files`.

   **No pisa.** Si el destino ya tiene `meta.json`, sale con 2 antes de leer: elige otro `--sample`.

   **Cuánto tarda.** No está medido en la nube. Lee un archivo por (θ, mes) y siete columnas, menos que
   el censo de duración (tres archivos), y el cómputo por row group es aritmética de columnas. El job
   vence a los 3.600 s: si no alcanza, lánzalo por tramos de meses con `--from` y `--to` (cada tramo en
   su `--sample`). Las llaves (semana o mes, dirección) no dependen del archivo, así que dos tramos se
   suman; el par de eventos que une el último mes de un tramo con el primero del siguiente no se cuenta.
   El `pared_s` de la última línea es el dato para la próxima vez.

3. Lee el log: una línea por θ al cerrarlo
   (`θ=… archivos=… faltantes=… events=… no_os=… ge_cost=… ge_fee=… osv_mismatch=… chain_pairs=… same_dir_pairs=…`),
   las rutas escritas y, como última línea:

   ```text
   overshoot census: thetas=<θ con archivo> archivos=<leídos> faltantes=<sin events.parquet o ilegibles> eventos=<total> pared_s=<segundos>
   ```

4. **Cómo saber que terminó bien.** Las tres condiciones juntas:

   - `meta.json` existe (se escribe de última: si falta, la corrida se cortó; borra la carpeta a mano o
     usa otro `--sample`) y el código de salida es 0.
   - `faltantes` es 0, o los de `meta.json` → `missing_files` se explican (un mes sin `events.parquet`,
     un archivo ilegible con su motivo).
   - Ninguna línea `ALERTA same_dir_pairs=…`: en `files.parquet`, `same_dir_pairs` debe sumar 0, porque
     los eventos de un θ alternan subida y bajada. Si no es 0, se reporta y no se interpreta nada que
     dependa de la alternancia. Mira también `osv_mismatch`: debe ser 0.

   El script se niega a escribir la ficha, y sale con 1, si las tres tablas no suman lo mismo por θ o si
   los 25 tramos `b` de una fila no suman `events − no_os`, o si los `n` o los `p` de una fila no suman
   `ge_cost` (ITSC-446). Descarga los cuatro archivos y compártelos con el
   arquitecto.

**Qué trae cada tabla.** `weekly.parquet` trae una fila por (`theta`, `week`, `direction`) con `events`
mayor que cero; `week` es el lunes (UTC) de la semana de `confirm_time`. `monthly.parquet`, lo mismo por
(`theta`, `month`, `direction`), con `month` el día 1. **El mes es el de `confirm_time`, no el del
archivo:** en L2 un evento se guarda en el mes en que confirma el evento siguiente (ADR-L2-06). Por eso
`files.parquet` (una fila por archivo leído, también con cero eventos; `year` y `month` son los del
archivo) y `monthly` no coinciden mes a mes, aunque suman lo mismo por θ.

| Columna | Qué es |
|---|---|
| `direction` | `1` subida, `−1` bajada |
| `events`, `no_os` | Eventos, y los **sin overshoot** (`extreme_agg_trade_id` = `confirm_agg_trade_id`) |
| `ge_cost` | Eventos con `extreme_price ≥ confirm_price × (1 + cost)` en una subida, o `extreme_price ≤ confirm_price × (1 − cost)` en una bajada. Decimal exacto |
| `ge_fee` | Eventos con `extreme_price × (1 − fee) ≥ confirm_price × (1 + fee)` en una subida, o `extreme_price × (1 + fee) ≤ confirm_price × (1 − fee)` en una bajada. Decimal exacto |
| `osv_sum`, `osv_sq_sum` | Σ `osv` y Σ `osv²` de todos los eventos; uno sin overshoot aporta 0 |
| `net_osv_sum` | Σ (`osv − cost × confirm_price / (reference_price × theta)`) de todos los eventos |
| `b00` … `b24` | Eventos con overshoot por tramo de `osv` |
| `n00` … `n24` | Eventos con `ge_cost` por tramo del **neto** en veces umbral (ITSC-446) |
| `p00` … `p07` | Eventos con `ge_cost` por tramo del **neto** en fracción del precio de confirmación (ITSC-446) |
| `osv_mismatch` (solo `files`) | Eventos con overshoot y `osv` = 0, o sin overshoot y `osv` > 0 |
| `chain_pairs`, `same_dir_pairs` (solo `files`) | Pares de eventos seguidos del mismo θ en orden de `confirm_agg_trade_id`, y los de la misma dirección. El último evento de un mes hace par con el primero del siguiente y se cuenta en el archivo del segundo; si falta un mes entre los dos, no hay par |

**Los tramos.** El tramo es el número de bordes menores o iguales que `osv`, con el borde inferior
incluido: `0,01; 0,02; 0,03; 0,05; 0,075; 0,1; 0,15; 0,2; 0,25; 0,3; 0,4; 0,5; 0,6; 0,75; 1; 1,25; 1,5; 2;
2,5; 3; 4; 5; 7,5; 10` (24 bordes, 25 tramos; el 0 es todo lo que queda por debajo de 0,01). Se asigna
con comparación exacta en decimal (`abs(extreme_price − confirm_price) ≥ borde × reference_price × theta`),
nunca en `float`, así que un `osv` de justo 0,5 cae en el tramo 12 y uno a 10⁻⁸ por debajo, en el 11. Los
tramos solo cuentan eventos con overshoot: en cada fila suman `events − no_os`.

**El neto tras el costo (ITSC-446).** Los tramos `b` son del recorrido bruto y el costo cae en medio de
un tramo, así que no responden cuánto queda después de pagarlo. Por evento, exacto en decimal y sin
`float`: en una subida `net = extreme_price − confirm_price × (1 + cost)`; en una bajada
`net = confirm_price × (1 − cost) − extreme_price`. `net ≥ 0` es lo mismo que `ge_cost`, y solo esos
eventos se clasifican (el neto sale `decimal128(30, 16)`; con precios de hasta 126 000 no desborda). Dos tramos,
ambos con el borde inferior incluido:

- `n00` … `n24`: el número de bordes `e` de `osv` con `net ≥ e × reference_price × theta`. Los 24 bordes
  son los de arriba (`n00` es el neto menor que 0,01 umbrales).
- `p00` … `p07`: el número de bordes `q` con `net ≥ q × confirm_price`, con `q` en `0,0005; 0,001; 0,002;
  0,003; 0,005; 0,01; 0,02` (de 0,05 % a 2 % del precio de confirmación). Sirve para comparar filas de
  distinto θ en la misma moneda: demora y deslizamiento son una fracción del precio, no del umbral.

En cada fila, `n00 + … + n24` y `p00 + … + p07` igualan `ge_cost`. Un evento con neto mayor o igual que
`k` umbrales nunca supera a los de `ge_cost` ni a los de `osv ≥ k`. La ficha añade `net_edges` (los 24
bordes), `net_bins` (25), `price_edges` (los 7) y `price_bins` (8). Sigue siendo un techo: no dice
cuánto pierden los que no llegan (eso lo mide `l2_exit_entry_census.py`).

**Cómo se leen (para el tablero).** Existencia: `(events − no_os) / events`. Calidad con `k`: eventos con
`osv ≥ k` (la suma de los tramos desde `k`, un borde) sobre `events − no_os`; «el costo» es
`ge_cost / (events − no_os)`. Resumen: el producto de las dos. Una casilla con menos de 100 eventos no
se lee. **`ge_cost` y `ge_fee` son techos:** suponen entrar en la confirmación y salir en el extremo
exacto, no son una ventaja operable. Cuando exista `breakeven.parquet` (ITSC-441) con el mismo `cost`,
su conteo de `be_reached` debe igualar a `ge_cost`.

**Memoria.** Un row group a la vez, con siete columnas. Un archivo deja solo sus conteos (unas cuantas
semanas, meses y tramos); el hilo principal los suma por θ y, al cerrarlo, los pasa a columnas Arrow: el
estado crece con las filas de salida, no con los eventos.

**En local.** `uv run layers/ops_tools/scripts/l3_overshoot_census.py --cost 0.002002 --fee 0.001
--catalog <thetas.yaml> --events-root <raíz L2 hive> --analysis-root /tmp/analysis --from 2023-03 --to 2023-04`.
Las pruebas: `uv run pytest layers/ops_tools/tests/test_l3_overshoot_census.py`.

### `l2_exit_entry_census.py`

Responde, sin entrenar nada, si lo que se conoce **en la confirmación** cambia el resultado de dos usos del
final del overshoot (ITSC-445): **salir** a tiempo habiendo entrado en la confirmación `C`, o **entrar** en el
extremo `E`, contra el evento. Agrupa los eventos por tres variables y guarda, por grupo, conteos y sumas. Solo
cuenta y suma: no ajusta, no predice y no dibuja; la lectura la hace el arquitecto y no va al repo. **No lee L3
ni ticks:** solo `events.parquet` de L2, un row group a la vez y con ocho columnas. No tiene `--cost` ni `--fee`:
los costos se restan al leer, de las sumas y de los conteos. Abre cada archivo por su ruta completa, por la
[trampa del 403](#la-trampa-del-403-por-prefijo); `ops-script` ya lee L2 y ya crea objetos bajo `analysis/` de
viz, así que no pide permisos nuevos.

1. Comprueba que el script está publicado (el apply del stack `ops` lo sube tras el merge):
   `gcloud storage ls gs://<proyecto>-ops/scripts/l2_exit_entry_census.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l2_exit_entry_census.py
   args   = --min-theta 0.002
   ```

   `--min-theta 0.002` lee solo los θ del catálogo **estrictamente mayores** que 0,2 %: el análisis no usa los
   demás y son el 99,16 % de los eventos. Sin él, la corrida completa se proyecta en 58 a 63 minutos (0,30 M
   eventos/s medidos en 4 núcleos, contra 0,83 M/s de `l3_overshoot_census.py`), sin margen frente al tope de
   3.600 s del job. Sin `args` lee todos los θ y todo el histórico de L2. Deja:

   ```text
   gs://<proyecto>-viz/analysis/l2/provider=binance/market=spot/asset=BTCUSDT/exit-entry-census/<desde>_<hasta>/
   ├── groups.parquet
   ├── files.parquet
   └── meta.json
   ```

   Los argumentos son los de `l3_overshoot_census.py`, sin `--cost` ni `--fee`: `--from` y `--to` (meses),
   `--sample`, `--readers` (θ leídos a la vez, 8 por defecto), `--analysis-root`, `--catalog`, `--events-root`,
   `--l3-root` (se acepta y no se usa) y `--provider`, `--market`, `--asset`. Más uno propio: `--min-theta
   <fracción>` (0 ≤ valor < 1; fuera de ese rango sale con 2). `meta.json` guarda `min_theta` (nulo si no se
   pasó) y en `thetas`, solo los θ que entraron. **No pisa:** si el destino ya tiene
   `meta.json`, sale con 2 antes de leer; elige otro `--sample`.

   **Cuánto tarda.** No está medido en la nube. Cada θ es una cadena que se lee en orden, un archivo tras otro,
   porque el resultado de un evento depende del siguiente y su variable `prev_osv`, del anterior: el paralelismo
   es **por θ**, no por mes, y el θ con más eventos manda el tiempo. El job vence a los 3.600 s: si no alcanza,
   lánzalo por tramos de meses con `--from` y `--to` (cada tramo en su `--sample`). Las llaves
   (θ, año, dirección, variable, tramo) no dependen del archivo, así que dos tramos se suman; el par que une el
   último mes de un tramo con el primero del siguiente no se cuenta (su evento queda sin siguiente y el otro, sin
   anterior, tramo 26). El `pared_s` de la última línea es el dato para la próxima vez.

3. Lee el log: una línea por θ al cerrarlo
   (`θ=… archivos=… faltantes=… events=… no_os=… chain_pairs=… celdas=…`), las rutas escritas y, como última línea:

   ```text
   exit-entry census: thetas=<θ con archivo> archivos=<leídos> faltantes=<sin events.parquet o ilegibles> eventos=<total> pared_s=<segundos>
   ```

4. **Cómo saber que terminó bien.** Las tres condiciones juntas:

   - `meta.json` existe (se escribe de última: si falta, la corrida se cortó; borra la carpeta a mano o usa otro
     `--sample`) y el código de salida es 0.
   - `faltantes` es 0, o los de `meta.json` → `missing_files` se explican (un mes sin `events.parquet`, un archivo
     ilegible con su motivo).
   - Los cruces con las sondas hermanas (los hace el arquitecto al leer): por θ, año y dirección, `events` y
     `no_os` de `groups` (`var` 0) igualan a la tabla mensual de `l3_overshoot_census.py` sumada por año, y
     `osv_sum` coincide salvo redondeo de coma flotante. Con `l2_window_daily.py` el cruce es más débil, porque
     este script no lee `reference_agg_trade_id` y empareja aunque la cadena de L2 se rompa, no corta el par en un
     mes sin eventos y, con `--to`, no lee el mes siguiente: solo sin meses vacíos y sin `--to`, `chain_pairs` por
     θ de `files` es igual a `pairs` + `chain_breaks` de `l2_window_daily.py`, y `follow_sum` coincide (salvo
     redondeo) únicamente si `chain_breaks` es 0.

   El script se niega a escribir la ficha, y sale con 1, si por θ y por (año, dirección) los tramos de una
   variable no suman el total (`var` 0) en `events`, `no_os` y `with_next`; si `groups` y `files` no suman lo
   mismo en `events` y `no_os`; o si `with_next` no es igual a la suma de `chain_pairs` (un evento tiene siguiente
   exactamente cuando hay un par). Descarga los tres archivos y compártelos con el arquitecto.

**Qué trae cada tabla.** `groups.parquet`: una fila por (`theta`, `year`, `direction`, `var`, `bin`) con `events`
mayor que cero. `year` es el año UTC de `confirm_time`, **no el del archivo** (en L2 un evento se guarda en el mes
en que confirma el evento siguiente, ADR-L2-06) y `direction`, 1 subida o −1 bajada. `var` 0 es el total sin
agrupar (`bin` 0); `var` 1, 2 y 3 son las tres variables de abajo. `files.parquet`: una fila por archivo leído,
también con cero eventos: `theta`, `year` y `month` (los del archivo), `events`, `no_os` y `chain_pairs` (el par
se cuenta en el archivo del segundo evento).

Con R, C y E los precios de referencia, confirmación y extremo, `d` la dirección y θ el umbral:

| `var` | Variable | Tramo (decimal exacto, nunca `float`) |
|---|---|---|
| 1 | `excess` = `abs(C − R) / (R·θ) − 1` | Bordes 0,001; 0,01; 0,02; 0,05; 0,1; 0,25; 0,5; 1: tramos 0 a 8 |
| 2 | `c_span` = `confirm_time − reference_time` (µs) | 0 si vale 0; si no, 1 más los bordes de `l2_event_census.py` (29) que alcanza: 1 a 30 |
| 3 | `prev_osv`, el `osv` del evento anterior del mismo θ | 0 si el anterior no tuvo overshoot; si lo tuvo, 1 más el tramo de `l3_overshoot_census.py` (24 bordes): 1 a 25; 26 si no hay anterior |

| Columna | Qué es |
|---|---|
| `events`, `no_os`, `with_next` | Eventos; sin overshoot (`extreme_agg_trade_id` = `confirm_agg_trade_id`); con evento siguiente |
| `osv_sum`, `osv_sq_sum` | Σ `osv` y Σ `osv²`, con `osv` = `abs(E − C) / (R·θ)` |
| `ga_sum`, `ga_sq_sum` | Caso A, salir: `ga` = `d·(E − C) / (C·θ)`, entrar en `C` y salir en `E` |
| `follow_sum`, `follow_sq_sum` | `follow` = `d·(C′ − C) / (C·θ)`: salir en la confirmación siguiente |
| `b1_sum`, `b1_sq_sum` | Caso B, entrar: `b1` = `−d·(C′ − E) / (E·θ)`, entrar en `E` contra el evento y salir en `C′` |
| `b2_sum`, `b2_sq_sum` | `b2` = `−d·(E′ − E) / (E·θ)`: salir en `E′` |
| `fill_k05`, `fill_k1`, `fill_k2` | Eventos con siguiente que alcanzan el nivel `P` = `C·(1 + d·k·θ)`, con k = 0,5, 1 y 2 (`d·(E − C) ≥ k·C·θ`, decimal exacto) |
| `a_<k>_sum`, `a_<k>_sq_sum` | `a_k` = `k` si se alcanza el nivel; si no, `follow`. Solo eventos con siguiente |
| `b_<k>_sum`, `b_<k>_sq_sum` | `b_k` = `−d·(C′ − P) / (P·θ)` si se alcanza; si no, no hay operación (suma 0 y no cuenta en `fill_<k>`) |

**El último evento de la serie de un θ** (y el anterior a un mes faltante) cuenta en `events`, `no_os`, `osv` y
`ga`, pero no en `with_next` ni en nada que use `C′` o `E′`. Los promedios salen así: `a_<k>` =
`a_<k>_sum / with_next`; `b_<k>` = `b_<k>_sum / fill_<k>`; `follow`, `b1` y `b2`, su suma sobre `with_next`; `ga` y
`osv`, sobre `events`. El error estándar sale de la suma y de la suma de cuadrados. **Son resultados en el papel:**
precios de confirmación, sin corrimiento ni costos; no son una ventaja operable.

**Memoria.** Un row group a la vez, con ocho columnas, más el evento que espera a su siguiente y su tramo de
`osv`. El estado de un θ son sus celdas de salida (año × dirección × tramos), no los eventos: crece con las filas
de salida. Un archivo es todo o nada: sus celdas entran a la cadena solo si se leyó entero y cuadra.

**En local.** `uv run layers/ops_tools/scripts/l2_exit_entry_census.py --catalog <thetas.yaml> --events-root
<raíz L2 hive> --analysis-root /tmp/analysis --from 2023-03 --to 2023-04`. Las pruebas:
`uv run pytest layers/ops_tools/tests/test_l2_exit_entry_census.py`.

### `l3_event_table.py`

Arma **la tabla ancha de eventos** (ITSC-454): una fila por evento con todas las columnas de L2 y de las cuatro
familias de L3, para trabajar con ellas fuera del lago. Solo une y copia: no calcula ningún indicador, no convierte
ningún tipo, no redondea y no decide nada. Cada archivo se abre por su ruta completa, por la
[trampa del 403](#la-trampa-del-403-por-prefijo); `ops-script` ya lee L2 y L3 y ya crea objetos bajo `analysis/` de
viz, así que no pide permisos nuevos.

1. Comprueba que el script está publicado (el apply del stack `ops` lo sube tras el merge):
   `gcloud storage ls gs://<proyecto>-ops/scripts/l3_event_table.py`.

2. Lanza *Actions → Run job* (rama `main`) con `job` = `ops-script`:

   ```text
   script = gs://<proyecto>-ops/scripts/l3_event_table.py
   args   = --min-theta 0.0109 --from 2017-08 --to 2026-10
   ```

   `--min-theta 0.0109` lee solo los θ del catálogo **estrictamente mayores** que 1,09 % (13 θ). Sin `args` lee todos
   los θ y todo el histórico de L2. Deja:

   ```text
   gs://<proyecto>-viz/analysis/l3/provider=binance/market=spot/asset=BTCUSDT/event-table/<desde>_<hasta>/
   ├── theta=<θ>/year=<YYYY>/table.parquet
   ├── files.parquet
   └── meta.json
   ```

   Los argumentos son los de `l3_duration_census.py` más `--min-theta <fracción>` (0 ≤ valor < 1; fuera de ese rango
   sale con 2): `--from` y `--to` (meses), `--sample`, `--readers` (θ procesados a la vez, uno por lector, 8 por
   defecto; los meses de un θ van en orden), `--analysis-root`, `--catalog`, `--events-root`, `--l3-root` y
   `--provider`, `--market`, `--asset`. **No pisa:** si el destino ya tiene `meta.json`, sale con 2 antes de leer; la
   cuenta de `ops-script` solo crea objetos, así que una corrida que falló no se reescribe: se relanza con otro
   `--sample`.

   **Cuánto tarda.** Una lectura por archivo: 13 θ × 111 meses × 5 archivos son 7.215. ITSC-446 leyó 2.886 archivos en
   232,6 s con 8 lectores (0,645 s de lector por archivo, con cálculo incluido); 13 θ en 8 lectores son dos tandas de
   unos 358 s, es decir, unos 12 minutos contra el tope de 3.600 s del job. Cada partición se recorre dos veces
   (primero las claves, después las columnas), pero la primera lee solo dos columnas por archivo. Si no alcanza, lánzalo por
   tramos con `--from` y `--to`, cada uno en su `--sample`.

3. Lee el log: una línea por θ al cerrarlo (`θ=… particiones=… faltantes=… filas=… no_os=… tablas=…`), una línea
   `FALLO θ=… <mes>: <motivo>` por cada partición que no cumple, las rutas escritas y, como última línea:

   ```text
   event table: thetas=<θ con partición leída> particiones=<leídas> faltantes=<sin events.parquet o que no cumplen> filas=<total> pared_s=<segundos>
   ```

4. **Cómo saber que terminó bien.** Las tres condiciones juntas:

   - `meta.json` existe (se escribe de última: si falta, la corrida se cortó; usa otro `--sample`) y el código de
     salida es 0.
   - `faltantes` es 0, o los de `meta.json` → `missing_files` se explican (un mes sin `events.parquet`, una familia
     ausente, ilegible o que no cuadra, cada una con su motivo).
   - Las filas de las tablas, la suma de `events` de `files.parquet` y las filas de la ficha son el mismo número, también
     por θ. El script se niega a escribir `files.parquet` y la ficha, y sale con 1, si no cuadra.

   Descarga la carpeta de salida y guarda una copia: la tabla del lago actual queda como referencia para comprobar el
   lago que se reconstruya después. Comparte con el arquitecto la ficha, `files.parquet` y las tablas de 2022 a 2026.

**Qué trae cada archivo.**

- `theta=<θ>/year=<YYYY>/table.parquet`: las filas de las particiones de ese año, en orden de mes, con un row group de
  salida por row group de entrada y ZSTD. **El año es el de la partición** (`file_year`), no el de `confirm_time`:
  en L2 un evento se guarda en el mes en que confirma el evento siguiente (ADR-L2-06). Solo existe si el año tiene
  al menos una fila. Dentro de un θ, `confirm_agg_trade_id` crece estrictamente de principio a fin, también entre
  meses y entre años.
- `files.parquet`: una fila por partición leída, también con cero filas: `theta` (texto), `year`, `month`, `events` y
  `no_os` (filas con `extreme_agg_trade_id` = `confirm_agg_trade_id`).
- `meta.json`: script, versión de ops_tools, ejecución, fecha, rango de meses, θ pedidos y leídos, las 82 columnas con
  su tipo, filas totales y por θ, tablas escritas con sus filas, faltantes con su motivo y segundos de pared.

**Las 82 columnas**, en este orden y con los nombres, tipos y nulos del lago (el contrato está en
[`docs/data-contracts.md`](../data-contracts.md), «Salida Parquet de L2» y «Salida Parquet de L3»; el script declara
las 80 columnas del lago y una prueba las compara con el contrato):

| Columnas | Cuántas | Origen |
|---|---|---|
| `reference_price` … `theta` | 11 | `events.parquet` de L2, en su orden |
| `c_ticks` … `confirm_instant_price_worst` | 17 | `summaries.parquet`, sin `theta` ni `confirm_agg_trade_id` |
| `c_realized_var` … `c_t75` | 13 | `path.parquet`, ídem |
| `c_slope` … `ev_jump_share` | 9 | `fit.parquet`, ídem |
| `c_fourier_band_1` … `os_energy_loc` | 30 | `spectrum.parquet`, ídem |
| `file_year` (int16), `file_month` (int8) | 2 | El año y el mes de la partición |

**La unión es por posición y se verifica antes de copiar.** Los cinco archivos de una partición deben tener el esquema
del contrato, los mismos row groups y las mismas filas; y en cada row group, `theta` y `confirm_agg_trade_id` de cada
familia deben igualar a los de `events`, fila por fila. La clave de `events` debe crecer estrictamente, también por
encima de la última clave del mes anterior del mismo θ. Una partición del rango sin `events.parquet`, o con una familia
ausente, ilegible, con otro esquema o que no cumple lo anterior, **no deja ninguna fila** y queda en `missing_files` con su
motivo; el script sigue con las demás. Un fallo al escribir una tabla no es un faltante: la corrida sale con 1. Tampoco lo
es una lectura que falla al copiar (la segunda pasada) cuando la partición ya escribió filas, por ejemplo una página
corrupta o un error transitorio de GCS a mitad de un archivo: esas filas no se pueden retirar, así que la corrida sale con
1, sin `meta.json`, con el motivo `θ=… <mes>: falló a medias tras N filas escritas`. Las tablas de ese destino no sirven:
relanza con otro `--sample`. El esquema que se compara incluye si la columna admite nulos.

**Memoria.** Un row group a la vez por θ: cinco row groups de entrada y el escritor del año en curso. El pico no crece con el
mes ni con el año.

**En local.** `uv run layers/ops_tools/scripts/l3_event_table.py --catalog <thetas.yaml> --events-root <raíz L2 hive>
--l3-root <raíz L3 hive> --analysis-root /tmp/analysis --min-theta 0.0109 --from 2024-12 --to 2025-01`. Las pruebas:
`uv run pytest layers/ops_tools/tests/test_l3_event_table.py`.

### La trampa del 403 por prefijo

La service account de `ops-script` lee `l1/`, `l2/`, `l3/` y `viz/tiles/` con
condiciones IAM por prefijo. `pyarrow.dataset.dataset("gs://<bucket>/l3")` (o
`pq.read_table` sobre un prefijo) pide primero el **objeto** `l3` sin barra, y la
condición `startsWith("…/l3/")` lo niega: 403, aunque los archivos de abajo sean
legibles (run 38659287542 de `ops-script`). Los scripts evitan el problema:
**listan de forma recursiva** y **abren cada archivo por su ruta completa**. Un
script nuevo hace lo mismo; desde Cloud Shell, con tus credenciales, el 403 no
aparece.
