//! El motor de agregación de L3 (`dc_descriptors`) como clase Python.
//!
//! Aquí no hay lógica de agregación: solo conversión de buffers y de errores. Los ticks
//! del row group entran sin copia (el motor retiene el dueño del buffer hasta terminar
//! el row group), igual que las columnas de L2 de los eventos (`push_boundaries`, por
//! lotes; el motor retiene cada lote hasta que sus eventos cierran); los buffers de salida
//! los posee el motor y salen a Python por el protocolo de buffer, sin copia.

use crate::buffers::view;
use dc_descriptors::{
    BoundaryKind, Config, Engine as CoreEngine, EngineError, EventBatch, EventErrorKind, Family,
    KeyColumns, Region, RowGroupInput, SealedRowGroup, TickColumns, DEFAULT_BUDGET_TICKS,
};
use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::os::raw::{c_int, c_void};
use std::thread;

create_exception!(
    dc_pyo3,
    DescriptorError,
    PyValueError,
    "Un fallo del motor de L3. `kind` dice cuál; el resto de los atributos, dónde."
);

/// Un buffer de Python que el motor retiene mientras procesa un row group.
///
/// `owner` es el objeto que posee la memoria (un `memoryview` de un `Buffer` de Arrow) y
/// `ptr`/`len` su contenido. Soltarlo sin el GIL (desde un hilo del motor) es seguro:
/// PyO3 difiere el `decref` hasta la siguiente vez que Python corre.
struct Pinned {
    _owner: Py<PyAny>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: el puntero apunta a la memoria de `_owner`, que sigue viva mientras `Pinned`
// exista, y la memoria es inmutable (los buffers de Arrow lo son): leerla desde varios
// hilos es seguro. `Py<PyAny>` es `Send + Sync`.
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl AsRef<[u8]> for Pinned {
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: ver `Send for Pinned`; `ptr` es no nulo y cubre `len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// `(buffer, offset)` de una columna de ticks: el `memoryview` de bytes del `Buffer` de
/// Arrow y el `offset` del `Array`, en elementos (en bits para `is_buyer_maker`).
fn pin(column: &Bound<'_, PyAny>, offset: usize) -> PyResult<Region<Pinned>> {
    let buffer = PyBuffer::<u8>::get(column)?;
    let bytes = view(&buffer)?;
    let pinned = Pinned {
        _owner: column.clone().unbind(),
        ptr: bytes.as_ptr(),
        len: bytes.len(),
    };
    Ok(Region {
        buffer: pinned,
        offset,
    })
}

/// Un lote de filas consecutivas de `events.parquet` de L2 de un θ: sus diez columnas como
/// `(memoryview de bytes del Buffer de Arrow, offset del Array)`, del mismo largo `rows`.
/// Es cualquier objeto con estos atributos (la capa usa un `NamedTuple`).
#[derive(FromPyObject)]
struct PyBatch<'py> {
    rows: usize,
    reference: (Bound<'py, PyAny>, usize),
    confirm: (Bound<'py, PyAny>, usize),
    confirm_time: (Bound<'py, PyAny>, usize),
    extreme: (Bound<'py, PyAny>, usize),
    /// `int8`.
    direction: (Bound<'py, PyAny>, usize),
    /// `decimal128`.
    confirm_price: (Bound<'py, PyAny>, usize),
    extreme_price: (Bound<'py, PyAny>, usize),
    /// `decimal128`; el ancla de la fase de confirmación de la familia T.
    reference_price: (Bound<'py, PyAny>, usize),
    /// `int64`; el ancla en el tiempo de las fases de la familia A.
    reference_time: (Bound<'py, PyAny>, usize),
    /// `int64`; el cierre en el tiempo de las fases `os` y `ev` de la familia A.
    extreme_time: (Bound<'py, PyAny>, usize),
}

impl PyBatch<'_> {
    fn to_core(&self) -> PyResult<EventBatch<Pinned>> {
        EventBatch::new(
            self.rows,
            pin(&self.reference.0, self.reference.1)?,
            pin(&self.confirm.0, self.confirm.1)?,
            pin(&self.confirm_time.0, self.confirm_time.1)?,
            pin(&self.extreme.0, self.extreme.1)?,
            pin(&self.direction.0, self.direction.1)?,
            pin(&self.confirm_price.0, self.confirm_price.1)?,
            pin(&self.extreme_price.0, self.extreme_price.1)?,
            pin(&self.reference_price.0, self.reference_price.1)?,
            pin(&self.reference_time.0, self.reference_time.1)?,
            pin(&self.extreme_time.0, self.extreme_time.1)?,
        )
        .map_err(|e| to_py_error(e.into()))
    }
}

/// Una columna de un row group de salida sellado: bytes en el layout de Arrow que el
/// motor entrega con su dueño. Soporta el protocolo de buffer (`pyarrow.py_buffer`,
/// `memoryview`) sin copiar.
#[pyclass(frozen, module = "dc_pyo3")]
pub struct SealedColumn {
    data: Vec<u8>,
}

#[pymethods]
impl SealedColumn {
    /// # Safety
    /// Lo llama el intérprete con un `view` válido (el contrato de `bf_getbuffer`).
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("view es nulo"));
        }
        let data = &slf.get().data;
        // `PyBuffer_FillInfo` toma una referencia a `slf`, que queda viva hasta que el
        // consumidor suelta el buffer, y rechaza los pedidos de escritura (readonly = 1).
        let status = ffi::PyBuffer_FillInfo(
            view,
            slf.as_ptr(),
            data.as_ptr().cast_mut().cast::<c_void>(),
            data.len() as ffi::Py_ssize_t,
            1,
            flags,
        );
        if status == -1 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}

    fn __len__(&self) -> usize {
        self.data.len()
    }
}

const BOUNDARY_COLUMNS: [&str; 3] = [
    "reference_agg_trade_id",
    "confirm_agg_trade_id",
    "extreme_agg_trade_id",
];

/// Un evento ubicado en un row group: `(índice, (R, C, E), starts_before, ends_after)`.
type PyLocated = (u64, (usize, usize, usize), bool, bool);

/// Las cuentas de un θ: `(rows, closed_ticks, before_month, first_reference, last_extreme)`.
type PyStats = (u64, u64, u64, Option<i64>, Option<i64>);

/// El motor de agregación de L3: hilos nativos que consumen row groups de L1.
///
/// `thetas` son `round(θ × 10⁸)` en el orden en que se reportan los errores; `threads`
/// son los hilos nativos (por defecto, los núcleos disponibles); `schema` son las
/// columnas de datos de salida como `(nombre, bytes por valor, nulable)`, que el motor
/// comprueba contra las de su familia; `row_groups[t]` son las filas de cada row group de
/// salida del θ `t` (el esqueleto de L2 o, en `path` y `fit`, el de `summaries.parquet`);
/// `family` es `"summaries"` (por defecto), `"path"`, `"fit"`, `"spectrum"` o `"breakeven"`, `silence_us` el
/// umbral de silencio de `path` en µs (las demás no lo usan) y `budget_ticks` el presupuesto de
/// `spectrum`: un evento con `extreme_agg_trade_id − reference_agg_trade_id` mayor no guarda
/// retornos y su fila queda nula (las demás no lo usan). `cost` es el costo de `breakeven` como entero
/// en escala 10⁸ (`0,002` es `200_000`): el motor rechaza un valor fuera de `0 < cost < 10⁸` (las demás
/// no lo usan).
#[pyclass(module = "dc_pyo3")]
pub struct Engine {
    inner: Option<CoreEngine<Pinned>>,
    family: Family,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (thetas, schema, row_groups, threads=None, family="summaries", silence_us=0, budget_ticks=DEFAULT_BUDGET_TICKS, cost=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        thetas: Vec<i64>,
        schema: Vec<(String, usize, bool)>,
        row_groups: Vec<Vec<usize>>,
        threads: Option<usize>,
        family: &str,
        silence_us: i64,
        budget_ticks: u64,
        cost: i64,
    ) -> PyResult<Self> {
        let family = match family {
            "summaries" => Family::Summaries,
            "path" => Family::Path,
            "fit" => Family::Fit,
            "spectrum" => Family::Spectrum,
            "breakeven" => Family::Breakeven,
            other => {
                return Err(PyValueError::new_err(format!(
                    "la familia {other:?} no existe: summaries, path, fit, spectrum o breakeven"
                )))
            }
        };
        if silence_us < 0 {
            return Err(PyValueError::new_err("silence_us no puede ser negativo"));
        }
        let wanted: Vec<_> = family
            .columns()
            .iter()
            .map(|c| (c.name.to_owned(), c.bytes(), c.nullable))
            .collect();
        if schema != wanted {
            return Err(PyValueError::new_err(format!(
                "el esquema de salida no es el del motor: se recibió {schema:?} y el motor \
                 escribe {wanted:?}"
            )));
        }
        let threads = threads
            .or_else(|| thread::available_parallelism().ok().map(Into::into))
            .unwrap_or(1);
        let inner = CoreEngine::new(Config {
            thetas,
            threads,
            row_groups,
            family,
            silence_us,
            budget_ticks,
            cost,
        })
        .map_err(to_py_error)?;
        Ok(Self {
            inner: Some(inner),
            family,
        })
    }

    /// Agrega un lote de filas de L2 de los eventos del θ en la posición `theta`, detrás
    /// de los anteriores y sin copia. Vale antes y después de empezar los `push`: el lote
    /// de un evento debe llegar antes que el row group que lo toca (si no, `push` lanza
    /// `DescriptorError` de `kind` `input`, no espera). El motor suelta los buffers del
    /// lote en cuanto sus eventos y los anteriores cerraron (ver `needed`). Un θ sin eventos
    /// no necesita ninguno. El motor calcula solo dónde cae cada frontera en cada row
    /// group, con las comprobaciones del lector.
    fn push_boundaries(&self, theta: usize, batch: PyBatch<'_>) -> PyResult<()> {
        let batch = batch.to_core()?;
        self.engine()?
            .push_boundaries(theta, batch)
            .map_err(to_py_error)
    }

    /// El índice del primer evento del θ en la posición `theta` que no cerró: el motor ya
    /// soltó los lotes enteros anteriores. El orquestador lee L2 por delante de este índice,
    /// y no más.
    fn needed(&self, theta: usize) -> PyResult<u64> {
        self.engine()?.needed(theta).map_err(to_py_error)
    }

    /// Encola un row group de L1 y vuelve: el trabajo corre en los hilos del motor.
    ///
    /// `row_group_id` es el ordinal del row group entre los que entrega el lector
    /// (0, 1, 2, ...; pueden llegar en cualquier orden, pero un row group espera a que
    /// llegue el anterior). Cada columna de ticks es un `(memoryview de bytes del Buffer
    /// de Arrow, offset del Array)`: `ids` y `time` `int64`, `price` y `quantity`
    /// `decimal128` e `is_buyer_maker` booleano (offset en bits). El motor retiene los
    /// buffers hasta terminar el row group (ver `inflight`). `before_month` dice que el
    /// row group es de un mes anterior al de los eventos. Lanza `DescriptorError` de `kind`
    /// `input` si a algún θ le faltan fronteras que el row group toca (`push_boundaries`).
    #[pyo3(signature = (row_group_id, rows, ids, time, price, quantity, sold, before_month))]
    #[allow(clippy::too_many_arguments)]
    fn push(
        &self,
        row_group_id: u64,
        rows: usize,
        ids: (Bound<'_, PyAny>, usize),
        time: (Bound<'_, PyAny>, usize),
        price: (Bound<'_, PyAny>, usize),
        quantity: (Bound<'_, PyAny>, usize),
        sold: (Bound<'_, PyAny>, usize),
        before_month: bool,
    ) -> PyResult<()> {
        let engine = self.engine()?;
        let ticks = TickColumns::new(
            rows,
            pin(&ids.0, ids.1)?,
            pin(&time.0, time.1)?,
            pin(&price.0, price.1)?,
            pin(&quantity.0, quantity.1)?,
            pin(&sold.0, sold.1)?,
        )
        .map_err(|e| to_py_error(e.into()))?;
        engine
            .push(RowGroupInput {
                id: row_group_id,
                ticks,
                before_month,
            })
            .map_err(to_py_error)
    }

    /// Dónde caen en un row group las fronteras de los eventos del θ que lo tocan, sin
    /// empujarlo: `(índice del evento, (R, C, E), starts_before, ends_after)` por evento.
    /// Es lo que calcula un ítem de `push` (para probar y diagnosticar), con las fronteras
    /// que llegaron y no se soltaron. `prev_high` es el último id del row group anterior, o
    /// `None` en el primero. Lanza `DescriptorError`
    /// con `kind` `boundary` o `confirm_time` si el row group no cuadra con L2.
    #[pyo3(signature = (theta, rows, ids, time, prev_high=None))]
    fn locate(
        &self,
        theta: usize,
        rows: usize,
        ids: (Bound<'_, PyAny>, usize),
        time: (Bound<'_, PyAny>, usize),
        prev_high: Option<i64>,
    ) -> PyResult<Vec<PyLocated>> {
        let keys = KeyColumns::new(rows, pin(&ids.0, ids.1)?, pin(&time.0, time.1)?)
            .map_err(|e| to_py_error(e.into()))?;
        let located = self
            .engine()?
            .locate(theta, &keys, prev_high)
            .map_err(to_py_error)?;
        Ok(located
            .into_iter()
            .map(|at| {
                let [r, c, e] = at.positions;
                (at.index, (r, c, e), at.starts_before, at.ends_after)
            })
            .collect())
    }

    /// El siguiente row group de salida sellado, o `None`: `(theta, index, rows,
    /// columns, validity, null_count)`. `theta` es la posición del θ en `thetas` e
    /// `index` la del row group de salida; cada θ sale en orden de `index`. `columns` son
    /// las columnas de datos de la familia (`SealedColumn`, en el orden del esquema).
    ///
    /// En `summaries` (18 columnas) `validity` es el mapa de bits de las filas con
    /// overshoot, o `None` si todas lo tienen. En `path` (14 columnas), `fit` (10) y `spectrum`
    /// (29) `validity` es una lista con una entrada por columna: `(mapa de bits, nulos)` si la
    /// columna tiene nulos y `None` si no (también si no es nulable), y `null_count` suma los
    /// nulos. `spectrum` agrega un séptimo elemento: los eventos del row group sobre el
    /// presupuesto, `(confirm_agg_trade_id, ticks)` en orden de evento.
    fn pop_sealed<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(sealed) = self.engine()?.pop_sealed().map_err(to_py_error)? else {
            return Ok(None);
        };
        let SealedRowGroup {
            theta,
            index,
            rows,
            columns,
            validity,
            null_count,
            masks,
            over_budget,
        } = sealed;
        let columns = columns
            .into_iter()
            .map(|data| Py::new(py, SealedColumn { data }))
            .collect::<PyResult<Vec<_>>>()?;
        let columns = PyList::new(py, columns)?;
        if self.family != Family::Summaries {
            let nulls: usize = masks.iter().flatten().map(|mask| mask.null_count).sum();
            let masks = masks
                .into_iter()
                .map(|mask| {
                    mask.map(|mask| {
                        Py::new(py, SealedColumn { data: mask.bits })
                            .map(|bits| (bits, mask.null_count))
                    })
                    .transpose()
                })
                .collect::<PyResult<Vec<_>>>()?;
            let masks = PyList::new(py, masks)?;
            if self.family == Family::Spectrum {
                let over_budget: Vec<(i64, u64)> = over_budget
                    .into_iter()
                    .map(|event| (event.confirm_agg_trade_id, event.ticks))
                    .collect();
                let tuple = (theta, index, rows, columns, masks, nulls, over_budget);
                return Ok(Some(tuple.into_pyobject(py)?.into_any()));
            }
            let tuple = (theta, index, rows, columns, masks, nulls);
            return Ok(Some(tuple.into_pyobject(py)?.into_any()));
        }
        let validity = validity
            .map(|data| Py::new(py, SealedColumn { data }))
            .transpose()?;
        let tuple = (theta, index, rows, columns, validity, null_count);
        Ok(Some(tuple.into_pyobject(py)?.into_any()))
    }

    /// Row groups empujados cuyos ítems no terminaron: los que aún anclan sus buffers.
    fn inflight(&self) -> PyResult<usize> {
        Ok(self.engine()?.inflight())
    }

    /// Retornos que la familia `spectrum` tiene guardados ahora en los búferes de sus eventos
    /// abiertos (0 en las demás): el orquestador cobra 4 B por cada uno sobre el costo fijo por
    /// evento abierto.
    fn buffered_ticks(&self) -> PyResult<u64> {
        Ok(self.engine()?.buffered_ticks())
    }

    /// Fracción del tiempo, desde el primer `push`, con ítems esperando en la cola.
    fn busy(&self) -> PyResult<f64> {
        Ok(self.engine()?.busy())
    }

    /// Fin de la entrada: espera los ítems pendientes (con el GIL suelto) y devuelve, por
    /// θ, `(rows, closed_ticks, before_month, first_reference, last_extreme)`. Lanza
    /// `DescriptorError` si algo falló o falta alguna fila.
    fn finish(&self, py: Python<'_>) -> PyResult<Vec<PyStats>> {
        let engine = self.engine()?;
        let stats = py.detach(|| engine.finish()).map_err(to_py_error)?;
        Ok(stats
            .into_iter()
            .map(|s| {
                (
                    s.rows,
                    s.closed_ticks,
                    s.before_month,
                    s.first_reference,
                    s.last_extreme,
                )
            })
            .collect())
    }

    /// Apaga los hilos del motor. Idempotente; el motor no se puede usar después.
    fn close(&mut self, py: Python<'_>) {
        if let Some(engine) = self.inner.take() {
            py.detach(|| drop(engine));
        }
    }
}

impl Engine {
    fn engine(&self) -> PyResult<&CoreEngine<Pinned>> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("el motor está cerrado"))
    }
}

/// El error del motor como `DescriptorError` con atributos: `kind` y, según el caso,
/// `theta` (posición), `event`, `confirm_agg_trade_id`, `phase`, `field`, `got`,
/// `wanted`, `missing`, `expected`, y en `boundary` también `reason`, `bounds`, `low` y
/// `high`.
fn to_py_error(error: EngineError) -> PyErr {
    let message = error.to_string();
    let err = DescriptorError::new_err(message);
    Python::attach(|py| {
        let value = err.value(py);
        let set = |name: &str, v: Bound<'_, PyAny>| {
            let _ = value.setattr(name, v);
        };
        let kind = |text: &str| set("kind", text.into_pyobject(py).unwrap().into_any());
        match &error {
            EngineError::Input(_) => kind("input"),
            EngineError::Ticks(_) => kind("ticks"),
            EngineError::Internal(_) => kind("internal"),
            EngineError::Skeleton { theta, event, rows } => {
                kind("skeleton");
                set("theta", theta.into_pyobject(py).unwrap().into_any());
                set("event", event.into_pyobject(py).unwrap().into_any());
                set("rows", rows.into_pyobject(py).unwrap().into_any());
            }
            EngineError::Incomplete {
                theta,
                missing,
                expected,
            } => {
                kind("incomplete");
                set("theta", theta.into_pyobject(py).unwrap().into_any());
                set("missing", missing.into_pyobject(py).unwrap().into_any());
                set("expected", expected.into_pyobject(py).unwrap().into_any());
            }
            EngineError::Boundary(error) => {
                kind("boundary");
                set("theta", error.theta.into_pyobject(py).unwrap().into_any());
                set("event", error.event.into_pyobject(py).unwrap().into_any());
                set(
                    "field",
                    BOUNDARY_COLUMNS[error.field]
                        .into_pyobject(py)
                        .unwrap()
                        .into_any(),
                );
                let reason = match error.kind {
                    BoundaryKind::NotATick => "not_a_tick",
                    BoundaryKind::Unseen => "unseen",
                };
                set("reason", reason.into_pyobject(py).unwrap().into_any());
                set("bounds", error.bounds.into_pyobject(py).unwrap().into_any());
                set(
                    "got",
                    error.bounds[error.field]
                        .into_pyobject(py)
                        .unwrap()
                        .into_any(),
                );
                set("low", error.low.into_pyobject(py).unwrap().into_any());
                set("high", error.high.into_pyobject(py).unwrap().into_any());
            }
            EngineError::ConfirmTime(error) => {
                kind("confirm_time");
                set("theta", error.theta.into_pyobject(py).unwrap().into_any());
                set("event", error.event.into_pyobject(py).unwrap().into_any());
                set("bounds", error.bounds.into_pyobject(py).unwrap().into_any());
                set("got", error.got.into_pyobject(py).unwrap().into_any());
                set("wanted", error.wanted.into_pyobject(py).unwrap().into_any());
            }
            EngineError::Event(event) => {
                set("theta", event.theta.into_pyobject(py).unwrap().into_any());
                set("event", event.event.into_pyobject(py).unwrap().into_any());
                set(
                    "confirm_agg_trade_id",
                    event
                        .confirm_agg_trade_id
                        .into_pyobject(py)
                        .unwrap()
                        .into_any(),
                );
                match &event.kind {
                    EventErrorKind::Direction { got } => {
                        kind("direction");
                        set("got", got.into_pyobject(py).unwrap().into_any());
                    }
                    EventErrorKind::QuantityTooLarge { phase } => {
                        kind("quantity_too_large");
                        set("phase", phase.text().into_pyobject(py).unwrap().into_any());
                    }
                    EventErrorKind::NoQuantity { phase } => {
                        kind("no_quantity");
                        set("phase", phase.text().into_pyobject(py).unwrap().into_any());
                    }
                    EventErrorKind::NotionalOverflow { phase } => {
                        kind("notional_overflow");
                        set("phase", phase.text().into_pyobject(py).unwrap().into_any());
                    }
                    EventErrorKind::PathOverflow { phase } => {
                        kind("path_overflow");
                        set("phase", phase.text().into_pyobject(py).unwrap().into_any());
                    }
                    EventErrorKind::FitOverflow { phase } => {
                        kind("fit_overflow");
                        set("phase", phase.text().into_pyobject(py).unwrap().into_any());
                    }
                    EventErrorKind::Invariant { field, got, wanted } => {
                        kind("invariant");
                        set("field", field.into_pyobject(py).unwrap().into_any());
                        set("got", got.to_string().into_pyobject(py).unwrap().into_any());
                        set("wanted", wanted.into_pyobject(py).unwrap().into_any());
                    }
                }
            }
        }
    });
    err
}
