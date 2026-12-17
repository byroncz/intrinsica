//! La familia L2e (punto de equilibrio, `breakeven.parquet`): el primer tick del overshoot que
//! cubre el costo de operar, con la regla del cruce de ADR-L2-03 (la de la confirmación).
//!
//! El nivel de un evento es `confirm_price × (1 + cost)` en un upturn y `confirm_price × (1 − cost)`
//! en un downturn. Un candidato (tick del overshoot, `C < id ≤ E`) cumple si su precio es mayor o
//! igual que el nivel (upturn) o menor o igual (downturn). Todo en enteros: con `cost` en escala
//! 10⁸, `price · 10⁸ ≥ confirm_price · (10⁸ + cost)` (y el espejo). No hay redondeo.
//!
//! Regla del cruce: `be_time` es el `transact_time` del primer candidato que cumple; el grupo son
//! los candidatos con ese mismo tiempo (todos, cumplan o no); `be_price` es el precio menos
//! favorable de los que cumplen (el mínimo en un upturn, el máximo en un downturn) y
//! `be_agg_trade_id` es el id más alto del grupo.
//!
//! **Estado fijo por tramo.** Un tramo de un evento guarda tres cosas, sin importar sus ticks:
//! - `hit`: `(tiempo, precio, id)` del primer cruce del tramo, con el id más alto de todos sus
//!   ticks de ese tiempo;
//! - `low`: `(tiempo, id)` del menor tiempo del tramo con el id más alto entre sus ticks de ese
//!   tiempo (cumplan o no);
//! - `ticks`: cuántos ticks recorrió (para las cuentas del θ).
//!
//! **Unión ordenada, no en cualquier orden (ITSC-440, H1).** `append` pega el tramo que sigue
//! *inmediatamente* a otro (ordinales de row group consecutivos). `low` existe porque un instante
//! puede partirse entre dos row groups: si el cruce está en un tramo y el siguiente empieza con
//! ticks del mismo tiempo que no cumplen, su id cuenta para el grupo. Esos ticks son el frente del
//! tramo siguiente (ids y tiempos crecen juntos), pero solo valen cuando ya se sabe el tiempo del
//! cruce, y un frente se pierde si el tramo se une con uno que no es su vecino: dos tramos sin
//! cruce y no contiguos, unidos antes de que llegue el que está en medio, dejarían solo el frente
//! del primero. Por eso la operación **no es asociativa ni conmutativa sobre tramos
//! arbitrarios**. El motor guarda corridas de row groups vecinos (`Runs`, como T y F) y une solo
//! vecinos: cada unión es la concatenación exacta de dos tramos contiguos, y cualquier orden de
//! llegada da el mismo resultado, bit a bit. La memoria es O(corridas de un evento), nunca
//! O(ticks).

use crate::close::EventErrorKind;
use crate::input::{EventIn, TickColumns};
use crate::layout::{breakeven_col as bc, BreakevenRow, BREAKEVEN_WIDTH};
use crate::path::{classify, invariant};
use crate::phase::{le_u64, TickError};

/// La escala de `cost` y de los precios: 10⁸.
pub const COST_SCALE: i64 = 100_000_000;

/// El primer cruce de un tramo: tiempo, precio menos favorable de los que cumplen en ese tiempo
/// (`signed`: el precio en un upturn y su negado en un downturn, así que «menos favorable» es
/// siempre el menor y la fusión no necesita saber el sentido del nivel) e id más alto de los ticks
/// de ese tiempo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    pub time: i64,
    pub signed: i64,
    pub id: i64,
}

/// Lo que un tramo de un evento aporta a su punto de equilibrio. Con `ticks == 0` no significa
/// nada más.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BreakevenAcc {
    pub hit: Option<Hit>,
    /// `(tiempo, id más alto)` del menor tiempo del tramo, con todos sus ticks.
    pub low: Option<(i64, i64)>,
    pub ticks: u64,
}

/// El nivel de un evento, listo para comparar: `price · 10⁸` contra `bound`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Level {
    bound: i128,
    up: bool,
}

impl Level {
    /// El nivel de `event` con `cost` en escala 10⁸. `None` si la dirección no es 1 ni −1 o
    /// `confirm_price` no es positivo (el cierre informa cuál).
    pub fn of(event: &EventIn, cost: i64) -> Option<Self> {
        if event.confirm_price <= 0 {
            return None;
        }
        let up = match event.direction {
            1 => true,
            -1 => false,
            _ => return None,
        };
        let cost = i128::from(cost);
        let factor = i128::from(COST_SCALE) + if up { cost } else { -cost };
        Some(Self {
            bound: i128::from(event.confirm_price) * factor,
            up,
        })
    }

    /// Un precio cumple si, escalado, queda en el lado del nivel que la dirección pide.
    #[inline(always)]
    pub fn met(&self, price: i64) -> bool {
        let scaled = i128::from(price) * i128::from(COST_SCALE);
        if self.up {
            scaled >= self.bound
        } else {
            scaled <= self.bound
        }
    }

    #[inline(always)]
    fn signed(&self, price: i64) -> i64 {
        if self.up {
            price
        } else {
            -price
        }
    }

    /// El precio de verdad de un `signed` guardado con este nivel.
    pub fn price(&self, signed: i64) -> i64 {
        self.signed(signed)
    }
}

impl BreakevenAcc {
    /// Suma un tick. Camino caliente: una comparación entera por tick, sin locks ni
    /// asignaciones.
    #[inline]
    pub fn push(&mut self, level: &Level, time: i64, id: i64, price: i64) {
        self.ticks += 1;
        self.low = match self.low {
            Some((t, _)) if time > t => self.low,
            Some((t, i)) if time == t => Some((t, i.max(id))),
            _ => Some((time, id)),
        };
        match &mut self.hit {
            Some(hit) if time > hit.time => {}
            Some(hit) if time == hit.time => {
                hit.id = hit.id.max(id);
                if level.met(price) {
                    hit.signed = hit.signed.min(level.signed(price));
                }
            }
            // Sin cruce, o un tick de menor tiempo (no ocurre con ticks en orden de id).
            _ => {
                if level.met(price) {
                    self.hit = Some(Hit {
                        time,
                        signed: level.signed(price),
                        id,
                    });
                }
            }
        }
    }

    /// Pega a continuación de este tramo el que lo sigue sin huecos (el de ordinal de row group
    /// siguiente): todos los ticks de `next` son posteriores a los de `self`. Con tramos que no
    /// son vecinos el resultado no es el del evento entero (ver el doc del módulo).
    pub fn append(&mut self, next: &BreakevenAcc) {
        // El primer cruce es el de `self` si lo hay (sus ticks son anteriores); si no, el de `next`.
        let hit = match (self.hit, next.hit) {
            (Some(mut a), Some(b)) => {
                if a.time == b.time {
                    a.signed = a.signed.min(b.signed);
                    a.id = a.id.max(b.id);
                }
                Some(a)
            }
            (one, other) => one.or(other),
        };
        self.hit = hit.map(|mut hit| {
            // Ticks del mismo instante que el cruce, al frente del tramo que sigue y sin cruce a
            // ese tiempo: el id más alto es el suyo.
            if let Some((time, id)) = next.low {
                if time == hit.time {
                    hit.id = hit.id.max(id);
                }
            }
            hit
        });
        // El frente es el de `self`; si todo `self` es de un solo instante y `next` sigue en él,
        // el id más alto de ese instante es el de `next` (el mismo cálculo que `push`).
        self.low = match (self.low, next.low) {
            (Some((time, id)), Some((next_time, next_id))) if time == next_time => {
                Some((time, id.max(next_id)))
            }
            (one, other) => one.or(other),
        };
        self.ticks += next.ticks;
    }
}

/// Recorre los ticks `[from, to)` (el overshoot) y devuelve su aporte.
pub fn accumulate<B: AsRef<[u8]>>(
    ticks: &TickColumns<B>,
    (from, to): (usize, usize),
    level: Option<&Level>,
) -> Result<BreakevenAcc, TickError> {
    let mut acc = BreakevenAcc::default();
    if from >= to {
        return Ok(acc);
    }
    let times = ticks.time_bytes(from, to);
    let prices = ticks.price_bytes(from, to);
    let mut bad = 0u64;
    match level {
        Some(level) => {
            for (k, (price, time)) in prices
                .chunks_exact(16)
                .zip(times.chunks_exact(8))
                .enumerate()
            {
                let p = le_u64(price);
                bad |= le_u64(&price[8..]) | (p >> 63);
                let time = i64::from_le_bytes(time.try_into().expect("8 bytes"));
                acc.push(level, time, ticks.keys().id(from + k), p as i64);
            }
        }
        // Sin nivel el cierre falla con el error del evento; solo se cuentan los ticks.
        None => acc.ticks = (to - from) as u64,
    }
    if bad != 0 {
        return Err(classify(ticks, from, to));
    }
    Ok(acc)
}

/// Cierra un evento de L2e: la fila con la regla de nulos del contrato (las tres columnas `be_*`
/// nulables son nulas si y solo si `be_reached` es falso).
pub fn close_breakeven(
    acc: &BreakevenAcc,
    event: &EventIn,
    cost: i64,
) -> Result<BreakevenRow, EventErrorKind> {
    if event.direction != 1 && event.direction != -1 {
        return Err(EventErrorKind::Direction {
            got: event.direction,
        });
    }
    if event.confirm_price <= 0 {
        return Err(invariant("confirm_price", event.confirm_price, "más de 0"));
    }
    let level = Level::of(event, cost).expect("dirección y precio comprobados");
    let mut cells = [0i64; BREAKEVEN_WIDTH];
    cells[bc::CONFIRM_AGG_TRADE_ID] = event.confirm;
    let mut valid = 1u16 << bc::CONFIRM_AGG_TRADE_ID | 1 << bc::BE_REACHED;
    if let Some(hit) = acc.hit {
        cells[bc::BE_REACHED] = 1;
        cells[bc::BE_PRICE] = level.price(hit.signed);
        cells[bc::BE_TIME] = hit.time;
        cells[bc::BE_AGG_TRADE_ID] = hit.id;
        valid |= 1 << bc::BE_PRICE | 1 << bc::BE_TIME | 1 << bc::BE_AGG_TRADE_ID;
    }
    Ok(BreakevenRow {
        cells,
        valid,
        ticks: acc.ticks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(direction: i64) -> EventIn {
        EventIn {
            reference: 1,
            confirm: 10,
            confirm_time: 1_000,
            extreme: 13,
            direction,
            confirm_price: 10_000_000_000,
            extreme_price: 0,
            reference_price: 0,
            reference_time: 0,
            extreme_time: 0,
        }
    }

    #[test]
    fn the_level_is_exact_at_one_step_of_the_price() {
        let up = Level::of(&event(1), 200_000).unwrap();
        assert!(up.met(10_020_000_000));
        assert!(!up.met(10_019_999_999));
        let down = Level::of(&event(-1), 200_000).unwrap();
        assert!(down.met(9_980_000_000));
        assert!(!down.met(9_980_000_001));
    }

    #[test]
    fn appending_neighbours_gives_the_whole_event_over_every_cut_and_association() {
        let level = Level::of(&event(1), 200_000).unwrap();
        // Un tick anterior que no cumple (11), un instante partido (2 000 con el cruce en 12 y
        // ticks que no cumplen en 13 y 14) y un instante posterior.
        let ticks = [
            (1_500, 11, 10_000_000_000),
            (2_000, 12, 10_021_000_000),
            (2_000, 13, 10_010_000_000),
            (2_000, 14, 10_030_000_000),
            (3_000, 15, 10_090_000_000),
            (3_000, 16, 10_000_000_000),
        ];
        let acc_of = |part: &[(i64, i64, i64)]| {
            let mut acc = BreakevenAcc::default();
            for &(t, id, p) in part {
                acc.push(&level, t, id, p);
            }
            acc
        };
        let whole = acc_of(&ticks);
        for first in 0..=ticks.len() {
            for second in first..=ticks.len() {
                let [a, b, c] = [
                    acc_of(&ticks[..first]),
                    acc_of(&ticks[first..second]),
                    acc_of(&ticks[second..]),
                ];
                // (a · b) · c
                let mut left = a;
                left.append(&b);
                left.append(&c);
                assert_eq!(
                    left, whole,
                    "cortes {first} y {second}, de izquierda a derecha"
                );
                // a · (b · c)
                let mut right = b;
                right.append(&c);
                let mut right_first = a;
                right_first.append(&right);
                assert_eq!(
                    right_first, whole,
                    "cortes {first} y {second}, de derecha a izquierda"
                );
            }
        }
    }

    /// El contraejemplo de H1: sin cruce y sin ser vecinos, el frente del tramo de la derecha
    /// no sobrevive. Por eso el motor solo une vecinos (`Runs`) y esta prueba fija la razón.
    #[test]
    fn a_front_is_only_safe_when_the_neighbour_in_the_middle_has_arrived() {
        let level = Level::of(&event(1), 200_000).unwrap();
        let acc_of = |part: &[(i64, i64, i64)]| {
            let mut acc = BreakevenAcc::default();
            for &(t, id, p) in part {
                acc.push(&level, t, id, p);
            }
            acc
        };
        let before = acc_of(&[(2_000, 11, 10_010_000_000)]);
        let crossing = acc_of(&[(3_000, 12, 10_030_000_000)]);
        let after = acc_of(&[(3_000, 13, 10_010_000_000)]);
        // En orden de vecindad, el id del grupo del instante 3 000 es 13.
        let mut ordered = before;
        ordered.append(&crossing);
        ordered.append(&after);
        assert_eq!(ordered.hit.map(|h| (h.time, h.id)), Some((3_000, 13)));
        // Unidos primero `before` y `after` (no vecinos) se pierde el frente de `after`: el
        // resultado depende del orden, y por eso el motor no lo permite.
        let mut skipped = before;
        skipped.append(&after);
        skipped.append(&crossing);
        assert_ne!(skipped.hit, ordered.hit);
    }
}
