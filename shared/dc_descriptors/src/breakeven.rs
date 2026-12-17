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
//! **Estado O(1).** Un tramo de un evento guarda tres cosas, sin importar sus ticks:
//! - `hit`: `(tiempo, precio, id)` del primer cruce del tramo, con el id más alto de todos sus
//!   ticks de ese tiempo;
//! - `low`: `(tiempo, id)` del menor tiempo del tramo con el id más alto entre sus ticks de ese
//!   tiempo (cumplan o no);
//! - `ticks`: cuántos ticks recorrió (para las cuentas del θ).
//!
//! **Fusión.** Gana el menor tiempo de `hit`; con el mismo tiempo, el precio menos favorable y el
//! id más alto. `low` existe porque un instante puede partirse entre dos row groups: si el cruce
//! está en un tramo y el siguiente empieza con ticks del mismo tiempo que no cumplen, su id cuenta
//! para el grupo. Los ticks de ese tiempo que no están al frente del otro tramo no pueden existir:
//! los ids y los tiempos crecen juntos, así que lo que sigue a un tick de tiempo `T` en otro tramo
//! es de tiempo `≥ T`, y los de tiempo `T` son los primeros. `merge` es asociativo y conmutativo
//! (mínimos, máximos y comparaciones), así que el orden de llegada de los row groups no cambia ni
//! un bit.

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

    /// Une otro tramo del mismo evento, en cualquier orden y asociación.
    pub fn merge(&mut self, other: &BreakevenAcc) {
        let time = match (self.hit, other.hit) {
            (Some(a), Some(b)) => Some(a.time.min(b.time)),
            (one, other) => one.or(other).map(|h| h.time),
        };
        let hit = time.map(|time| {
            let mut won = Hit {
                time,
                signed: i64::MAX,
                id: i64::MIN,
            };
            for hit in [self.hit, other.hit].into_iter().flatten() {
                if hit.time == time {
                    won.signed = won.signed.min(hit.signed);
                    won.id = won.id.max(hit.id);
                }
            }
            // Ticks del mismo instante, al frente de un tramo sin cruce a ese tiempo.
            for (t, id) in [self.low, other.low].into_iter().flatten() {
                if t == time {
                    won.id = won.id.max(id);
                }
            }
            won
        });
        self.low = match (self.low, other.low) {
            (Some(a), Some(b)) => Some(match a.0.cmp(&b.0) {
                std::cmp::Ordering::Less => a,
                std::cmp::Ordering::Greater => b,
                std::cmp::Ordering::Equal => (a.0, a.1.max(b.1)),
            }),
            (one, other) => one.or(other),
        };
        self.hit = hit;
        self.ticks += other.ticks;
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
    fn merging_is_associative_and_commutative_over_every_cut() {
        let level = Level::of(&event(1), 200_000).unwrap();
        let ticks = [
            (2_000, 11, 10_050_000_000),
            (2_000, 12, 10_021_000_000),
            (2_000, 13, 10_010_000_000),
            (3_000, 14, 10_090_000_000),
            (3_000, 15, 10_000_000_000),
        ];
        let whole = {
            let mut acc = BreakevenAcc::default();
            for (t, id, p) in ticks {
                acc.push(&level, t, id, p);
            }
            acc
        };
        for first in 0..ticks.len() {
            for second in first..ticks.len() {
                let parts = [&ticks[..first], &ticks[first..second], &ticks[second..]];
                let accs = parts.map(|part| {
                    let mut acc = BreakevenAcc::default();
                    for &(t, id, p) in part {
                        acc.push(&level, t, id, p);
                    }
                    acc
                });
                for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2], [1, 2, 0], [0, 2, 1]] {
                    let mut merged = BreakevenAcc::default();
                    for k in order {
                        merged.merge(&accs[k]);
                    }
                    assert_eq!(merged, whole, "cortes {first} y {second}, orden {order:?}");
                }
            }
        }
    }
}
