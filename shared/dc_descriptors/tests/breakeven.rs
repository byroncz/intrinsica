//! La familia L2e (`breakeven.parquet`) del motor: los ocho casos a mano de ITSC-440, un instante
//! de cruce partido entre row groups en todos los cortes y órdenes, las invariantes sobre series
//! aleatorias contra un oráculo ingenuo tick a tick y la validación de `cost`.

mod common;

use common::{batches, events, skeleton, split, Columns, Ev, Rng, Series, Shared};
use dc_descriptors::{
    breakeven_col as bc, Config, Engine, EngineError, EventErrorKind, Family, RowGroupInput,
    SealedRowGroup, BREAKEVEN_COLUMNS, BREAKEVEN_WIDTH,
};

/// `cost = 0,002` en escala 10⁸.
const COST: i64 = 200_000;

/// Una fila de salida: la clave, `be_reached` y, si llegó, `(precio, tiempo, id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Out {
    confirm: i64,
    reached: bool,
    price: Option<i128>,
    time: Option<i64>,
    id: Option<i64>,
}

impl Out {
    fn hit(&self) -> Option<(i128, i64, i64)> {
        match (self.price, self.time, self.id) {
            (Some(p), Some(t), Some(i)) => Some((p, t, i)),
            (None, None, None) => None,
            other => panic!("nulos que no van juntos: {other:?}"),
        }
    }
}

fn decode(sealed: &SealedRowGroup) -> Vec<Out> {
    let cell = |c: usize, r: usize| -> Option<i128> {
        let spec = BREAKEVEN_COLUMNS[c];
        let present = match &sealed.masks[c] {
            Some(mask) => (mask.bits[r >> 3] >> (r & 7)) & 1 == 1,
            None => true,
        };
        assert!(present || spec.nullable, "la columna {c} no admite nulos");
        let at = r * spec.bytes();
        let low = i64::from_le_bytes(sealed.columns[c][at..at + 8].try_into().unwrap());
        if spec.wide {
            let high = i64::from_le_bytes(sealed.columns[c][at + 8..at + 16].try_into().unwrap());
            assert_eq!(high, low >> 63, "extensión de signo de la columna {c}");
        }
        assert!(present || low == 0, "una celda nula de {c} no vale 0");
        present.then_some(i128::from(low))
    };
    (0..sealed.rows)
        .map(|r| {
            let reached = cell(bc::BE_REACHED, r).unwrap();
            assert!(reached == 0 || reached == 1, "be_reached vale {reached}");
            Out {
                confirm: cell(bc::CONFIRM_AGG_TRADE_ID, r).unwrap() as i64,
                reached: reached == 1,
                price: cell(bc::BE_PRICE, r),
                time: cell(bc::BE_TIME, r).map(|v| v as i64),
                id: cell(bc::BE_AGG_TRADE_ID, r).map(|v| v as i64),
            }
        })
        .collect()
}

fn engine(threads: usize, rows: &[usize], cost: i64) -> Result<Engine<Shared>, EngineError> {
    Engine::new(Config {
        thetas: vec![100_000],
        threads,
        row_groups: vec![rows.to_vec()],
        family: Family::Breakeven,
        silence_us: 0,
        budget_ticks: 0,
        cost,
    })
}

fn bounds_of(cuts: &[usize], len: usize) -> Vec<(usize, usize)> {
    let mut bounds = Vec::new();
    let mut lo = 0;
    for &cut in cuts.iter().chain([&len]) {
        bounds.push((lo, cut));
        lo = cut;
    }
    bounds
}

/// Corre los eventos sobre `series` cortada en `cuts`, con los row groups empujados en `order`.
fn run(
    series: &Series,
    evs: &[Ev],
    cuts: &[usize],
    order: &[usize],
    threads: usize,
    (lots, rows): (&[usize], &[usize]),
    cost: i64,
) -> Result<Vec<Out>, EngineError> {
    let bounds = bounds_of(cuts, series.len());
    let engine = engine(threads, rows, cost)?;
    let columns = Columns::new(series);
    for batch in batches(series, evs, lots) {
        engine.push_boundaries(0, batch)?;
    }
    let mut out = Vec::new();
    for &k in order {
        let (lo, hi) = bounds[k];
        engine.push(RowGroupInput {
            id: k as u64,
            ticks: columns.row_group(lo, hi),
            before_month: false,
        })?;
        while let Some(sealed) = engine.pop_sealed()? {
            out.extend(decode(&sealed));
        }
    }
    engine.finish()?;
    while let Some(sealed) = engine.pop_sealed()? {
        out.extend(decode(&sealed));
    }
    Ok(out)
}

/// Un decimal de texto (`"100.19999999"`) como entero de escala 10⁸.
fn dec(text: &str) -> i64 {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let sign = if whole.starts_with('-') { -1 } else { 1 };
    let fraction = format!("{fraction:0<8}");
    assert!(fraction.len() == 8, "más de 8 decimales: {text}");
    whole.parse::<i64>().unwrap() * 100_000_000 + sign * fraction.parse::<i64>().unwrap()
}

/// Un caso a mano: la confirmación es el tick 10 (tiempo 1 000, precio 100), antecedida por el
/// tick 9 (la referencia). `overshoot` son `(id, tiempo, precio)`; `extreme` es el id del
/// extremo y `after` ticks que siguen al extremo (son del evento siguiente).
fn case(
    direction: i64,
    overshoot: &[(i64, i64, &str)],
    extreme: i64,
    after: &[(i64, i64, &str)],
) -> (Series, Ev) {
    let mut ticks = vec![(9, 900, "99.5"), (10, 1_000, "100")];
    ticks.extend_from_slice(overshoot);
    ticks.extend_from_slice(after);
    let s = Series {
        ids: ticks.iter().map(|t| t.0).collect(),
        time: ticks.iter().map(|t| t.1).collect(),
        price: ticks.iter().map(|t| dec(t.2)).collect(),
        qty: vec![1; ticks.len()],
        sold: vec![false; ticks.len()],
    };
    let e = 2 + overshoot.len();
    assert_eq!(s.ids[e - 1], extreme.max(10));
    let extreme_price = if overshoot.is_empty() {
        dec("100")
    } else if direction == 1 {
        *s.price[2..e].iter().max().unwrap()
    } else {
        *s.price[2..e].iter().min().unwrap()
    };
    let ev = Ev {
        r: 1,
        c: 2,
        e,
        direction,
        confirm_price: dec("100"),
        extreme_price,
    };
    (s, ev)
}

fn one(s: &Series, ev: &Ev, cuts: &[usize], order: &[usize], threads: usize) -> Out {
    let rows = run(
        s,
        std::slice::from_ref(ev),
        cuts,
        order,
        threads,
        (&[1], &[1]),
        COST,
    )
    .expect("el evento cierra");
    assert_eq!(rows.len(), 1);
    rows[0]
}

fn whole(s: &Series, ev: &Ev) -> Out {
    one(s, ev, &[], &[0], 2)
}

fn expect(out: &Out, wanted: Option<(&str, i64, i64)>) {
    assert_eq!(out.confirm, 10);
    assert_eq!(out.reached, wanted.is_some(), "be_reached");
    assert_eq!(
        out.hit(),
        wanted.map(|(price, time, id)| (i128::from(dec(price)), time, id))
    );
}

/// Los ocho casos del criterio 7 de la card, calculados a mano con `cost = 0,002` (nivel de un
/// upturn 100,2; de un downturn 99,8).
type Wanted = Option<(&'static str, i64, i64)>;

fn hand_cases() -> Vec<(&'static str, (Series, Ev), Wanted)> {
    vec![
        (
            "cruce simple",
            case(
                1,
                &[
                    (11, 2_000, "100.1"),
                    (12, 3_000, "100.25"),
                    (13, 4_000, "100.6"),
                ],
                13,
                &[],
            ),
            Some(("100.25", 3_000, 12)),
        ),
        (
            "no llega",
            case(1, &[(11, 2_000, "100.1"), (12, 3_000, "100.19")], 12, &[]),
            None,
        ),
        ("overshoot vacío", case(1, &[], 10, &[]), None),
        (
            "exacto en el nivel",
            case(1, &[(11, 2_000, "100.2"), (12, 3_000, "100.3")], 12, &[]),
            Some(("100.2", 2_000, 11)),
        ),
        (
            "empate",
            case(
                1,
                &[
                    (11, 2_000, "100.5"),
                    (12, 2_000, "100.21"),
                    (13, 2_000, "100.1"),
                    (14, 3_000, "100.9"),
                ],
                14,
                &[],
            ),
            Some(("100.21", 2_000, 13)),
        ),
        (
            "extremo dentro del instante",
            case(
                1,
                &[(11, 2_000, "100.3"), (12, 2_000, "100.8")],
                12,
                &[(13, 2_000, "100.9")],
            ),
            Some(("100.3", 2_000, 12)),
        ),
        (
            "downturn con empate",
            case(
                -1,
                &[
                    (11, 2_000, "99.9"),
                    (12, 3_000, "99.8"),
                    (13, 3_000, "99.5"),
                    (14, 4_000, "99.0"),
                ],
                14,
                &[],
            ),
            Some(("99.8", 3_000, 13)),
        ),
        (
            "a 1e-8 del nivel",
            case(1, &[(11, 2_000, "100.19999999")], 11, &[]),
            None,
        ),
    ]
}

#[test]
fn the_eight_cases_by_hand() {
    for (name, (s, ev), wanted) in hand_cases() {
        let out = whole(&s, &ev);
        std::panic::catch_unwind(|| expect(&out, wanted))
            .unwrap_or_else(|_| panic!("caso «{name}»: {out:?} y debería ser {wanted:?}"));
    }
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n <= 1 {
        return vec![(0..n).collect()];
    }
    let mut out = Vec::new();
    for rest in permutations(n - 1) {
        for at in 0..n {
            let mut p = rest.clone();
            p.insert(at, n - 1);
            out.push(p);
        }
    }
    out
}

fn all_cuts(len: usize) -> Vec<Vec<usize>> {
    // Todos los subconjuntos de cortes de 1 a len − 1 (con len ≤ 7).
    (0..1usize << (len - 1))
        .map(|mask| (1..len).filter(|k| mask >> (k - 1) & 1 == 1).collect())
        .collect()
}

#[test]
fn the_eight_cases_give_the_same_row_in_every_cut_and_push_order() {
    for (name, (s, ev), wanted) in hand_cases() {
        for cuts in all_cuts(s.len()) {
            let groups = cuts.len() + 1;
            for order in permutations(groups) {
                for threads in [1, 4] {
                    let out = one(&s, &ev, &cuts, &order, threads);
                    assert_eq!(
                        out,
                        whole(&s, &ev),
                        "caso «{name}», cortes {cuts:?}, orden {order:?}"
                    );
                    expect(&out, wanted);
                }
            }
        }
    }
}

#[test]
fn an_instant_split_between_row_groups_keeps_the_highest_id_of_the_group() {
    // El cruce (11, 2 000, 100,3) y un tick del mismo instante que no cumple (12, 2 000, 100,1)
    // en el row group siguiente: el id del grupo es 12 y el precio, el del tick que cumple.
    let (s, ev) = case(
        1,
        &[
            (11, 2_000, "100.3"),
            (12, 2_000, "100.1"),
            (13, 3_000, "100.9"),
        ],
        13,
        &[],
    );
    for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2], [1, 2, 0]] {
        // Cortes antes del 11 y entre el 11 y el 12: cada uno de los tres ticks en su row group.
        let out = one(&s, &ev, &[3, 4], &order, 4);
        expect(&out, Some(("100.3", 2_000, 12)));
    }
    // Un row group entero de un solo instante, en medio del cruce.
    let (s, ev) = case(
        1,
        &[
            (11, 2_000, "100.3"),
            (12, 2_000, "100.1"),
            (13, 2_000, "100.4"),
            (14, 2_000, "100.0"),
            (15, 3_000, "100.9"),
        ],
        15,
        &[],
    );
    for order in [
        [0, 1, 2],
        [2, 1, 0],
        [1, 0, 2],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
    ] {
        let out = one(&s, &ev, &[3, 5], &order, 4);
        expect(&out, Some(("100.3", 2_000, 14)));
    }
}

/// H1 de la revisión de ITSC-440: dos tramos sin cruce que no son contiguos (el del tick 11 y el
/// del 13) no pueden perder el frente del segundo cuando el cruce (tick 12) llega después. El id
/// del grupo del instante 3 000 es 13 en cualquier orden de llegada.
#[test]
fn a_front_that_arrives_before_its_crossing_is_not_lost() {
    let (s, ev) = case(
        1,
        &[
            (11, 2_000, "100.1"),
            (12, 3_000, "100.3"),
            (13, 3_000, "100.1"),
        ],
        13,
        &[],
    );
    for order in permutations(3) {
        for threads in [1, 4] {
            let out = one(&s, &ev, &[3, 4], &order, threads);
            expect(&out, Some(("100.3", 3_000, 13)));
        }
    }
    // Más tramos sin cruce antes del cruce, con instantes que se repiten entre ellos.
    let (s, ev) = case(
        1,
        &[
            (11, 2_000, "100.1"),
            (12, 2_000, "100.0"),
            (13, 3_000, "100.1"),
            (14, 3_000, "100.0"),
            (15, 4_000, "100.3"),
            (16, 4_000, "100.1"),
            (17, 4_000, "100.0"),
        ],
        17,
        &[],
    );
    for cuts in all_cuts(s.len()) {
        let groups = cuts.len() + 1;
        if groups > 6 {
            continue;
        }
        for order in permutations(groups) {
            let out = one(&s, &ev, &cuts, &order, 4);
            assert_eq!(
                out.hit().map(|h| h.2),
                Some(17),
                "cortes {cuts:?}, orden {order:?}"
            );
            expect(&out, Some(("100.3", 4_000, 17)));
        }
    }
}

#[test]
fn cost_must_be_between_zero_and_one() {
    for cost in [
        0,
        -1,
        -200_000,
        100_000_000,
        100_000_001,
        i64::MAX,
        i64::MIN,
    ] {
        assert!(
            matches!(engine(1, &[1], cost), Err(EngineError::Input(_))),
            "cost {cost}"
        );
    }
    for cost in [1, COST, 99_999_999] {
        assert!(engine(1, &[1], cost).is_ok(), "cost {cost}");
    }
    // Las demás familias no usan cost: 0 vale.
    for family in [
        Family::Summaries,
        Family::Path,
        Family::Fit,
        Family::Spectrum,
    ] {
        let built = Engine::<Shared>::new(Config {
            thetas: vec![100_000],
            threads: 1,
            row_groups: vec![vec![1]],
            family,
            silence_us: 0,
            budget_ticks: 0,
            cost: 0,
        });
        assert!(built.is_ok(), "{family:?}");
    }
}

#[test]
fn the_schema_is_the_key_the_flag_and_three_nullable_columns() {
    assert_eq!(BREAKEVEN_WIDTH, 5);
    let columns: Vec<_> = BREAKEVEN_COLUMNS
        .iter()
        .map(|c| (c.name, c.bytes(), c.nullable))
        .collect();
    assert_eq!(
        columns,
        [
            ("confirm_agg_trade_id", 8, false),
            ("be_reached", 8, false),
            ("be_price", 16, true),
            ("be_time", 8, true),
            ("be_agg_trade_id", 8, true),
        ]
    );
}

#[test]
fn an_event_with_a_bad_direction_or_price_is_an_error() {
    let (s, mut ev) = case(1, &[(11, 2_000, "100.3")], 11, &[]);
    ev.direction = 0;
    let err = run(&s, &[ev.clone()], &[], &[0], 1, (&[1], &[1]), COST).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Event(ref e) if matches!(e.kind, EventErrorKind::Direction { got: 0 })
    ));
    ev.direction = 1;
    ev.confirm_price = 0;
    let err = run(&s, &[ev], &[], &[0], 1, (&[1], &[1]), COST).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Event(ref e) if matches!(e.kind, EventErrorKind::Invariant { .. })
    ));
}

/// La regla del cruce, tick a tick y con la comparación escrita de otra forma que la del motor:
/// `price · 10⁸` contra `confirm_price · (10⁸ ± cost)`.
fn oracle(s: &Series, ev: &Ev, cost: i64) -> Option<(i128, i64, i64)> {
    let factor = 100_000_000i128 + i128::from(ev.direction) * i128::from(cost);
    let bound = i128::from(ev.confirm_price) * factor;
    let meets = |k: usize| {
        let scaled = i128::from(s.price[k]) * 100_000_000;
        if ev.direction == 1 {
            scaled >= bound
        } else {
            scaled <= bound
        }
    };
    let first = (ev.c..ev.e).find(|&k| meets(k))?;
    let time = s.time[first];
    let group: Vec<usize> = (ev.c..ev.e).filter(|&k| s.time[k] == time).collect();
    let prices = group.iter().filter(|&&k| meets(k)).map(|&k| s.price[k]);
    let price = if ev.direction == 1 {
        prices.min()
    } else {
        prices.max()
    }
    .unwrap();
    let id = group.iter().map(|&k| s.ids[k]).max().unwrap();
    Some((i128::from(price), time, id))
}

/// Un overshoot no empieza en el instante de la confirmación (contrato de L2): los ticks del
/// instante de `C` con id mayor se mueven un µs adelante, y todo lo que sigue con ellos.
fn separate_confirm_instants(s: &mut Series, evs: &[Ev]) {
    for ev in evs {
        if ev.e > ev.c && s.time[ev.c] == s.time[ev.c - 1] {
            for t in &mut s.time[ev.c..] {
                *t += 1;
            }
        }
    }
}

/// Los precios de la caminata aleatoria, centrados en 50 (escala 10⁸) para que un `cost` de pocas
/// unidades de 10⁻⁸ quede a un par de pasos del precio de confirmación.
fn recentre(s: &mut Series) {
    for p in &mut s.price {
        *p = *p - 5_000_000_000_000 + 5_000_000_000;
    }
}

#[test]
fn random_events_agree_with_the_naive_oracle_and_the_invariants_hold() {
    let (mut reached_total, mut missed_total) = (0usize, 0usize);
    for seed in 1..=8u64 {
        for cost in [1, 10, 40, 100] {
            let mut rng = Rng::new(seed * 7919 + cost as u64);
            let mut series = Series::random(&mut rng, 3_000, true);
            recentre(&mut series);
            let evs = events(&mut rng, &mut series, 12, 80);
            separate_confirm_instants(&mut series, &evs);
            assert!(evs.len() > 10, "pocos eventos con la semilla {seed}");
            let lots = skeleton(&mut rng, evs.len(), 9);
            let rows = skeleton(&mut rng, evs.len(), 13);
            let bounds = split(&mut rng, series.len(), 400);
            let cuts: Vec<usize> = bounds.iter().skip(1).map(|&(lo, _)| lo).collect();
            let groups = bounds.len();
            let in_order: Vec<usize> = (0..groups).collect();
            let mut shuffled = in_order.clone();
            for i in (1..groups).rev() {
                shuffled.swap(i, rng.below(i as u64 + 1) as usize);
            }

            let baseline = run(&series, &evs, &cuts, &in_order, 1, (&lots, &rows), cost).unwrap();
            assert_eq!(baseline.len(), evs.len());
            for (k, (out, ev)) in baseline.iter().zip(&evs).enumerate() {
                let context = format!("semilla {seed}, cost {cost}, evento {k}");
                assert_eq!(out.confirm, ev.confirm_id(&series), "{context}");
                assert_eq!(out.hit(), oracle(&series, ev, cost), "{context}");
                // Invariante 1: llegó exactamente cuando el extremo cumple el nivel.
                let level = i128::from(ev.confirm_price)
                    * (100_000_000 + i128::from(ev.direction) * i128::from(cost));
                let scaled = i128::from(ev.extreme_price) * 100_000_000;
                let extreme_meets = ev.e > ev.c
                    && if ev.direction == 1 {
                        scaled >= level
                    } else {
                        scaled <= level
                    };
                assert_eq!(out.reached, extreme_meets, "{context}");
                // La regla de nulos: las tres columnas son nulas si y solo si no llegó.
                assert_eq!(out.price.is_some(), out.reached, "{context}");
                assert_eq!(out.time.is_some(), out.reached, "{context}");
                assert_eq!(out.id.is_some(), out.reached, "{context}");
                // Invariante 2: ordenado dentro del overshoot y sin pasar del extremo.
                if let Some((price, time, id)) = out.hit() {
                    reached_total += 1;
                    assert!(ev.confirm_id(&series) < id && id <= ev.extreme_id(&series));
                    assert!(ev.confirm_time(&series) < time && time <= ev.extreme_time(&series));
                    let price = price as i64;
                    if ev.direction == 1 {
                        assert!(price <= ev.extreme_price, "{context}");
                    } else {
                        assert!(price >= ev.extreme_price, "{context}");
                    }
                } else {
                    missed_total += 1;
                }
            }
            for (threads, order) in [(4, &in_order), (4, &shuffled), (2, &shuffled)] {
                let again =
                    run(&series, &evs, &cuts, order, threads, (&lots, &rows), cost).unwrap();
                assert_eq!(
                    again, baseline,
                    "semilla {seed}, cost {cost}, {threads} hilos"
                );
            }
            // Otros cortes (más finos, hasta de un tick) y otros lotes: las mismas filas.
            let other_bounds = split(&mut rng, series.len(), 7);
            let other_cuts: Vec<usize> = other_bounds.iter().skip(1).map(|&(lo, _)| lo).collect();
            let order: Vec<usize> = (0..other_bounds.len()).rev().collect();
            let other_lots = skeleton(&mut rng, evs.len(), 3);
            let again = run(
                &series,
                &evs,
                &other_cuts,
                &order,
                3,
                (&other_lots, &rows),
                cost,
            )
            .unwrap();
            assert_eq!(again, baseline, "semilla {seed}, cost {cost}, otros cortes");
        }
    }
    // La prueba solo vale si ejercita las dos ramas.
    assert!(reached_total > 100, "solo {reached_total} eventos llegaron");
    assert!(
        missed_total > 100,
        "solo {missed_total} eventos no llegaron"
    );
}
