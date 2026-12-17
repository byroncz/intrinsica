-- extended_version: 1.0.0
-- Familia L2e: medidas del punto de equilibrio por evento, sobre events de L2
-- unido a breakeven (1:1 por (theta, confirm_agg_trade_id)). `extended_cost` es
-- una relación de una fila con el cost de la corrida de breakeven.
--
-- Aritmética exacta donde decide el signo: be_level y el numerador de net_osv se
-- calculan en DECIMAL, con confirm_price y extreme_price pasados a DECIMAL(38,8)
-- antes de multiplicar (con DECIMAL(18,8) DuckDB falla con «Overflow in
-- multiplication»). Solo la división final es DOUBLE. net_osv >= 0 exactamente
-- cuando el extremo cumple el nivel, es decir, cuando be_reached es verdadero.
-- ceiling, be_duration, ceiling_duration y be_excess son nulas si y solo si
-- be_reached es falso: nunca NaN ni infinitos (el divisor reference_price * theta
-- es positivo).
--
-- Un evento sin fila en breakeven no da una fila con nulos: be_reached llama a
-- error(). La unión es un LEFT JOIN para que el error nombre el evento en vez de
-- perder la fila en silencio.
CREATE OR REPLACE VIEW extended AS
WITH j AS (
    SELECT
        e.theta,
        e.confirm_agg_trade_id,
        e.* EXCLUDE (
            theta, confirm_agg_trade_id,
            reference_price, reference_time, reference_agg_trade_id,
            confirm_price, confirm_time,
            extreme_price, extreme_time, extreme_agg_trade_id,
            direction
        ),
        c.cost,
        CASE WHEN b.confirm_agg_trade_id IS NULL THEN error(
            'extended: el evento (theta=' || e.theta::VARCHAR
            || ', confirm_agg_trade_id=' || e.confirm_agg_trade_id::VARCHAR
            || ') no tiene fila en breakeven'
        ) ELSE b.be_reached END AS be_reached,
        e.confirm_price::DECIMAL(38,8)
            * (1 + e.direction::DECIMAL(38,8) * c.cost) AS be_level,
        abs(e.extreme_price::DECIMAL(38,8) - e.confirm_price::DECIMAL(38,8))
            - e.confirm_price::DECIMAL(38,8) * c.cost AS net_numerator,
        e.reference_price::DOUBLE * e.theta::DOUBLE AS unit,
        b.be_price,
        b.be_time,
        e.confirm_time,
        e.extreme_time
    FROM events AS e
    CROSS JOIN extended_cost AS c
    LEFT JOIN breakeven AS b
        ON e.theta = b.theta AND e.confirm_agg_trade_id = b.confirm_agg_trade_id
)
SELECT
    theta,
    confirm_agg_trade_id,
    * EXCLUDE (
        theta, confirm_agg_trade_id, cost, be_reached, be_level, net_numerator,
        unit, be_price, be_time, confirm_time, extreme_time
    ),
    cost,
    be_reached,
    be_level,
    net_numerator::DOUBLE / unit AS net_osv,
    CASE WHEN be_reached THEN net_numerator::DOUBLE / unit END AS ceiling,
    CASE WHEN be_reached THEN be_time - confirm_time END AS be_duration,
    CASE WHEN be_reached THEN extreme_time - be_time END AS ceiling_duration,
    CASE WHEN be_reached
        THEN abs(be_price::DECIMAL(38,8) - be_level)::DOUBLE / unit END AS be_excess
FROM j;
