"""`l1_hour_ticks.py` contra un lago local de L1 con `consolidated.parquet` sintéticos.

Precios en centavos (en el archivo van como `decimal128(18, 8)`). Lado: C = compra
(`is_buyer_maker` falso), V = venta (verdadero). Cada hora del 2026-08-10 es un caso aparte, un row
group por hora; las horas de 2026-09-10 prueban los bordes y la hora partida en dos row groups.

Hora 01, «clases»: diez ticks, nueve pares (tiempo en s desde HH:00:00; precio en centavos):

    tick  t  precio lado  par que lo cierra                          clase       |r|
     0    1  10000  V
     1    2  10020  C     V→C sube    +0,002                         bounce      0p1_0p3
     2    2  10020  C     plano (espera 0)
     3    2  10100  C     C→C sube    +80/10020 = 0,00798 (espera 0) with_side   0p3_1
     4    3  10000  V     C→V baja    −100/10100 = 0,0099            bounce      0p3_1
     5    3   9900  V     V→V baja    −0,01 exacto (espera 0)        with_side   ge_1
     6    4  10000  V     V→V sube    +100/9900 = 0,0101             other       ge_1
     7    5  10010  C     V→C sube    +0,001 exacto                  bounce      0p1_0p3
     8    6  10000  C     C→C baja    −10/10010 = 0,000999           other       lt_0p1
     9    6  10030  V     C→V sube    +0,003 exacto (espera 0)       other       0p3_1

Instantes: [0] [1 2 3] [4 5] [6] [7] [8 9]: 6, de ellos 3 con 2 o más ticks. Rangos: 0,00798 (los
tres ticks de un solo lado), 0,0101 (4 y 5, un solo lado) y 0,003 exacto (8 y 9, lados mezclados).
Puntas: solo el tick 5 (baja 1 % y vuelve a 10000): de tamaño 0,3 y 1; coherente (baja con venta).
El tick 3 sube y baja, pero su salto neto (−0,002) no es menor que 0,0015: no es punta.

Hora 02, «puntas»: doce ticks con un segundo entre uno y otro (tick: precio lado):
    10000C 10100C 10000C 10000V 10100V 10000V 10000V 10200C 10000C 10000C 10100C 9900C
Puntas: tick 1 (sube 1 % con compra: coherente; vuelve −0,0099: solo de 0,3), tick 4 (sube con venta:
sin lado coherente; solo de 0,3) y tick 7 (sube 2 % con compra y vuelve −0,0196: de 0,3 y de 1,
coherente). El tick 10 sube y baja 2 %, pero termina −1 % abajo del tick 9: no es punta.

Hora 03, «integridad»: ids 500 502 501 503 (un salto de 2 y uno atrás) en segundos 1 a 4, precios
100 110 100 110. Con θ = 0,05 el orden del archivo da 3 giros y el orden por id (100 100 110 110), 1.

Hora 04, «zigzag», precios (seg): 100(1,0) | 100 112(2,1) | 100(2,9) | 112(3,0) | 112 100(4,0) |
100 112 100(5,0). El segundo tick de las 4,0 es una venta; los demás, compras. Diez ticks, seis
instantes, cinco segundos (hasta 3 ticks). Con θ = 0,05 (los mínimos para un 12 %):
    stored      100 100 112 100 112 112 100 100 112 100                → 6 giros
    by_id       igual a stored (ids crecientes)                        → 6
    per_instant 100 112 100 112 100 100                                → 4
    per_second  100 100 112 112 100 (mediana n//2 de cada segundo)     → 2
Con θ = 0,15 no hay ningún giro. Rangos de los instantes con 2 ticks o más: 0,12 los tres; uno
solo de ellos (4,0) con lados mezclados.

2026-09-10: grupo 0 = 04:59:59,999999 (10000), 05:00:00,000000 (10100), 05:30:00 (10200); grupo 1 =
05:59:59,999999 (10300), 06:00:00,000000 (10400). La hora 05 entra con 3 ticks (del 101 al 103) y
parte entre los dos row groups; la 04 y la 06 tienen 1 tick cada una.
"""

import csv
import datetime
import importlib.util
import re
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
SERIES = "provider=binance/market=spot/asset=BTCUSDT"
DEC = pa.decimal128(18, 8)
SCHEMA = pa.schema(
    [
        ("agg_trade_id", pa.int64()),
        ("price", DEC),
        ("is_buyer_maker", pa.bool_()),
        ("transact_time", pa.int64()),
    ]
)
COLUMNS = ("agg_trade_id", "price", "is_buyer_maker", "transact_time")
LAST_LINE = re.compile(
    r"hour ticks: hours=(?P<hours>\d+) ticks=(?P<ticks>\d+) pared_s=(?P<pared>\S+)$"
)
SIZES = ("lt_0p1", "0p1_0p3", "0p3_1", "ge_1")

C, V = False, True


def at(day: str, hour: int, seconds: float = 0) -> int:
    """µs desde la época de `day` (YYYY-MM-DD, UTC) a las `hour`:00:00 más `seconds`."""
    midnight = datetime.datetime.fromisoformat(day).replace(tzinfo=datetime.UTC)
    return (
        round(midnight.timestamp() * 1_000_000)
        + hour * 3_600_000_000
        + round(seconds * 1_000_000)
    )


def hour_ticks(hour: int, ticks: list[tuple], day: str = "2026-08-10") -> list[tuple]:
    """`(segundos, centavos, lado)` de una hora → `(µs, centavos, lado)` del archivo."""
    return [(at(day, hour, s), cents, side) for s, cents, side in ticks]


CLASSES_HOUR = hour_ticks(
    1,
    [
        (1, 10000, V),
        (2, 10020, C),
        (2, 10020, C),
        (2, 10100, C),
        (3, 10000, V),
        (3, 9900, V),
        (4, 10000, V),
        (5, 10010, C),
        (6, 10000, C),
        (6, 10030, V),
    ],
)
SPIKES_HOUR = hour_ticks(
    2,
    [
        (i + 1, cents, side)
        for i, (cents, side) in enumerate(
            [
                (10000, C),
                (10100, C),
                (10000, C),
                (10000, V),
                (10100, V),
                (10000, V),
                (10000, V),
                (10200, C),
                (10000, C),
                (10000, C),
                (10100, C),
                (9900, C),
            ]
        )
    ],
)
INTEGRITY_HOUR = hour_ticks(
    3, [(1, 10000, C), (2, 11000, C), (3, 10000, V), (4, 11000, V)]
)
INTEGRITY_IDS = [500, 502, 501, 503]
ZIGZAG_HOUR = hour_ticks(
    4,
    [
        (1.0, 10000, C),
        (2.1, 10000, C),
        (2.1, 11200, C),
        (2.9, 10000, C),
        (3.0, 11200, C),
        (4.0, 11200, C),
        (4.0, 10000, V),
        (5.0, 10000, C),
        (5.0, 11200, C),
        (5.0, 10000, C),
    ],
)
AUGUST = [CLASSES_HOUR, SPIKES_HOUR, INTEGRITY_HOUR, ZIGZAG_HOUR]


def load():
    spec = importlib.util.spec_from_file_location(
        "l1_hour_ticks", SCRIPTS / "l1_hour_ticks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def probe():
    return load()


def write_month(root: Path, month: str, groups: list[list[tuple]], ids=None, **kwargs):
    """Un `consolidated.parquet` con un row group por lista de `(µs, centavos, vendió)`.

    `agg_trade_id` = 1000 + posición global del tick, salvo que `ids` lo fije.
    """
    year, number = month.split("-")
    directory = root / SERIES / f"year={year}/month={number}"
    directory.mkdir(parents=True, exist_ok=True)
    position = 0
    with pq.ParquetWriter(
        directory / "consolidated.parquet", SCHEMA, **kwargs
    ) as writer:
        for group in groups:
            size = len(group)
            writer.write_table(
                pa.table(
                    {
                        "agg_trade_id": (
                            ids[position : position + size]
                            if ids
                            else [1000 + position + i for i in range(size)]
                        ),
                        "price": pa.array(
                            [Decimal(cents).scaleb(-2) for _, cents, _ in group],
                            type=DEC,
                        ),
                        "is_buyer_maker": [sold for _, _, sold in group],
                        "transact_time": [time for time, _, _ in group],
                    },
                    schema=SCHEMA,
                )
            )
            position += size


def august_ids() -> list[int]:
    """Ids crecientes salvo los de la hora de integridad, que traen los suyos."""
    ids, next_id = [], 1000
    for group in AUGUST:
        if group is INTEGRITY_HOUR:
            ids += INTEGRITY_IDS
        else:
            ids += [next_id + i for i in range(len(group))]
        next_id += 100
    return ids


@pytest.fixture
def lake(tmp_path):
    root = tmp_path / "l1"
    write_month(root, "2026-08", AUGUST, ids=august_ids())
    write_month(
        root,
        "2026-09",
        [
            [
                (at("2026-09-10", 4, 3599.999999), 10000, C),
                (at("2026-09-10", 5, 0), 10100, C),
                (at("2026-09-10", 5, 1800), 10200, C),
            ],
            [
                (at("2026-09-10", 5, 3599.999999), 10300, C),
                (at("2026-09-10", 6, 0), 10400, C),
            ],
        ],
    )
    return root


def argv(root: Path, out: Path, hours: str, *extra) -> list:
    return ["--hours", hours, "--landing-root", str(root), "--out", str(out), *extra]


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    """`{hora: {medida: valor}}`."""
    result: dict[str, dict[str, str]] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            result.setdefault(row["hour"], {})[row["measure"]] = row["value"]
    return result


def measure(probe, lake, tmp_path, hour: str, *extra) -> dict[str, str]:
    out = tmp_path / "salida.csv"
    assert probe.main(argv(lake, out, hour, *extra)) == 0
    return read_csv(out)[hour]


def grid(rows: dict[str, str], name: str) -> dict[str, list[int]]:
    return {
        kind: [int(rows[f"{name}.{kind}.{size}"]) for size in SIZES]
        for kind in ("bounce", "with_side", "other")
    }


def test_clases_tamanos_y_bordes_a_mano(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T01")
    assert (rows["ticks"], rows["pairs"], rows["pairs_flat"]) == ("10", "9", "1")
    # |r| justo en el borde: 0,001 → 0p1_0p3; 0,003 → 0p3_1; 0,01 → ge_1.
    assert grid(rows, "pairs") == {
        "bounce": [0, 2, 1, 0],
        "with_side": [0, 0, 1, 1],
        "other": [1, 0, 1, 1],
    }
    assert grid(rows, "pairs_zero_wait") == {
        "bounce": [0, 0, 0, 0],
        "with_side": [0, 0, 1, 1],
        "other": [0, 0, 1, 0],
    }
    # |r| de los tres `bounce`: 0,001, 0,002 y 100/10100 (interpolación lineal de los cuantiles).
    low, mid, high = 0.001, 0.002, 100 / 10100
    assert float(rows["bounce_p50"]) == pytest.approx(mid)
    assert float(rows["bounce_p90"]) == pytest.approx(mid + 0.8 * (high - mid))
    assert float(rows["bounce_p99"]) == pytest.approx(mid + 0.98 * (high - mid))
    assert float(rows["bounce_max"]) == pytest.approx(high)
    assert low < mid < high


def test_instantes_y_un_instante_de_un_solo_lado(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T01")
    assert (rows["instants"], rows["instants_multi"]) == ("6", "3")
    assert [rows[f"instants_range.{n}"] for n in ("ge_0p1", "ge_0p3", "ge_1")] == [
        "3",
        "3",
        "1",
    ]
    # De los tres con rango ancho, el de 8 y 9 mezcla lados: quedan dos (y uno en ge_1).
    assert [
        rows[f"instants_range_one_side.{n}"] for n in ("ge_0p1", "ge_0p3", "ge_1")
    ] == ["2", "2", "1"]
    assert (rows["seconds_with_ticks"], rows["max_ticks_in_second"]) == ("6", "3")


def test_integridad_exacta_en_la_hora_de_clases(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T01")
    assert [rows[k] for k in ("id_gaps", "id_backward", "time_backward")] == [
        "0",
        "0",
        "0",
    ]
    assert [
        rows[k] for k in ("first_price", "last_price", "min_price", "max_price")
    ] == [
        "100",
        "100.3",
        "99",
        "101",
    ]


def test_puntas_con_lado_coherente_y_sin_el(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T02")
    assert (rows["spikes.ge_0p3"], rows["spikes_side_ok.ge_0p3"]) == ("3", "2")
    assert (rows["spikes.ge_1"], rows["spikes_side_ok.ge_1"]) == ("1", "1")
    # La hora de clases tiene una sola punta y su lado es coherente.
    other = measure(probe, lake, tmp_path, "2026-08-10T01")
    assert (other["spikes.ge_0p3"], other["spikes_side_ok.ge_0p3"]) == ("1", "1")
    assert (other["spikes.ge_1"], other["spikes_side_ok.ge_1"]) == ("1", "1")


def test_ids_invertidos_cambian_los_giros_entre_stored_y_by_id(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T03", "--thetas", "0.05")
    assert (rows["ticks"], rows["id_gaps"], rows["id_backward"]) == ("4", "2", "1")
    assert rows["time_backward"] == "0"
    assert (rows["first_price"], rows["last_price"]) == ("100", "110")
    assert (rows["min_price"], rows["max_price"]) == ("100", "110")
    assert rows["turns.0.05.stored"] == "3"
    assert rows["turns.0.05.by_id"] == "1"


def test_zigzag_con_giros_conocidos_en_las_cuatro_series(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T04", "--thetas", "0.05,0.15")
    assert [
        rows[f"turns.0.05.{s}"]
        for s in ("stored", "by_id", "per_instant", "per_second")
    ] == ["6", "6", "4", "2"]
    assert all(
        rows[f"turns.0.15.{s}"] == "0"
        for s in ("stored", "by_id", "per_instant", "per_second")
    )
    assert (rows["instants"], rows["instants_multi"]) == ("6", "3")
    assert (rows["seconds_with_ticks"], rows["max_ticks_in_second"]) == ("5", "3")
    assert [rows[f"instants_range.{n}"] for n in ("ge_0p1", "ge_0p3", "ge_1")] == [
        "3",
        "3",
        "3",
    ]
    # El instante de las 4,0 mezcla lados.
    assert rows["instants_range_one_side.ge_1"] == "2"


def test_los_umbrales_por_defecto_son_los_de_la_card(probe, lake, tmp_path):
    rows = measure(probe, lake, tmp_path, "2026-08-10T04")
    names = [k for k in rows if k.startswith("turns.")]
    assert names == [
        f"turns.{theta}.{serie}"
        for theta in ("0.00098052", "0.00307035", "0.00961428", "0.02057799")
        for serie in ("stored", "by_id", "per_instant", "per_second")
    ]
    # Con el 2 % por debajo del 12 % de cada oscilación, per_second ve las mismas 2 vueltas.
    assert rows["turns.0.02057799.per_second"] == "2"


def test_los_bordes_de_la_hora_y_la_hora_partida_en_dos_row_groups(
    probe, lake, tmp_path, capsys
):
    out = tmp_path / "salida.csv"
    hours = "2026-09-10T04,2026-09-10T05,2026-09-10T06"
    assert probe.main(argv(lake, out, hours)) == 0
    rows = read_csv(out)
    # 05:00:00,000000 entra; 06:00:00,000000 no; 04:59:59,999999 no entra en la 05.
    assert rows["2026-09-10T05"]["ticks"] == "3"
    assert [
        rows["2026-09-10T05"][k]
        for k in ("first_price", "last_price", "min_price", "max_price")
    ] == ["101", "103", "101", "103"]
    assert rows["2026-09-10T05"]["pairs"] == "2"
    assert (rows["2026-09-10T04"]["ticks"], rows["2026-09-10T06"]["ticks"]) == (
        "1",
        "1",
    )
    assert rows["2026-09-10T06"]["first_price"] == "104"
    # Una hora de un solo tick: sin pares, sin cuantiles y sin giros.
    assert rows["2026-09-10T04"]["pairs"] == "0"
    assert rows["2026-09-10T04"]["bounce_p50"] == ""
    assert rows["2026-09-10T04"]["turns.0.00098052.stored"] == "0"
    stdout = capsys.readouterr().out
    final = LAST_LINE.match(stdout.strip().splitlines()[-1])
    assert final and (final["hours"], final["ticks"]) == ("3", "5")


def test_lee_solo_los_row_groups_que_tocan_la_hora(probe, lake, tmp_path, monkeypatch):
    calls = []
    original = pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, **kwargs):
        calls.append((i, tuple(columns)))
        return original(self, i, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    measure(probe, lake, tmp_path, "2026-08-10T03")  # el tercer grupo de agosto
    assert calls == [(2, COLUMNS)]
    calls.clear()
    measure(probe, lake, tmp_path, "2026-09-10T05")  # el borde cae en los dos grupos
    assert calls == [(0, COLUMNS), (1, COLUMNS)]
    calls.clear()
    measure(probe, lake, tmp_path, "2026-09-10T04")  # solo el primero
    assert calls == [(0, COLUMNS)]


def test_sin_estadisticas_recorre_el_archivo_y_da_lo_mismo(
    probe, tmp_path, monkeypatch
):
    root = tmp_path / "l1"
    write_month(root, "2026-08", AUGUST, ids=august_ids(), write_statistics=False)
    calls = []
    original = pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, **kwargs):
        calls.append(i)
        return original(self, i, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    rows = measure(probe, root, tmp_path, "2026-08-10T01")
    assert calls == [0, 1, 2, 3]
    assert (rows["ticks"], rows["pairs"]) == ("10", "9")
    assert grid(rows, "pairs")["bounce"] == [0, 2, 1, 0]


def test_una_hora_sin_ticks_da_codigo_1_y_sigue_con_las_demas(
    probe, lake, tmp_path, capsys
):
    out = tmp_path / "salida.csv"
    assert probe.main(argv(lake, out, "2026-08-10T09,2026-08-10T01")) == 1
    stdout = capsys.readouterr().out
    assert "FALLO hora 2026-08-10T09: sin ticks en" in stdout
    assert stdout.strip().splitlines()[-1].startswith("hour ticks: hours=1 ticks=10 ")
    assert list(read_csv(out)) == ["2026-08-10T01"]


def test_un_mes_sin_archivo_da_codigo_1(probe, lake, tmp_path, capsys):
    out = tmp_path / "salida.csv"
    assert probe.main(argv(lake, out, "2026-07-10T01,2026-08-10T02")) == 1
    stdout = capsys.readouterr().out
    assert "FALLO hora 2026-07-10T01: falta el archivo" in stdout
    assert list(read_csv(out)) == ["2026-08-10T02"]


def test_archivo_ilegible_da_codigo_1_y_no_escribe_el_csv(
    probe, lake, tmp_path, capsys
):
    path = lake / SERIES / "year=2026/month=08/consolidated.parquet"
    path.write_bytes(b"no es parquet")
    out = tmp_path / "salida.csv"
    assert probe.main(argv(lake, out, "2026-08-10T01")) == 1
    stdout = capsys.readouterr().out
    assert "FALLO hora 2026-08-10T01: no se pudo leer" in stdout
    assert stdout.strip().splitlines()[-1].startswith("hour ticks: hours=0 ticks=0 ")
    assert not out.exists()


def test_el_csv_y_el_log_traen_todas_las_medidas(probe, lake, tmp_path, capsys):
    out = tmp_path / "salida.csv"
    assert probe.main(argv(lake, out, "2026-08-10T02,2026-08-10T01")) == 0
    assert out.read_text().splitlines()[0] == "hour,measure,value"
    rows = read_csv(out)
    assert list(rows) == ["2026-08-10T02", "2026-08-10T01"]  # el orden dado
    stdout = capsys.readouterr().out
    lines = [ln for ln in stdout.splitlines() if ln.startswith("hora ")]
    assert [ln.split(":")[0] for ln in lines] == [
        "hora 2026-08-10T02",
        "hora 2026-08-10T01",
    ]
    for name in rows["2026-08-10T01"]:
        assert f" {name}=" in lines[1], name
    assert "ticks=10 " in lines[1] and "first_price=100 " in lines[1]
    assert re.search(r"pared_s=\d", lines[1])
    assert f"tabla en {out}" in stdout
    assert LAST_LINE.match(stdout.strip().splitlines()[-1])


def test_out_directorio_usa_el_nombre_por_defecto(probe, lake, tmp_path):
    out = tmp_path / "resultados"
    args = ["--hours", "2026-08-10T01", "--landing-root", str(lake), "--out", f"{out}/"]
    assert probe.main(args) == 0
    assert (out / "l1_hour_ticks.csv").is_file()


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (10_000_000_000, "100"),
        (10_000_000_001, "100.00000001"),
        (10_030_000_000, "100.3"),
        (1, "0.00000001"),
        (123_456_789_012_345, "1234567.89012345"),
    ],
)
def test_price_text_es_exacto(probe, value, text):
    assert probe.price_text(value) == text


def test_turns_sigue_el_pseudocodigo_de_la_card(probe):
    # Sube 12 %, baja 12 %, sube 12 %: tres giros con θ = 0,05; ninguno con θ = 0,15.
    assert probe.turns([100.0, 112.0, 100.0, 112.0], 0.05) == 3
    assert probe.turns([100.0, 112.0, 100.0, 112.0], 0.15) == 0
    assert probe.turns([100.0], 0.05) == 0
    # El primer movimiento puede ser a la baja.
    assert probe.turns([100.0, 94.0, 100.0], 0.05) == 2


def test_no_importa_ninguna_capa():
    source = (SCRIPTS / "l1_hour_ticks.py").read_text()
    imports = re.findall(r"^\s*(?:import|from)\s+(\S+)", source, re.MULTILINE)
    assert not [m for m in imports if re.match(r"(dc_|l[123]_|viz_|ops_|pyutils)", m)]


@pytest.mark.parametrize(
    "extra",
    [
        [],  # falta --hours
        ["--hours", ""],
        ["--hours", "2026-08-10"],
        ["--hours", "2026-08-10T24"],
        ["--hours", "2026-8-10T01"],
        ["--hours", "2026-02-31T01"],
        ["--hours", "2026-08-10T01,2026-08-10T01"],
        ["--hours", "2026-08-10T01", "--thetas", ""],
        ["--hours", "2026-08-10T01", "--thetas", "0"],
        ["--hours", "2026-08-10T01", "--thetas", "1.5"],
        ["--hours", "2026-08-10T01", "--thetas", "uno"],
        ["--hours", "2026-08-10T01", "--thetas", "0.01,0.010"],
    ],
)
def test_args_invalidos_dan_codigo_2(probe, extra, tmp_path):
    with pytest.raises(SystemExit) as raised:
        probe.main(["--landing-root", str(tmp_path), *extra])
    assert raised.value.code == 2


def test_sin_raiz_y_sin_ops_results_uri_es_uso(probe, monkeypatch):
    monkeypatch.delenv("OPS_RESULTS_URI", raising=False)
    with pytest.raises(SystemExit) as raised:
        probe.main(["--hours", "2026-08-10T01"])
    assert raised.value.code == 2


def test_out_fuera_de_results_es_uso(probe, lake, monkeypatch):
    monkeypatch.setenv("OPS_RESULTS_URI", "gs://proyecto-ops/results/ejecucion/")
    with pytest.raises(SystemExit) as raised:
        probe.main(
            [
                "--hours",
                "2026-08-10T01",
                "--landing-root",
                str(lake),
                "--out",
                "gs://otro/x.csv",
            ]
        )
    assert raised.value.code == 2
