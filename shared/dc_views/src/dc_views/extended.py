"""Vista `extended` de L2e: medidas del punto de equilibrio sobre `events` y `breakeven`."""

from decimal import Decimal, InvalidOperation
from importlib.resources import files
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
from pyutils import resolve_fs

from dc_views.derived import open_relation

EXTENDED_VERSION = "1.0.0"

__all__ = ["EXTENDED_VERSION", "load_extended"]

_COST_KEY = b"cost"
_COST_TYPE = pa.decimal128(9, 8)


def parse_cost(value: Decimal | str | float, origin: str) -> Decimal:
    """`cost` como Decimal exacto: una fracción `0 < cost < 1` con 8 decimales como máximo."""
    try:
        cost = Decimal(str(value).strip())
        scaled = cost.scaleb(8)
        exact = scaled == scaled.to_integral_value()
    except (InvalidOperation, ValueError) as error:
        raise ValueError(
            f"cost {value!r} ({origin}) no es un número decimal"
        ) from error
    if not exact:
        raise ValueError(f"cost {value!r} ({origin}) no es exacto a 8 decimales")
    if not 0 < cost < 1:
        raise ValueError(f"cost {value!r} ({origin}) debe cumplir 0 < cost < 1")
    return cost


def _breakeven_files(source: str | Path) -> list[tuple[pafs.FileSystem, str]]:
    """Los archivos `breakeven.parquet` que cubre una ruta: el archivo mismo o los de una raíz."""
    fs, path = resolve_fs(source)
    if path.endswith(".parquet"):
        return [(fs, path)]
    infos = fs.get_file_info(pafs.FileSelector(path, recursive=True))
    return [
        (fs, info.path)
        for info in sorted(infos, key=lambda i: i.path)
        if info.is_file and info.base_name == "breakeven.parquet"
    ]


def _cost_of_files(source: str | Path) -> Decimal:
    """El `cost` de los metadatos de los archivos; error si falta o si dos archivos difieren."""
    found: dict[Decimal, str] = {}
    files_ = _breakeven_files(source)
    if not files_:
        raise ValueError(f"extended: no hay archivos breakeven.parquet en {source}")
    for fs, path in files_:
        metadata = pq.read_schema(path, filesystem=fs).metadata or {}
        if _COST_KEY not in metadata:
            raise ValueError(f"extended: {path} no trae el metadato `cost`")
        cost = parse_cost(metadata[_COST_KEY].decode(), path)
        found.setdefault(cost, path)
    if len(found) > 1:
        detail = ", ".join(f"{cost} en {path}" for cost, path in found.items())
        raise ValueError(
            f"extended: los archivos breakeven traen cost distinto: {detail}"
        )
    return next(iter(found))


def load_extended(
    con: duckdb.DuckDBPyConnection,
    events: pa.Table | str | Path,
    breakeven: pa.Table | str | Path,
    cost: Decimal | str | float | None = None,
) -> str:
    """Registra `events` y `breakeven`, crea `extended` y devuelve `EXTENDED_VERSION`.

    Cada relación es una tabla en memoria o una ruta (archivo `.parquet` o raíz hive), como en
    `load_derived`. `cost` sale de los metadatos de los archivos `breakeven.parquet` cuando
    `breakeven` es una ruta; si dos archivos traen valores distintos, falla con `ValueError`. Con una
    tabla en memoria es obligatorio. Si se entrega junto con una ruta, debe ser igual al de los
    archivos.
    """
    if isinstance(breakeven, pa.Table):
        if cost is None:
            raise ValueError(
                "extended: con breakeven en memoria, `cost` es obligatorio"
            )
        value = parse_cost(cost, "argumento")
    else:
        value = _cost_of_files(breakeven)
        if cost is not None and parse_cost(cost, "argumento") != value:
            raise ValueError(
                f"extended: cost {cost} no es el de los archivos ({value})"
            )
    con.register("events", open_relation("events", events))
    con.register("breakeven", open_relation("breakeven", breakeven))
    con.register("extended_cost", pa.table({"cost": pa.array([value], _COST_TYPE)}))
    con.execute(files("dc_views").joinpath("extended.sql").read_text(encoding="utf-8"))
    return EXTENDED_VERSION
