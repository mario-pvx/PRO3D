"""Eine Förderprognose aus den gespeicherten Hauptkomponenten.

Die Schätzung nutzt ``yearly_pools``, ``regression_frame`` und ``fit_one``.
Leere pc1–pc5 werden mit der gespeicherten PCA projiziert. Jahre ohne Zeilen
in der Embedding-Tabelle müssen vorher mit ``src/fetch_nsb.py`` und
``src/embeddings.py`` gefüllt werden.

Terminaleingabe:

python3 predict.py \
  --energy-field 6_POWER_AND_STORAGE \
  --pool mean \
  --table spacy \
  --lag 1 \
  --components 1,2,3,5 \
  --year 2025

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.database import DB_PATH, EMBEDDING_TABLES, PC_COLUMNS, get_connection
from src.modeling import (
    ENERGY_FIELDS,
    FUNDING_YEAR_FROM,
    FUNDING_YEAR_TO,
    POOLS,
    fit_one,
    query_funding,
    regression_frame,
    yearly_pools,
)
from src.pca_features import pca_model_path, project_table


def parse_components(text: str) -> list[int]:
    """``2,4`` wird zu den Indizes 2 und 4, nicht zu den ersten n Komponenten."""
    parts = [piece.strip() for piece in text.split(",") if piece.strip()]
    if not parts:
        raise ValueError("Komponenten fehlen.")
    indexes: list[int] = []
    for piece in parts:
        if not piece.isdigit():
            raise ValueError("Komponenten müssen eine Teilmenge von 1 bis 5 sein.")
        value = int(piece)
        if value not in range(1, 6) or value in indexes:
            raise ValueError("Komponenten müssen eine Teilmenge von 1 bis 5 sein.")
        indexes.append(value)
    return indexes


def lag_years(year: int, lag: int) -> list[int]:
    """Jahre T-lag bis T-1, dieselbe Spanne wie in ``regression_frame``."""
    return list(range(year - lag, year))


def lag_year_status(
    table: str,
    years: list[int],
    *,
    db_path: Path | str,
) -> tuple[list[int], list[int]]:
    """Jahre ohne Zeile und Jahre, deren pc1–pc5 noch leer sind."""
    if table not in EMBEDDING_TABLES:
        raise ValueError(f"Unbekannte Tabelle: {table}.")
    if not years:
        return [], []
    placeholders = ", ".join("?" for _ in years)
    open_components = " OR ".join(f"{column} IS NULL" for column in PC_COLUMNS)
    with get_connection(db_path) as connection:
        found = connection.execute(
            f"""
            SELECT year,
                   COUNT(*) AS n,
                   SUM(CASE WHEN {open_components} THEN 1 ELSE 0 END) AS open_pcs
            FROM {table}
            WHERE year IN ({placeholders})
            GROUP BY year
            """,
            tuple(years),
        ).fetchall()
    present = {int(row["year"]): row for row in found}
    missing = [year for year in years if year not in present]
    empty_pcs = [year for year in years if year in present and int(present[year]["open_pcs"] or 0) > 0]
    return missing, empty_pcs


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def _echo(energy_field: str, pool: str, table: str, lag: int, components: list[int], year: int) -> str:
    chosen = ",".join(str(index) for index in components)
    return (
        f"energy_field={energy_field} pool={pool} table={table} "
        f"lag={lag} components={chosen} year={year}"
    )


def _missing_rows_message(table: str, years: list[int]) -> str:
    listed = ", ".join(str(year) for year in years)
    verb = "hat" if len(years) == 1 else "haben"
    return (
        f"{listed} {verb} keine Einträge in {table}. "
        "Bitte src/fetch_nsb.py und src/embeddings.py selbst ausführen."
    )


def forecast(
    *,
    energy_field: str,
    pool: str,
    table: str,
    lag: int,
    components: list[int],
    year: int,
    db_path: Path,
    pca_dir: Path | str | None = None,
) -> int:
    """Prüft das Lag-Fenster in der Datenbank und druckt dann eine Prognose."""
    window = lag_years(year, lag)
    missing, empty_pcs = lag_year_status(table, window, db_path=db_path)
    if missing:
        return _fail(_missing_rows_message(table, missing))
    if empty_pcs:
        try:
            project_table(table, db_path=db_path, output_dir=pca_dir, years=empty_pcs)
        except FileNotFoundError:
            name = pca_model_path(table, pca_dir).name
            return _fail(f"PCA-Datei fehlt: {name}.")
        except (RuntimeError, ValueError) as exc:
            return _fail(f"Projektion mit der gespeicherten PCA nicht möglich ({exc}).")
    yearly = yearly_pools(table, n_components=5, pool=pool, db_path=db_path)
    funding_rows = query_funding(db_path=db_path)
    outcome = fit_one(
        yearly,
        funding_rows,
        pool=pool,
        lag=lag,
        n_components=5,
        components=components,
        energy_field=energy_field,
        year_from=FUNDING_YEAR_FROM,
        year_to=FUNDING_YEAR_TO,
    )
    if outcome["model"] is None:
        return _fail(outcome["reason"] or "OLS nicht schätzbar.")
    preview = regression_frame(
        yearly,
        [{"year": year, "energy_field": energy_field, "funding_amount": 0.0}],
        energy_field=energy_field,
        lag=lag,
        n_components=5,
        pool=pool,
        year_from=year,
        year_to=year,
    )
    if preview.empty:
        return _fail(f"Lag-Fenster für {year} ist leer.")
    predicted = float(outcome["model"].predict(preview).iloc[0])
    print(_echo(energy_field, pool, table, lag, components, year))
    print(f"{predicted:.12g}")
    return 0


def main(
    argv: list[str] | None = None,
    *,
    db_path: Path | str | None = None,
    pca_dir: Path | str | None = None,
) -> int:
    """CLI: ``python predict.py --energy-field ... --components 2,4 --year 2025``."""
    parser = argparse.ArgumentParser(
        description="Prognose der Förderung für ein Jahr aus verzögerten Hauptkomponenten."
    )
    parser.add_argument("--energy-field", required=True)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--table", required=True)
    parser.add_argument("--lag", type=int, default=1)
    parser.add_argument("--components", required=True, help="Teilmenge von 1 bis 5, z.B. 2,4")
    parser.add_argument("--year", type=int, required=True)
    args = parser.parse_args(argv)
    if args.energy_field not in ENERGY_FIELDS:
        return _fail(f"Unbekanntes Energiefeld: {args.energy_field}.")
    if args.pool not in POOLS:
        return _fail("Pool muss mean oder median sein.")
    if args.table not in EMBEDDING_TABLES:
        return _fail(f"Unbekannte Tabelle: {args.table}.")
    if args.lag < 1:
        return _fail("lag muss mindestens 1 sein.")
    try:
        components = parse_components(args.components)
    except ValueError as exc:
        return _fail(str(exc))
    database = Path(db_path) if db_path is not None else DB_PATH
    if not database.is_file():
        return _fail(f"Datenbank fehlt: {database}.")
    return forecast(
        energy_field=args.energy_field,
        pool=args.pool,
        table=args.table,
        lag=args.lag,
        components=components,
        year=args.year,
        db_path=database,
        pca_dir=pca_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
