"""OLS der Förderung auf verzögerte Hauptkomponenten.

``data/fundings.xlsx`` füllt die Tabelle ``funding``. Je Energiefeld wird
``funding_amount`` der Jahre 2015–2024 auf die Pools von ``pc1``…``pcn`` der
vorherigen Lag-Jahre regressiert.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import statsmodels.formula.api as smf
from numpy.linalg import LinAlgError
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

from src.database import (
    EMBEDDING_TABLES,
    REPO_ROOT,
    get_connection,
    get_funding_by_key,
    init_db,
    insert_funding_batch,
    query_funding,
    update_funding,
)

WORKBOOK_PATH = REPO_ROOT / "data" / "fundings.xlsx"
FUNDING_YEAR_FROM = 2004
FUNDING_YEAR_TO = 2024
POOLS = ("mean", "median")

# Bezeichnungen aus fundings.xlsx, Spalte field.
FIELD_LABELS: dict[str, str] = {
    "ENERGY EFFICIENCY": "1_ENERGY_EFFICIENCY",
    "FOSSIL FUELS: OIL, GAS and COAL": "2_FOSSIL_FUELS",
    "RENEWABLE ENERGY SOURCES": "3_RENEWABLE_ENERGY",
    "NUCLEAR FISSION and FUSION": "4_NUCLEAR",
    "HYDROGEN and FUEL CELLS": "5_HYDROGEN_FUEL_CELLS",
    "POWER and STORAGE TECHNOLOGIES": "6_POWER_AND_STORAGE",
    "OTHER CROSS-CUTTING TECHNOLOGIES or RESEARCH": "7_CROSS_CUTTING",
    "UNALLOCATED": "8_UNALLOCATED",
}
ENERGY_FIELDS: tuple[str, ...] = tuple(FIELD_LABELS.values())


def funding_records_from_workbook(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Liest year, field und funding_amount und setzt die gespeicherten Feldcodes."""
    workbook = WORKBOOK_PATH if path is None else Path(path)
    if not workbook.is_file():
        raise FileNotFoundError(
            "Förderdatei fehlt: data/fundings.xlsx. "
            "Die Datei gehört ins Projekt unter data/fundings.xlsx."
        )
    frame = pd.read_excel(workbook, engine="openpyxl")
    frame.columns = [str(column).strip() for column in frame.columns]
    missing = [name for name in ("year", "field", "funding_amount") if name not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Spalten fehlen in der Förderdatei: {joined}")
    records: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        label = str(record["field"]).strip()
        if label not in FIELD_LABELS:
            raise ValueError(f"Unbekanntes Energiefeld in der Förderdatei: {label}")
        records.append(
            {
                "year": int(record["year"]),
                "energy_field": FIELD_LABELS[label],
                "funding_amount": float(record["funding_amount"]),
            }
        )
    keys = [(record["year"], record["energy_field"]) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Doppelte Kombination aus Jahr und Energiefeld in der Förderdatei")
    return records


def load_funding(
    path: Path | str | None = None,
    *,
    db_path: Path | str | None = None,
) -> tuple[int, int]:
    """Schreibt die Arbeitsmappe über die Funding-Helfer. Gibt (neu, aktualisiert) zurück."""
    init_db(db_path)
    records = funding_records_from_workbook(path)
    fresh: list[dict[str, Any]] = []
    updated = 0
    for record in records:
        existing = get_funding_by_key(record["year"], record["energy_field"], db_path=db_path)
        if existing is None:
            fresh.append(record)
            continue
        if not math.isclose(
            float(existing["funding_amount"]),
            float(record["funding_amount"]),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            update_funding(
                record["year"],
                record["energy_field"],
                {"funding_amount": record["funding_amount"]},
                db_path=db_path,
            )
            updated += 1
    insert_funding_batch(fresh, db_path=db_path)
    print(
        f"Förderung: {len(records)} Zeilen, {len(fresh)} neu, {updated} aktualisiert.",
        flush=True,
    )
    return len(fresh), updated


def _pc_columns(n_components: int) -> list[str]:
    if not 1 <= n_components <= 5:
        raise ValueError("n_components muss zwischen 1 und 5 liegen")
    return [f"pc{index}" for index in range(1, n_components + 1)]


def _check_table(table: str) -> str:
    if table not in EMBEDDING_TABLES:
        known = ", ".join(EMBEDDING_TABLES)
        raise ValueError(f"Unbekannte Embedding-Tabelle: {table}. Erlaubt: {known}")
    return table


def yearly_pools(
    table: str,
    *,
    n_components: int,
    pool: str,
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """Ein Wert je Komponente, Energiefeld und Jahr. Jeder Artikel zählt gleich."""
    if pool not in POOLS:
        raise ValueError("pool muss mean oder median sein")
    table = _check_table(table)
    columns = _pc_columns(n_components)
    selected = ", ".join(columns)
    with get_connection(db_path) as connection:
        found = connection.execute(
            f"SELECT year, energy_field, {selected} FROM {table}"
        ).fetchall()
    frame = pd.DataFrame([dict(row) for row in found], columns=["year", "energy_field", *columns])
    if frame.empty:
        return frame
    frame = frame.dropna(subset=columns)
    if frame.empty:
        return frame
    frame["year"] = frame["year"].astype(int)
    return frame.groupby(["energy_field", "year"], as_index=False)[columns].agg(pool)


def regression_frame(
    yearly: pd.DataFrame,
    funding_rows: list[dict[str, Any]],
    *,
    energy_field: str,
    lag: int,
    n_components: int,
    pool: str,
    year_from: int = FUNDING_YEAR_FROM,
    year_to: int = FUNDING_YEAR_TO,
) -> pd.DataFrame:
    """Eine Zeile je Förderjahr, dessen Lag-Fenster vollständig ist."""
    if lag < 1:
        raise ValueError("lag muss mindestens 1 sein")
    if pool not in POOLS:
        raise ValueError("pool muss mean oder median sein")
    if year_from > year_to:
        raise ValueError("funding year_from liegt nach year_to")
    columns = _pc_columns(n_components)
    records: list[dict[str, Any]] = []
    funding = [
        row
        for row in funding_rows
        if row["energy_field"] == energy_field and year_from <= int(row["year"]) <= year_to
    ]
    for row in funding:
        year = int(row["year"])
        window = list(range(year - lag, year))
        if yearly.empty:
            continue
        subset = yearly[
            (yearly["energy_field"] == energy_field) & (yearly["year"].isin(window))
        ]
        if set(int(value) for value in subset["year"]) != set(window):
            continue
        reduced = getattr(subset[columns], pool)()
        features = {f"PC{index}_lag": float(reduced[f"pc{index}"]) for index in range(1, n_components + 1)}
        records.append({"year": year, "funding_amount": float(row["funding_amount"]), **features})
    if not records:
        return pd.DataFrame(columns=["year", "funding_amount", *[f"PC{i}_lag" for i in range(1, n_components + 1)]])
    return pd.DataFrame(records).sort_values("year").reset_index(drop=True)


def _coefficients(model: Any, *, field: str, table: str, lag: int, pool: str) -> pd.DataFrame:
    """Koeffizienten aus ``mod.summary()`` plus Kennzahlen des Fits."""
    simple = model.summary().tables[1]
    headers = [str(column).strip() or "term" for column in simple.data[0]]
    frame = pd.DataFrame(simple.data[1:], columns=headers)
    for column in frame.columns:
        if column == "term":
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame.insert(0, "field", field)
    frame.insert(1, "table", table)
    frame.insert(2, "lag", lag)
    frame.insert(3, "pool", pool)
    frame.insert(4, "n", int(model.nobs))
    frame.insert(5, "r2", float(model.rsquared))
    return frame


def fit_one(
    yearly: pd.DataFrame,
    funding_rows: list[dict[str, Any]],
    *,
    pool: str,
    lag: int,
    n_components: int,
    energy_field: str,
    year_from: int = FUNDING_YEAR_FROM,
    year_to: int = FUNDING_YEAR_TO,
    components: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Eine OLS. ``model`` ist None, wenn die Kombination nicht schätzbar ist.

    ``components`` wählt einzelne PC-Indizes, zum Beispiel ``(2, 4)``. Ohne
    Angabe gelten die ersten ``n_components`` Komponenten.
    """
    frame = regression_frame(
        yearly,
        funding_rows,
        energy_field=energy_field,
        lag=lag,
        n_components=n_components,
        pool=pool,
        year_from=year_from,
        year_to=year_to,
    )
    if components is None:
        indexes = list(range(1, n_components + 1))
    else:
        indexes = [int(index) for index in components]
        if not indexes or any(index < 1 or index > n_components for index in indexes):
            raise ValueError("Komponenten müssen zwischen 1 und n_components liegen")
    outcome: dict[str, Any] = {
        "energy_field": energy_field,
        "n": len(frame),
        "r2": None,
        "rsquared_adj": None,
        "reason": "",
        "model": None,
    }
    if len(frame) <= len(indexes) + 1:
        outcome["reason"] = "zu wenige Jahre für die Schätzung, übersprungen"
        return outcome
    formula = "funding_amount ~ " + " + ".join(f"PC{index}_lag" for index in indexes)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SingularMatrixWarning)
            model = smf.ols(formula, data=frame).fit()
    except SingularMatrixWarning:
        outcome["reason"] = "Designmatrix ist singulär, OLS übersprungen"
        return outcome
    except (LinAlgError, ValueError) as exc:
        outcome["reason"] = f"OLS nicht schätzbar ({exc}), übersprungen"
        return outcome
    outcome["n"] = int(model.nobs)
    outcome["r2"] = float(model.rsquared)
    outcome["rsquared_adj"] = float(model.rsquared_adj)
    outcome["model"] = model
    return outcome


def fit_models(
    *,
    table: str = "fasttext",
    pool: str = "mean",
    lag: int = 1,
    n_components: int = 5,
    energy_fields: list[str] | None = None,
    db_path: Path | str | None = None,
) -> pd.DataFrame:
    """Eine OLS je Energiefeld. Zu kurze Reihen werden übersprungen."""
    table = _check_table(table)
    if pool not in POOLS:
        raise ValueError("pool muss mean oder median sein")
    if lag < 1:
        raise ValueError("lag muss mindestens 1 sein")
    _pc_columns(n_components)
    selected = list(ENERGY_FIELDS if energy_fields is None else energy_fields)
    unknown = [field for field in selected if field not in ENERGY_FIELDS]
    if unknown:
        raise ValueError("Unbekanntes Energiefeld: " + ", ".join(unknown))
    init_db(db_path)
    yearly = yearly_pools(table, n_components=n_components, pool=pool, db_path=db_path)
    funding_rows = query_funding(db_path=db_path)
    pieces: list[pd.DataFrame] = []
    for field in selected:
        outcome = fit_one(
            yearly,
            funding_rows,
            pool=pool,
            lag=lag,
            n_components=n_components,
            energy_field=field,
        )
        model = outcome["model"]
        if model is None:
            print(f"{field}: {outcome['reason']}.", flush=True)
            continue
        print(model.summary(), flush=True)
        print(flush=True)
        pieces.append(_coefficients(model, field=field, table=table, lag=lag, pool=pool))
    if pieces:
        result = pd.concat(pieces, ignore_index=True)
    else:
        result = pd.DataFrame(
            columns=[
                "field",
                "table",
                "lag",
                "pool",
                "n",
                "r2",
                "term",
                "coef",
                "std err",
                "t",
                "P>|t|",
                "[0.025",
                "0.975]",
            ]
        )
    print(result.to_string(index=False), flush=True)
    return result


def main(
    argv: list[str] | None = None,
    *,
    db_path: Path | str | None = None,
    workbook: Path | str | None = None,
) -> int:
    """CLI: ``python -m src.modeling``."""
    parser = argparse.ArgumentParser(
        description="OLS der Förderung 2015–2024 auf verzögerte PCA-Pools."
    )
    parser.add_argument(
        "--table",
        default="fasttext",
        choices=EMBEDDING_TABLES,
        help="Embedding-Tabelle (Default fasttext).",
    )
    parser.add_argument(
        "--pool",
        default="mean",
        choices=POOLS,
        help="Mittel oder Median der Komponenten (Default mean).",
    )
    parser.add_argument("--lag", type=int, default=1, help="Anzahl vorheriger Jahre (Default 1).")
    parser.add_argument(
        "--n-components",
        type=int,
        default=5,
        choices=(1, 2, 3, 4, 5),
        help="Anzahl der Komponenten pc1…pcn (Default 5).",
    )
    parser.add_argument(
        "--energy-field",
        action="append",
        choices=ENERGY_FIELDS,
        help="Nur dieses Feld schätzen. Ohne Angabe alle Felder mit genug Jahren.",
    )
    args = parser.parse_args(argv)
    if args.lag < 1:
        print("lag muss mindestens 1 sein.", file=sys.stderr)
        return 2
    try:
        load_funding(workbook, db_path=db_path)
        fit_models(
            table=args.table,
            pool=args.pool,
            lag=args.lag,
            n_components=args.n_components,
            energy_fields=args.energy_field,
            db_path=db_path,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
