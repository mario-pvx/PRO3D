"""Geht das Raster in config.yaml durch und schreibt adjustierte R².

Jede Kombination wird über die Funktionen in ``src/modeling.py`` geschätzt.
Die Hauptkomponenten stehen schon in pc1–pc5; die PCA wird nicht neu gerechnet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.database import REPO_ROOT, init_db, query_funding
from src.modeling import (
    EMBEDDING_TABLES,
    ENERGY_FIELDS,
    POOLS,
    fit_one,
    yearly_pools,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.yaml"
OUTPUT_DIR = ROOT / "outputs"
RESULT_COLUMNS = [
    "table",
    "pool",
    "n_components",
    "lag",
    "energy_field",
    "n",
    "r2",
    "rsquared_adj",
    "reason",
]


def load_config(path: Path | str) -> dict[str, Any]:
    """Liest das Raster. Relative Datenbankpfade hängen am Projektroot."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Konfiguration fehlt: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError("Die Konfiguration muss eine Zuordnung sein")
    required = (
        "database",
        "funding_year_from",
        "funding_year_to",
        "tables",
        "pool",
        "n_components",
        "lag",
        "energy_field",
    )
    missing = [key for key in required if key not in loaded]
    if missing:
        raise ValueError("Einträge fehlen in der Konfiguration: " + ", ".join(missing))
    database = Path(str(loaded["database"]))
    if not database.is_absolute():
        database = REPO_ROOT / database
    year_from = int(loaded["funding_year_from"])
    year_to = int(loaded["funding_year_to"])
    if year_from > year_to:
        raise ValueError("funding_year_from liegt nach funding_year_to")
    tables = _as_list(loaded["tables"], "tables")
    pools = _as_list(loaded["pool"], "pool")
    components = [int(value) for value in _as_list(loaded["n_components"], "n_components")]
    lags = [int(value) for value in _as_list(loaded["lag"], "lag")]
    fields = [str(value) for value in _as_list(loaded["energy_field"], "energy_field")]
    unknown_tables = [table for table in tables if table not in EMBEDDING_TABLES]
    if unknown_tables:
        raise ValueError("Unbekannte Tabelle in der Konfiguration: " + ", ".join(unknown_tables))
    unknown_pools = [pool for pool in pools if pool not in POOLS]
    if unknown_pools:
        raise ValueError("Unbekannter Pool in der Konfiguration: " + ", ".join(unknown_pools))
    bad_components = [value for value in components if value not in {1, 2, 3, 4, 5}]
    if bad_components:
        raise ValueError("n_components muss zwischen 1 und 5 liegen")
    bad_lags = [value for value in lags if value < 1]
    if bad_lags:
        raise ValueError("lag muss mindestens 1 sein")
    unknown_fields = [field for field in fields if field not in ENERGY_FIELDS]
    if unknown_fields:
        raise ValueError("Unbekanntes Energiefeld in der Konfiguration: " + ", ".join(unknown_fields))
    return {
        "database": database,
        "funding_year_from": year_from,
        "funding_year_to": year_to,
        "tables": tables,
        "pool": pools,
        "n_components": components,
        "lag": lags,
        "energy_field": fields,
    }


def grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Alle Kombinationen. Reihenfolge: Tabelle, Pool, Komponenten, Lag, Feld."""
    rows: list[dict[str, Any]] = []
    for table in config["tables"]:
        for pool in config["pool"]:
            for n_components in config["n_components"]:
                for lag in config["lag"]:
                    for field in config["energy_field"]:
                        rows.append(
                            {
                                "table": table,
                                "pool": pool,
                                "n_components": n_components,
                                "lag": lag,
                                "energy_field": field,
                            }
                        )
    return rows


def _as_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} muss eine nicht leere Liste sein")
    return value


def _sort_within_field(frame: pd.DataFrame, field_order: list[str]) -> pd.DataFrame:
    """Bestes adjustiertes R² je Feld zuerst. Nicht schätzbare Zeilen stehen hinten."""
    rank = {field: index for index, field in enumerate(field_order)}
    ordered = frame.copy()
    ordered["_field_order"] = ordered["energy_field"].map(rank)
    ordered = ordered.sort_values(
        ["_field_order", "rsquared_adj"],
        ascending=[True, False],
        na_position="last",
    )
    return ordered.drop(columns="_field_order").reset_index(drop=True)


def sweep(config_path: Path | str, *, output_dir: Path | str | None = None) -> pd.DataFrame:
    """Schätzt jede Kombination und schreibt die CSV-Dateien."""
    config = load_config(config_path)
    destination = OUTPUT_DIR if output_dir is None else Path(output_dir)
    init_db(config["database"])
    funding_rows = query_funding(db_path=config["database"])
    pools: dict[tuple[str, str, int], pd.DataFrame] = {}
    records: list[dict[str, Any]] = []
    for spec in grid(config):
        key = (spec["table"], spec["pool"], spec["n_components"])
        if key not in pools:
            pools[key] = yearly_pools(
                spec["table"],
                n_components=spec["n_components"],
                pool=spec["pool"],
                db_path=config["database"],
            )
        outcome = fit_one(
            pools[key],
            funding_rows,
            pool=spec["pool"],
            lag=spec["lag"],
            n_components=spec["n_components"],
            energy_field=spec["energy_field"],
            year_from=config["funding_year_from"],
            year_to=config["funding_year_to"],
        )
        records.append(
            {
                "table": spec["table"],
                "pool": spec["pool"],
                "n_components": spec["n_components"],
                "lag": spec["lag"],
                "energy_field": spec["energy_field"],
                "n": outcome["n"],
                "r2": outcome["r2"],
                "rsquared_adj": outcome["rsquared_adj"],
                "reason": outcome["reason"],
            }
        )
    frame = pd.DataFrame(records, columns=RESULT_COLUMNS)
    destination.mkdir(parents=True, exist_ok=True)
    for field in config["energy_field"]:
        subset = _sort_within_field(frame[frame["energy_field"] == field], [field])
        folder = destination / field
        folder.mkdir(parents=True, exist_ok=True)
        subset.to_csv(folder / "adj_r2.csv", index=False)
    combined = _sort_within_field(frame, list(config["energy_field"]))
    combined.to_csv(destination / "adj_r2_all.csv", index=False)
    fitted = int(combined["reason"].eq("").sum())
    print(
        f"Geschrieben: {fitted} geschätzt, {len(combined) - fitted} übersprungen, {destination}",
        flush=True,
    )
    return combined


def main(argv: list[str] | None = None, *, output_dir: Path | str | None = None) -> int:
    """CLI: ``python iteration.py [config.yaml]``."""
    parser = argparse.ArgumentParser(
        description="OLS-Raster aus config.yaml, eine Zeile je Kombination, sortiert nach adjustiertem R²."
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=str(DEFAULT_CONFIG),
        help="Pfad zur YAML-Datei (Default config.yaml).",
    )
    args = parser.parse_args(argv)
    try:
        sweep(args.config, output_dir=output_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
