"""PCA mit fünf Komponenten für die Embedding-Tabellen.

Je Tabelle ``fasttext``, ``sentence_transformers`` und ``spacy`` wird eine
eigene PCA angepasst: Spalten nur zentrieren, keine Skalierung, kein Whitening.
Jahre 2013 bis 2023, nur Zeilen mit gesetztem ``vector_blob``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA

from src.database import (
    EMBEDDING_TABLES,
    PC_COLUMNS,
    REPO_ROOT,
    get_connection,
    init_db,
    update_embedding_components_batch,
)

YEAR_FROM = 2002
YEAR_TO = 2024
N_COMPONENTS = 5


def pca_model_path(table: str, output_dir: Path | str | None = None) -> Path:
    """Pfad der PCA-Datei. Jede Tabelle hat einen eigenen Namen."""
    if table not in EMBEDDING_TABLES:
        known = ", ".join(EMBEDDING_TABLES)
        raise ValueError(f"Unbekannte Embedding-Tabelle: {table}. Erlaubt: {known}")
    directory = REPO_ROOT / "data" if output_dir is None else Path(output_dir)
    return directory / f"pca_{table}.pkl"


def _vectors_for_pca(
    table: str,
    *,
    db_path: Path | str | None = None,
) -> list[tuple[str, bytes]]:
    with get_connection(db_path) as connection:
        found = connection.execute(
            f"""
            SELECT id, vector_blob
            FROM {table}
            WHERE vector_blob IS NOT NULL
              AND year BETWEEN ? AND ?
            ORDER BY id
            """,
            (YEAR_FROM, YEAR_TO),
        ).fetchall()
    return [(row["id"], bytes(row["vector_blob"])) for row in found]


def matrix_from_blobs(blobs: list[bytes]) -> np.ndarray:
    """Baut X aus float32-Blobs. ``frombuffer`` legt die Achse je Zeile fest."""
    rows = [np.frombuffer(blob, dtype=np.float32).copy() for blob in blobs]
    widths = {row.size for row in rows}
    if len(widths) != 1:
        raise ValueError("Vektoren haben unterschiedliche Länge")
    return np.vstack(rows)


def fit_table(
    table: str,
    *,
    db_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> bool:
    """Passt die PCA einer Tabelle an und schreibt pc1–pc5 zurück.

    Gibt False zurück, wenn zu wenige Zeilen oder zu kurze Vektoren vorliegen.
    """
    loaded = _vectors_for_pca(table, db_path=db_path)
    if len(loaded) < N_COMPONENTS:
        print(f"{table}: weniger als 5 Vektoren, PCA übersprungen.", flush=True)
        return False
    try:
        features = matrix_from_blobs([blob for _, blob in loaded])
    except ValueError as exc:
        print(f"{table}: {exc}, PCA übersprungen.", flush=True)
        return False
    if features.shape[1] < N_COMPONENTS:
        print(f"{table}: weniger als 5 Dimensionen, PCA übersprungen.", flush=True)
        return False
    # Voller SVD entspricht der klassischen Kovarianz-PCA. Nur zentrieren.
    pca = PCA(n_components=N_COMPONENTS, svd_solver="full", whiten=False, random_state=42)
    scores = pca.fit_transform(features)
    ratio = np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
    payload = {
        "model": pca,
        "explained_variance": np.asarray(pca.explained_variance_, dtype=np.float64),
        "explained_variance_ratio": ratio,
        "explained_variance_cumsum": np.cumsum(ratio),
    }
    path = pca_model_path(table, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    updates = [(article_id, score) for (article_id, _), score in zip(loaded, scores)]
    update_embedding_components_batch(table, updates, db_path=db_path)
    print(f"{table}: explained_variance_ratio_={ratio}", flush=True)
    return True


def project_table(
    table: str,
    *,
    db_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    years: Sequence[int] | None = None,
) -> int:
    """Schreibt pc1–pc5 mit der gespeicherten PCA. Die Datei wird nicht verändert.

    Nur Zeilen mit ``vector_blob`` und leeren Komponenten. ``fit`` wird nicht
    aufgerufen. Gibt die Anzahl geschriebener Zeilen zurück.
    """
    if table not in EMBEDDING_TABLES:
        known = ", ".join(EMBEDDING_TABLES)
        raise ValueError(f"Unbekannte Embedding-Tabelle: {table}. Erlaubt: {known}")
    if years is not None and not years:
        return 0
    path = pca_model_path(table, output_dir)
    if not path.is_file():
        raise FileNotFoundError(f"PCA-Datei fehlt: {path.name}")
    payload = joblib.load(path)
    model = payload.get("model") if isinstance(payload, dict) else None
    if model is None or not hasattr(model, "transform"):
        raise RuntimeError(f"PCA-Datei enthält kein Modell: {path.name}")
    open_components = " OR ".join(f"{column} IS NULL" for column in PC_COLUMNS)
    selected_years = ""
    params: list[int] = []
    if years is not None:
        selected_years = " AND year IN (" + ", ".join("?" for _ in years) + ")"
        params.extend(int(year) for year in years)
    with get_connection(db_path) as connection:
        found = connection.execute(
            f"""
            SELECT id, vector_blob
            FROM {table}
            WHERE vector_blob IS NOT NULL
              AND ({open_components})
              {selected_years}
            ORDER BY id
            """,
            tuple(params),
        ).fetchall()
    if not found:
        return 0
    features = matrix_from_blobs([bytes(row["vector_blob"]) for row in found])
    scores = model.transform(features)
    update_embedding_components_batch(
        table,
        [(row["id"], score) for row, score in zip(found, scores)],
        db_path=db_path,
    )
    return len(found)


def run(
    *,
    db_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> int:
    """Rechnet die PCA für alle drei Tabellen. Zu kleine Tabellen werden übersprungen."""
    init_db(db_path)
    for table in EMBEDDING_TABLES:
        fit_table(table, db_path=db_path, output_dir=output_dir)
    return 0


def main(
    argv: list[str] | None = None,
    *,
    db_path: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> int:
    """CLI: ``python -m src.pca_features``."""
    parser = argparse.ArgumentParser(
        description=(
            "PCA mit fünf Komponenten für fasttext, sentence_transformers und spacy "
            "(Jahre 2013–2023)."
        )
    )
    parser.parse_args(argv)
    return run(db_path=db_path, output_dir=output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
