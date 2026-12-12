"""SQLite-Zugriff für Artikel, Förderdaten und Embeddings der Energieforschung.

Die Datei liegt unter ``data/energy_research.db`` relativ zum Projektroot,
nicht zum aktuellen Arbeitsverzeichnis.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "energy_research.db"

ARTICLE_COLUMNS: tuple[str, ...] = (
    "id",
    "title",
    "text",
    "date",
    "year",
    "language",
    "publisher_id",
    "topic_id",
    "energy_field",
    "vector_blob",
)
ARTICLE_UPDATABLE: tuple[str, ...] = tuple(
    column for column in ARTICLE_COLUMNS if column != "id"
)
ARTICLE_FILTERS: tuple[str, ...] = (
    "year",
    "language",
    "energy_field",
    "topic_id",
    "publisher_id",
)

FUNDING_COLUMNS: tuple[str, ...] = ("year", "energy_field", "funding_amount")
FUNDING_UPDATABLE: tuple[str, ...] = ("funding_amount",)
FUNDING_FILTERS: tuple[str, ...] = ("year", "energy_field")

# Eine Tabelle pro Bibliothek. Spalten sind die Artikel-Stammdaten plus Vektor.
EMBEDDING_TABLES: tuple[str, ...] = ("fasttext", "sentence_transformers", "spacy")
EMBEDDING_COLUMNS: tuple[str, ...] = ("id", "year", "energy_field", "vector_blob")
PC_COLUMNS: tuple[str, ...] = ("pc1", "pc2", "pc3", "pc4", "pc5")


def _resolve_db_path(db_path: Path | str | None) -> Path:
    path = DB_PATH if db_path is None else Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Öffnet eine Verbindung, schreibt bei Erfolg fest und schließt immer."""
    connection = sqlite3.connect(_resolve_db_path(db_path))
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Legt Artikel-, Förder- und Embedding-Tabellen an, falls sie fehlen."""
    with get_connection(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id TEXT PRIMARY KEY,
                title TEXT,
                text TEXT,
                date TEXT,
                year INTEGER,
                language TEXT,
                publisher_id TEXT,
                topic_id TEXT,
                energy_field TEXT,
                vector_blob BLOB
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS funding (
                year INTEGER,
                energy_field TEXT,
                funding_amount REAL,
                PRIMARY KEY (year, energy_field)
            )
            """
        )
        for table in EMBEDDING_TABLES:
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    id TEXT PRIMARY KEY,
                    year INTEGER,
                    energy_field TEXT,
                    vector_blob BLOB,
                    pc1 REAL,
                    pc2 REAL,
                    pc3 REAL,
                    pc4 REAL,
                    pc5 REAL
                )
                """
            )
            _ensure_pc_columns(connection, table)


def _ensure_pc_columns(connection: sqlite3.Connection, table: str) -> None:
    """Ergänzt pc1–pc5, wenn eine ältere Embedding-Tabelle sie noch nicht hat."""
    existing = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
    for column in PC_COLUMNS:
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} REAL")


def _as_blob(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, memoryview):
        return value.tobytes()
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, bytes):
        return value
    raise TypeError("vector_blob muss bytes oder None sein")


def _reject_unknown(record: Mapping[str, Any], allowed: Sequence[str], label: str) -> None:
    unknown = sorted(set(record) - set(allowed))
    if unknown:
        joined = ", ".join(unknown)
        raise ValueError(f"Unbekannte Spalten für {label}: {joined}")


def _article_values(article: Mapping[str, Any]) -> tuple[Any, ...]:
    if "id" not in article:
        raise ValueError("Ein Artikel braucht eine id")
    article_id = article["id"]
    if not isinstance(article_id, str) or article_id == "":
        raise ValueError("Die Artikel-id muss ein nicht leerer String sein")
    _reject_unknown(article, ARTICLE_COLUMNS, "articles")
    blob = _as_blob(article["vector_blob"]) if "vector_blob" in article else None
    values: list[Any] = []
    for column in ARTICLE_COLUMNS:
        if column == "vector_blob":
            values.append(blob)
        else:
            values.append(article.get(column))
    return tuple(values)


def _funding_values(record: Mapping[str, Any]) -> tuple[Any, ...]:
    missing = [column for column in FUNDING_COLUMNS if column not in record]
    if missing:
        raise ValueError("Förderdatensatz unvollständig: " + ", ".join(missing))
    _reject_unknown(record, FUNDING_COLUMNS, "funding")
    return tuple(record[column] for column in FUNDING_COLUMNS)


def _rows(sql: str, params: Sequence[Any] = (), *, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with get_connection(db_path) as connection:
        found = connection.execute(sql, tuple(params)).fetchall()
    return [dict(row) for row in found]


def _row(sql: str, params: Sequence[Any] = (), *, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with get_connection(db_path) as connection:
        found = connection.execute(sql, tuple(params)).fetchone()
    return dict(found) if found is not None else None


def _where(filters: Mapping[str, Any], allowed: Sequence[str]) -> tuple[str, tuple[Any, ...]]:
    clauses: list[str] = []
    params: list[Any] = []
    for column in allowed:
        if column in filters and filters[column] is not None:
            clauses.append(f"{column} = ?")
            params.append(filters[column])
    if not clauses:
        return "", ()
    return " WHERE " + " AND ".join(clauses), tuple(params)


def insert_article(article: Mapping[str, Any], *, db_path: Path | str | None = None) -> None:
    """Fügt einen Artikel ein. ``vector_blob`` ist ``bytes`` oder ``None``."""
    placeholders = ", ".join("?" for _ in ARTICLE_COLUMNS)
    columns = ", ".join(ARTICLE_COLUMNS)
    with get_connection(db_path) as connection:
        connection.execute(
            f"INSERT INTO articles ({columns}) VALUES ({placeholders})",
            _article_values(article),
        )


def upsert_article(article: Mapping[str, Any], *, db_path: Path | str | None = None) -> None:
    """Fügt einen Artikel ein oder aktualisiert ihn anhand der id.

    Ein leeres ``vector_blob`` lässt ein vorhandenes Embedding stehen.
    """
    placeholders = ", ".join("?" for _ in ARTICLE_COLUMNS)
    columns = ", ".join(ARTICLE_COLUMNS)
    updates = ", ".join(
        f"{column}=excluded.{column}"
        for column in ARTICLE_COLUMNS
        if column not in {"id", "vector_blob"}
    )
    with get_connection(db_path) as connection:
        connection.execute(
            f"INSERT INTO articles ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {updates}, "
            "vector_blob=COALESCE(excluded.vector_blob, articles.vector_blob)",
            _article_values(article),
        )


def insert_articles(
    articles: Sequence[Mapping[str, Any]],
    *,
    db_path: Path | str | None = None,
) -> None:
    """Fügt mehrere Artikel in einer Transaktion ein."""
    if not articles:
        return
    placeholders = ", ".join("?" for _ in ARTICLE_COLUMNS)
    columns = ", ".join(ARTICLE_COLUMNS)
    values = [_article_values(article) for article in articles]
    with get_connection(db_path) as connection:
        connection.executemany(
            f"INSERT INTO articles ({columns}) VALUES ({placeholders})",
            values,
        )


def get_all_articles(*, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Liefert alle Artikel, sortiert nach id."""
    return _rows("SELECT * FROM articles ORDER BY id", db_path=db_path)


def get_article_by_id(article_id: str, *, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Liefert einen Artikel anhand der id, oder None."""
    return _row(
        "SELECT * FROM articles WHERE id = ?",
        (article_id,),
        db_path=db_path,
    )


def query_articles(
    *,
    year: int | None = None,
    language: str | None = None,
    energy_field: str | None = None,
    topic_id: str | None = None,
    publisher_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Filtert Artikel per Gleichheit auf Jahr, Sprache, Feld, Thema oder Verlag."""
    where, params = _where(
        {
            "year": year,
            "language": language,
            "energy_field": energy_field,
            "topic_id": topic_id,
            "publisher_id": publisher_id,
        },
        ARTICLE_FILTERS,
    )
    return _rows(
        f"SELECT * FROM articles{where} ORDER BY id",
        params,
        db_path=db_path,
    )


def get_articles_by_year(year: int, *, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Liefert Artikel eines Jahres."""
    return query_articles(year=year, db_path=db_path)


def get_articles_by_language(
    language: str, *, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Liefert Artikel einer Sprache."""
    return query_articles(language=language, db_path=db_path)


def get_articles_by_energy_field(
    energy_field: str, *, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Liefert Artikel eines Energiefelds."""
    return query_articles(energy_field=energy_field, db_path=db_path)


def get_articles_by_topic_id(
    topic_id: str, *, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Liefert Artikel eines Themas."""
    return query_articles(topic_id=topic_id, db_path=db_path)


def get_articles_by_publisher_id(
    publisher_id: str, *, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Liefert Artikel eines Verlags."""
    return query_articles(publisher_id=publisher_id, db_path=db_path)


def update_article(
    article_id: str,
    fields: Mapping[str, Any],
    *,
    db_path: Path | str | None = None,
) -> bool:
    """Aktualisiert einen Artikel anhand der id.

    Der Primärschlüssel bleibt unverändert. Gibt False zurück, wenn keine
    Zeile getroffen wurde.
    """
    if not fields:
        raise ValueError("fields darf nicht leer sein")
    _reject_unknown(fields, ARTICLE_UPDATABLE, "articles")
    columns = [column for column in ARTICLE_UPDATABLE if column in fields]
    values: list[Any] = []
    for column in columns:
        if column == "vector_blob":
            values.append(_as_blob(fields[column]))
        else:
            values.append(fields[column])
    values.append(article_id)
    assignments = ", ".join(f"{column} = ?" for column in columns)
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            f"UPDATE articles SET {assignments} WHERE id = ?",
            values,
        )
        return cursor.rowcount > 0


def _check_embedding_table(table: str) -> str:
    if table not in EMBEDDING_TABLES:
        known = ", ".join(EMBEDDING_TABLES)
        raise ValueError(f"Unbekannte Embedding-Tabelle: {table}. Erlaubt: {known}")
    return table


def _embedding_values(table: str, row: Mapping[str, Any]) -> tuple[Any, Any, Any, bytes | None]:
    if "id" not in row:
        raise ValueError("Eine Embedding-Zeile braucht eine id")
    article_id = row["id"]
    if not isinstance(article_id, str) or article_id == "":
        raise ValueError("Die Embedding-id muss ein nicht leerer String sein")
    _reject_unknown(row, EMBEDDING_COLUMNS, table)
    blob = _as_blob(row["vector_blob"]) if "vector_blob" in row else None
    return article_id, row.get("year"), row.get("energy_field"), blob


def _upsert_embedding(connection: sqlite3.Connection, table: str, row: Mapping[str, Any]) -> None:
    article_id, year, energy_field, blob = _embedding_values(table, row)
    connection.execute(
        f"""
        INSERT INTO {table} (id, year, energy_field, vector_blob)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            year = excluded.year,
            energy_field = excluded.energy_field,
            vector_blob = COALESCE(excluded.vector_blob, {table}.vector_blob)
        """,
        (article_id, year, energy_field, blob),
    )


def _set_embedding_vector(
    connection: sqlite3.Connection,
    table: str,
    article_id: str,
    vector_blob: bytes,
) -> int:
    cursor = connection.execute(
        f"UPDATE {table} SET vector_blob = ? WHERE id = ?",
        (vector_blob, article_id),
    )
    return cursor.rowcount


def upsert_embedding(
    table: str,
    row: Mapping[str, Any],
    *,
    db_path: Path | str | None = None,
) -> None:
    """Fügt eine Embedding-Zeile ein oder aktualisiert sie anhand der id.

    Ein leeres ``vector_blob`` lässt einen vorhandenen Vektor stehen.
    """
    table = _check_embedding_table(table)
    with get_connection(db_path) as connection:
        _upsert_embedding(connection, table, row)


def update_embedding_vector(
    table: str,
    article_id: str,
    vector_blob: bytes,
    *,
    db_path: Path | str | None = None,
) -> bool:
    """Setzt ``vector_blob`` einer vorhandenen Zeile. False, wenn die id fehlt."""
    table = _check_embedding_table(table)
    blob = _as_blob(vector_blob)
    if blob is None:
        raise ValueError("vector_blob darf nicht leer sein")
    with get_connection(db_path) as connection:
        return _set_embedding_vector(connection, table, article_id, blob) > 0


def _component_values(components: Sequence[Any]) -> tuple[float, ...]:
    if len(components) != len(PC_COLUMNS):
        raise ValueError("Es werden genau fünf Komponenten (pc1 bis pc5) erwartet")
    values: list[float] = []
    for value in components:
        if value is None:
            raise ValueError("Komponenten dürfen nicht leer sein")
        values.append(float(value))
    return tuple(values)


def _set_embedding_components(
    connection: sqlite3.Connection,
    table: str,
    article_id: str,
    values: Sequence[float],
) -> int:
    assignments = ", ".join(f"{column} = ?" for column in PC_COLUMNS)
    cursor = connection.execute(
        f"UPDATE {table} SET {assignments} WHERE id = ?",
        (*values, article_id),
    )
    return cursor.rowcount


def update_embedding_components(
    table: str,
    article_id: str,
    components: Sequence[Any],
    *,
    db_path: Path | str | None = None,
) -> bool:
    """Schreibt pc1–pc5 einer vorhandenen Zeile. False, wenn die id fehlt."""
    table = _check_embedding_table(table)
    if not isinstance(article_id, str) or article_id == "":
        raise ValueError("Die Embedding-id muss ein nicht leerer String sein")
    values = _component_values(components)
    with get_connection(db_path) as connection:
        return _set_embedding_components(connection, table, article_id, values) > 0


def update_embedding_components_batch(
    table: str,
    updates: Sequence[tuple[str, Sequence[Any]]],
    *,
    db_path: Path | str | None = None,
) -> None:
    """Schreibt pc1–pc5 für mehrere ids in einer Transaktion."""
    table = _check_embedding_table(table)
    if not updates:
        return
    with get_connection(db_path) as connection:
        for article_id, components in updates:
            values = _component_values(components)
            if _set_embedding_components(connection, table, article_id, values) == 0:
                raise RuntimeError(f"Keine Zeile für {article_id} in {table}")


def write_embedding_batch(
    table: str,
    records: Sequence[Mapping[str, Any]],
    *,
    db_path: Path | str | None = None,
) -> None:
    """Speichert einen Batch: Stammdaten per Upsert, danach ``vector_blob``."""
    table = _check_embedding_table(table)
    if not records:
        return
    with get_connection(db_path) as connection:
        for record in records:
            _upsert_embedding(
                connection,
                table,
                {
                    "id": record["id"],
                    "year": record.get("year"),
                    "energy_field": record.get("energy_field"),
                },
            )
            blob = _as_blob(record.get("vector_blob"))
            if blob is None:
                raise ValueError("vector_blob darf nicht leer sein")
            if _set_embedding_vector(connection, table, record["id"], blob) == 0:
                raise RuntimeError(f"vector_blob für {record['id']} wurde nicht geschrieben")


def articles_missing_embedding(
    table: str,
    *,
    year_from: int,
    year_to: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Artikel im Jahresbereich ohne gesetzten Vektor in ``table``."""
    table = _check_embedding_table(table)
    return _rows(
        f"""
        SELECT a.id, a.title, a.text, a.year, a.energy_field
        FROM articles a
        LEFT JOIN {table} e ON e.id = a.id
        WHERE a.year BETWEEN ? AND ?
          AND e.vector_blob IS NULL
        ORDER BY a.id
        """,
        (year_from, year_to),
        db_path=db_path,
    )


def insert_funding(record: Mapping[str, Any], *, db_path: Path | str | None = None) -> None:
    """Fügt einen Förderdatensatz ein."""
    columns = ", ".join(FUNDING_COLUMNS)
    placeholders = ", ".join("?" for _ in FUNDING_COLUMNS)
    with get_connection(db_path) as connection:
        connection.execute(
            f"INSERT INTO funding ({columns}) VALUES ({placeholders})",
            _funding_values(record),
        )


def insert_funding_batch(
    records: Sequence[Mapping[str, Any]],
    *,
    db_path: Path | str | None = None,
) -> None:
    """Fügt mehrere Förderdatensätze in einer Transaktion ein."""
    if not records:
        return
    columns = ", ".join(FUNDING_COLUMNS)
    placeholders = ", ".join("?" for _ in FUNDING_COLUMNS)
    values = [_funding_values(record) for record in records]
    with get_connection(db_path) as connection:
        connection.executemany(
            f"INSERT INTO funding ({columns}) VALUES ({placeholders})",
            values,
        )


def get_all_funding(*, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Liefert alle Förderdatensätze, sortiert nach Jahr und Energiefeld."""
    return _rows(
        "SELECT * FROM funding ORDER BY year, energy_field",
        db_path=db_path,
    )


def get_funding_by_key(
    year: int,
    energy_field: str,
    *,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Liefert einen Förderdatensatz per Primärschlüssel, oder None."""
    return _row(
        "SELECT * FROM funding WHERE year = ? AND energy_field = ?",
        (year, energy_field),
        db_path=db_path,
    )


def query_funding(
    *,
    year: int | None = None,
    energy_field: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Filtert Förderdaten nach Jahr und/oder Energiefeld."""
    where, params = _where(
        {"year": year, "energy_field": energy_field},
        FUNDING_FILTERS,
    )
    return _rows(
        f"SELECT * FROM funding{where} ORDER BY year, energy_field",
        params,
        db_path=db_path,
    )


def get_funding_by_year(year: int, *, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Liefert Förderdaten eines Jahres."""
    return query_funding(year=year, db_path=db_path)


def get_funding_by_energy_field(
    energy_field: str, *, db_path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Liefert Förderdaten eines Energiefelds."""
    return query_funding(energy_field=energy_field, db_path=db_path)


def update_funding(
    year: int,
    energy_field: str,
    fields: Mapping[str, Any],
    *,
    db_path: Path | str | None = None,
) -> bool:
    """Aktualisiert einen Förderdatensatz anhand von Jahr und Energiefeld.

    Änderbar ist ``funding_amount``. Gibt False zurück, wenn keine Zeile
    getroffen wurde.
    """
    if not fields:
        raise ValueError("fields darf nicht leer sein")
    _reject_unknown(fields, FUNDING_UPDATABLE, "funding")
    columns = [column for column in FUNDING_UPDATABLE if column in fields]
    values: list[Any] = [fields[column] for column in columns]
    values.extend((year, energy_field))
    assignments = ", ".join(f"{column} = ?" for column in columns)
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            f"UPDATE funding SET {assignments} WHERE year = ? AND energy_field = ?",
            values,
        )
        return cursor.rowcount > 0


if __name__ == "__main__":
    init_db()
    print(f"Datenbank bereit: {DB_PATH}")
