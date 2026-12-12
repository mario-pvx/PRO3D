"""Schreibt Embeddings für Artikel 2013–2023 in drei Bibliotheks-Tabellen.

FastText liest ``data/cc.de.300.bin`` und lädt die Datei nicht herunter.
sentence-transformers nutzt ``intfloat/multilingual-e5-base``, spaCy
``de_core_news_lg``. Ein fehlendes Modell bricht die anderen Bibliotheken
nicht ab.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from src.database import (
    EMBEDDING_TABLES,
    REPO_ROOT,
    articles_missing_embedding,
    init_db,
    write_embedding_batch,
)

YEAR_FROM = 2002
YEAR_TO = 2024
BATCH_SIZE = 32

FASTTEXT_RELATIVE = "data/cc.de.300.bin"
E5_MODEL_NAME = "intfloat/multilingual-e5-base"
SPACY_MODEL_NAME = "de_core_news_lg"

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_VOCABS: dict[int, set[str]] = {}


class ModelMissing(Exception):
    """Modelldatei oder Sprachpaket ist nicht vorhanden."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def passage_text(article: Mapping[str, Any]) -> str:
    """Titel und Haupttext als eine Zeichenkette."""
    title = article.get("title") or ""
    text = article.get("text") or ""
    if not isinstance(title, str):
        title = str(title)
    if not isinstance(text, str):
        text = str(text)
    return f"{title.strip()}\n{text.strip()}".strip()


def e5_passage(text: str) -> str:
    """Präfix, den multilingual-e5 für Dokumente erwartet."""
    return f"passage: {text}"


def vector_to_blob(vector: Any) -> bytes:
    """``numpy``-Vektor als float32-Bytes."""
    array = np.asarray(vector, dtype=np.float32)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("Ein Embedding muss ein nicht leerer 1D-Vektor sein")
    return array.astype(np.float32).tobytes()


def _in_vocabulary(model: Any, token: str) -> bool:
    getter = getattr(model, "get_word_id", None)
    if getter is not None:
        try:
            return int(getter(token)) >= 0
        except Exception:
            return False
    key = id(model)
    vocab = _VOCABS.get(key)
    if vocab is None:
        vocab = set(model.words)
        _VOCABS[key] = vocab
    return token in vocab


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Skaliert einen 1D-float32-Vektor auf die L2-Norm 1. Der Nullvektor bleibt."""
    array = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(array)
    if norm == 0.0:
        return array
    return array / np.float32(norm)


def embed_fasttext_batch(model: Any, texts: Sequence[str]) -> list[np.ndarray]:
    """Mittelwert der Wortvektoren, die im FastText-Vokabular stehen."""
    dimension = int(model.get_dimension())
    vectors: list[np.ndarray] = []
    for text in texts:
        found: list[np.ndarray] = []
        for token in _TOKEN_RE.findall(text):
            if _in_vocabulary(model, token):
                found.append(np.asarray(model.get_word_vector(token), dtype=np.float32))
        if found:
            mean = np.mean(np.stack(found, axis=0), axis=0)
            vectors.append(_l2_normalize(np.asarray(mean, dtype=np.float32)))
        else:
            vectors.append(np.zeros(dimension, dtype=np.float32))
    return vectors


def embed_e5_batch(model: Any, texts: Sequence[str]) -> list[np.ndarray]:
    """e5-Dokumentvektoren. Jeder Text bekommt das Präfix ``passage: ``."""
    encoded = model.encode(
        [e5_passage(text) for text in texts],
        batch_size=max(len(texts), 1),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    array = np.asarray(encoded, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return [np.asarray(row, dtype=np.float32) for row in array]


def embed_spacy_batch(nlp: Any, texts: Sequence[str]) -> list[np.ndarray]:
    """Dokumentvektor von ``de_core_news_lg``."""
    if texts:
        longest = max(len(text) for text in texts)
        max_length = getattr(nlp, "max_length", None)
        if isinstance(max_length, int) and longest >= max_length:
            nlp.max_length = longest + 1
    return [_l2_normalize(np.asarray(doc.vector, dtype=np.float32)) for doc in nlp.pipe(texts)]


def load_fasttext() -> Any:
    """Lädt ``data/cc.de.300.bin``. Die Datei wird nicht heruntergeladen."""
    path = REPO_ROOT / FASTTEXT_RELATIVE
    if not path.is_file():
        raise ModelMissing(
            "FastText-Modell fehlt: data/cc.de.300.bin. "
            "Die Datei wird nicht heruntergeladen. "
            "Bezug: https://fasttext.cc/docs/en/crawl-vectors.html "
            "(cc.de.300.bin nach data/cc.de.300.bin legen)."
        )
    try:
        import fasttext
    except ImportError as exc:
        raise ModelMissing(
            "Paket fasttext fehlt. Installation: pip install fasttext-wheel"
        ) from exc
    return fasttext.load_model(str(path))


def load_sentence_transformers() -> Any:
    """Lädt ``intfloat/multilingual-e5-base``."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ModelMissing(
            "Paket sentence-transformers fehlt. "
            "Installation: pip install sentence-transformers"
        ) from exc
    try:
        return SentenceTransformer(E5_MODEL_NAME)
    except Exception as exc:
        raise ModelMissing(
            "Modell intfloat/multilingual-e5-base fehlt. "
            "Bezug: https://huggingface.co/intfloat/multilingual-e5-base "
            "(sentence-transformers lädt es beim ersten Start). "
            f"Details: {exc}"
        ) from exc


def load_spacy() -> Any:
    """Lädt das spaCy-Modell ``de_core_news_lg``."""
    try:
        import spacy
    except ImportError as exc:
        raise ModelMissing(
            "Paket spacy fehlt. Installation: pip install spacy "
            "und danach python -m spacy download de_core_news_lg"
        ) from exc
    if not spacy.util.is_package(SPACY_MODEL_NAME):
        raise ModelMissing(
            "spaCy-Modell de_core_news_lg fehlt. "
            "Installation: python -m spacy download de_core_news_lg"
        )
    return spacy.load(SPACY_MODEL_NAME)


LOADERS: dict[str, Callable[[], Any]] = {
    "fasttext": load_fasttext,
    "sentence_transformers": load_sentence_transformers,
    "spacy": load_spacy,
}
EMBEDDERS: dict[str, Callable[[Any, Sequence[str]], list[np.ndarray]]] = {
    "fasttext": embed_fasttext_batch,
    "sentence_transformers": embed_e5_batch,
    "spacy": embed_spacy_batch,
}


def embed_library(
    library: str,
    model: Any,
    *,
    db_path: str | None = None,
    batch_size: int = BATCH_SIZE,
    embed_batch: Callable[[Any, Sequence[str]], list[np.ndarray]] | None = None,
    year_from: int = YEAR_FROM,
    year_to: int = YEAR_TO,
) -> int:
    """Einbettet offene Artikel einer Bibliothek. Gibt die Anzahl neuer Vektoren zurück."""
    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein")
    if year_from > year_to:
        raise ValueError("year_from liegt nach year_to")
    embed = embed_batch or EMBEDDERS[library]
    pending = articles_missing_embedding(
        library,
        year_from=year_from,
        year_to=year_to,
        db_path=db_path,
    )
    if not pending:
        print(f"{library}: nichts offen", flush=True)
        return 0
    done = 0
    for batch_number, start in enumerate(range(0, len(pending), batch_size), start=1):
        batch = pending[start : start + batch_size]
        texts = [passage_text(article) for article in batch]
        vectors = embed(model, texts)
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"{library}: Embedder lieferte {len(vectors)} Vektoren für {len(batch)} Artikel"
            )
        records = []
        for article, vector in zip(batch, vectors):
            records.append(
                {
                    "id": article["id"],
                    "year": article["year"],
                    "energy_field": article["energy_field"],
                    "vector_blob": vector_to_blob(vector),
                }
            )
        write_embedding_batch(library, records, db_path=db_path)
        done += len(batch)
        print(f"{library} Batch {batch_number}, {done} erledigt", flush=True)
    return done


def run(
    libraries: Sequence[str] | None = None,
    *,
    db_path: str | None = None,
    batch_size: int = BATCH_SIZE,
    loaders: Mapping[str, Callable[[], Any]] | None = None,
    embedders: Mapping[str, Callable[[Any, Sequence[str]], list[np.ndarray]]] | None = None,
) -> int:
    """Führt die gewählten Bibliotheken aus. Fehlende Modelle überspringt der Lauf."""
    chosen = _choose_libraries(libraries)
    init_db(db_path)
    loader_map = loaders or LOADERS
    embedder_map = embedders or EMBEDDERS
    failures = 0
    for library in chosen:
        try:
            model = loader_map[library]()
        except ModelMissing as exc:
            print(exc.message, file=sys.stderr)
            failures += 1
            continue
        embed_library(
            library,
            model,
            db_path=db_path,
            batch_size=batch_size,
            embed_batch=embedder_map[library],
        )
    return 1 if failures else 0


def _choose_libraries(libraries: Sequence[str] | None) -> list[str]:
    if not libraries:
        return list(EMBEDDING_TABLES)
    chosen: list[str] = []
    for name in libraries:
        if name not in EMBEDDING_TABLES:
            known = ", ".join(EMBEDDING_TABLES)
            raise ValueError(f"Unbekannte Bibliothek: {name}. Erlaubt: {known}")
        if name not in chosen:
            chosen.append(name)
    return chosen


def main(argv: list[str] | None = None, *, db_path: str | None = None) -> int:
    """CLI: ``python -m src.embeddings [--library NAME]``."""
    parser = argparse.ArgumentParser(
        description=(
            "Embeddings für Artikel 2013–2023 in fasttext, "
            "sentence_transformers und spacy schreiben."
        )
    )
    parser.add_argument(
        "--library",
        action="append",
        choices=EMBEDDING_TABLES,
        help="Nur diese Bibliothek ausführen. Ohne Angabe laufen alle drei.",
    )
    args = parser.parse_args(argv)
    return run(args.library, db_path=db_path)


if __name__ == "__main__":
    raise SystemExit(main())
