"""Lädt deutschsprachige Mitteilungen des News Service Bund.

Liste: ``GET https://www.newsd.admin.ch/v1/search``
Detail: ``GET https://www.newsd.admin.ch/v1/{id}``

Parameter und Pfade entsprechen dem Factsheet des Bundes
(https://www.admin.ch/de/nsb-schnittstellen) und der live Antwort.
"""

from __future__ import annotations

import argparse
import html
import logging
import re
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import requests

from src.database import get_article_by_id, get_connection, init_db, upsert_article

logger = logging.getLogger("src.fetch_nsb")

API_BASE = "https://www.newsd.admin.ch/v1"
SEARCH_PATH = "/search"
PAGE_LIMIT = 50
REQUEST_TIMEOUT_SECONDS = 30.0
REQUEST_PAUSE_SECONDS = 0.35
MAX_ATTEMPTS = 4
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
USER_AGENT = "energy-research-pipeline/0.1 (NSB fetch)"
COUNT_YEAR_FROM = 2002

FIELD_EFFICIENCY = "1_ENERGY_EFFICIENCY"
FIELD_FOSSIL = "2_FOSSIL_FUELS"
FIELD_RENEWABLE = "3_RENEWABLE_ENERGY"
FIELD_NUCLEAR = "4_NUCLEAR"
FIELD_HYDROGEN = "5_HYDROGEN_FUEL_CELLS"
FIELD_POWER = "6_POWER_AND_STORAGE"
FIELD_CROSS = "7_CROSS_CUTTING"
FIELD_UNALLOCATED = "8_UNALLOCATED"
CLASSIFIED_FIELDS: tuple[str, ...] = (
    FIELD_EFFICIENCY,
    FIELD_FOSSIL,
    FIELD_RENEWABLE,
    FIELD_NUCLEAR,
    FIELD_HYDROGEN,
    FIELD_POWER,
    FIELD_CROSS,
)
ENERGY_FIELDS: tuple[str, ...] = CLASSIFIED_FIELDS + (FIELD_UNALLOCATED,)

# Publisher, die Energiethemen herausgeben. Nur für Feld 8, wenn 1–7 nicht treffen.
# IDs können sich ändern und müssen gelegentlich nachjustiert werden.
ENERGY_PUBLISHER_IDS = frozenset(
    {
        "65",  # Bundesamt für Energie
        "71",  # Eidgenössische Elektrizitätskommission
        "81",  # Eidgenössische Kommission für nukleare Sicherheit
    }
)

# NSB-Themen-IDs, deren Bezeichnung in den Text für die Stichwortsuche übernommen wird.
NSB_TOPIC_LABELS: dict[str, str] = {
    "461": "energiesparen energieeffizienz wärmepumpe",
    "466": "fossile energie erdöl erdgas kohle",
    "468": "kernenergie kernkraft",
    "465": "radioaktive abfälle tiefenlager",
    "459": "elektrizität stromnetz stromspeicher",
    "463": "energieversorgung energiesystem",
    "464": "energiewirtschaft energiesystemanalyse",
    "467": "stromnetz energieinfrastruktur",
}

# Stichworte der IEA/BFE-Untergruppen (englische Chart-Bezeichnung und deutsche
# Entsprechung aus Bundesmitteilungen). Reine Sammelzeilen wie "Unallocated …"
# oder "Other …" sind keine Suchbegriffe. Gewicht: höher = spezifischer.
# Bei gleichem Score gewinnt die kleinere Kategorienummer.
ENERGY_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    FIELD_EFFICIENCY: (
        # 11 Industrie
        ("industrielle verfahren", 3),
        ("industrielle prozesse", 3),
        ("industrielle anlagen", 3),
        ("prozesswärme", 4),
        ("industrieabwärme", 4),
        ("industriewärmepumpe", 5),
        # 12 Gebäude & Geräte
        ("gebäudehülle", 4),
        ("wärmedämmung", 4),
        ("gebäudedämmung", 4),
        ("gebäudeplanung", 3),
        ("gebäudeautomation", 4),
        ("energiemanagementsystem", 4),
        ("intelligente zähler", 4),
        ("beleuchtungstechnik", 3),
        ("heizungstechnik", 3),
        ("lüftungstechnik", 3),
        ("kältetechnik", 3),
        ("klimatechnik", 3),
        ("haushaltsgeräte", 3),
        ("elektrogeräte", 3),
        ("gerätebatterie", 3),
        ("minergie", 4),
        ("gebäudeprogramm", 4),
        # 13 Verkehr & Mobilität
        ("fahrzeugbatterie", 4),
        ("traktionsbatterie", 4),
        ("elektromobilität", 4),
        ("elektrofahrzeug", 4),
        ("elektroauto", 4),
        ("hybridfahrzeug", 4),
        ("brennstoffzellenfahrzeug", 4),
        ("verbrennungsmotor", 3),
        ("ladeinfrastruktur", 4),
        ("ladestation", 4),
        ("schnellladestation", 4),
        ("schienenverkehr", 3),
        ("luftfahrt", 3),
        ("schifffahrt", 3),
        ("güterverkehr", 3),
        # 14 Weitere Energieeffizienz (Abwärme, Gemeinden, Landwirtschaft, Wärmepumpen)
        ("abwärmenutzung", 4),
        ("abwärme", 3),
        ("fernwärme", 4),
        ("fernkälte", 4),
        ("wärmeverbund", 4),
        ("energiestadt", 4),
        ("quartierplanung", 3),
        ("landwirtschaft", 2),
        ("forstwirtschaft", 2),
        ("rechenzentrum", 4),
        ("rechenzentren", 4),
        ("wärmepumpe", 5),
        ("kältemaschine", 4),
        # Allgemein Feld 1
        ("energieeffizienz", 3),
        ("energiesparen", 3),
        ("stromeffizienz", 4),
        ("energieverbrauch", 2),
    ),
    FIELD_FOSSIL: (
        # 21 Erdöl & Erdgas
        ("erdölförderung", 4),
        ("erdgasförderung", 4),
        ("raffinerie", 4),
        ("schiefergas", 4),
        ("ölsand", 4),
        ("schweröl", 4),
        ("fracking", 4),
        ("erdöl", 4),
        ("erdgas", 4),
        ("flüssigerdgas", 4),
        ("mineralöl", 3),
        ("gasverbrennung", 4),
        ("gaskombikraftwerk", 4),
        ("gasturbine", 3),
        ("methanemissionen", 4),
        # 22 Kohle
        ("kohleförderung", 4),
        ("kohleverbrennung", 5),
        ("kohlekraftwerk", 5),
        ("kohlevergasung", 4),
        ("kohleverflüssigung", 4),
        ("kohle", 4),
        ("steinkohle", 4),
        ("braunkohle", 4),
        # 23 CO2-Abscheidung und -Speicherung (CCS)
        ("co2-abscheidung", 5),
        ("co2-speicherung", 5),
        ("co2-transport", 4),
        ("co2-sequestrierung", 5),
        ("kohlenstoffabscheidung", 5),
        ("ccs", 5),
        # Allgemein Feld 2
        ("fossile energie", 3),
        ("fossile energieträger", 3),
        ("fossile brennstoffe", 3),
    ),
    FIELD_RENEWABLE: (
        # 31 Solarenergie
        ("solarthermie", 5),
        ("sonnenkollektor", 4),
        ("photovoltaik", 5),
        ("solarzelle", 4),
        ("solarmodul", 4),
        ("solaranlage", 4),
        ("agrivoltaik", 5),
        ("solarkraftwerk", 5),
        ("solarenergie", 4),
        ("sonnenenergie", 4),
        # 32 Windenergie
        ("onshore-wind", 4),
        ("offshore-wind", 5),
        ("windenergie", 5),
        ("windkraft", 4),
        ("windkraftanlage", 5),
        ("windpark", 4),
        ("windturbine", 4),
        # 33 Meeresenergie
        ("gezeitenenergie", 5),
        ("gezeitenkraftwerk", 5),
        ("wellenenergie", 4),
        ("wellenkraftwerk", 4),
        ("osmosekraftwerk", 4),
        ("meeresenergie", 4),
        # 34 Bioenergie
        ("biokraftstoff", 4),
        ("biotreibstoff", 4),
        ("bioethanol", 4),
        ("biodiesel", 4),
        ("algentreibstoff", 4),
        ("flugtreibstoff", 4),
        ("holzpellets", 4),
        ("holzenergie", 4),
        ("energieholz", 4),
        ("biogas", 5),
        ("biogasanlage", 5),
        ("biomethan", 5),
        ("anaerobe vergärung", 4),
        ("bioraffinerie", 4),
        ("biomasse", 4),
        ("bioenergie", 4),
        # 35 Geothermie
        ("geothermie", 5),
        ("tiefengeothermie", 5),
        ("erdwärme", 4),
        ("erdwärmesonde", 4),
        ("hydrothermal", 4),
        # 36 Wasserkraft
        ("wasserkraft", 5),
        ("wasserkraftwerk", 5),
        ("grosswasserkraft", 5),
        ("kleinwasserkraft", 5),
        ("laufwasserkraftwerk", 5),
        ("speicherkraftwerk", 4),
        # Allgemein Feld 3
        ("erneuerbare energien", 3),
        ("erneuerbare energie", 3),
    ),
    FIELD_NUCLEAR: (
        # 41 Kernspaltung, Brennstoffkreislauf & Sicherheit
        ("kernspaltung", 5),
        ("leichtwasserreaktor", 5),
        ("druckwasserreaktor", 5),
        ("siedewasserreaktor", 5),
        ("schwerwasserreaktor", 5),
        ("kleinreaktor", 5),
        ("brennstoffkreislauf", 4),
        ("urananreicherung", 5),
        ("brennelement", 4),
        ("wiederaufarbeitung", 5),
        ("radioaktive abfälle", 5),
        ("tiefenlager", 5),
        ("endlager", 4),
        ("brutreaktor", 5),
        ("reaktorsicherheit", 5),
        ("rückbau", 4),
        ("stilllegung", 4),
        # 42 Kernfusion
        ("kernfusion", 5),
        ("fusionsreaktor", 5),
        ("magnetischer einschluss", 4),
        ("trägheitseinschluss", 4),
        ("tokamak", 5),
        ("stellarator", 5),
        # Allgemein Feld 4
        ("kernenergie", 5),
        ("kernkraft", 5),
        ("kernkraftwerk", 5),
        ("atomkraft", 5),
        ("nuklear", 4),
        ("nukleare sicherheit", 5),
        ("radioaktiv", 4),
        ("strahlungsschutz", 4),
        ("akw", 5),
    ),
    FIELD_HYDROGEN: (
        # 51 Wasserstoff
        ("wasserstoffproduktion", 5),
        ("wasserstoffherstellung", 5),
        ("elektrolyse", 4),
        ("elektrolyseur", 5),
        ("wasserstoffspeicher", 5),
        ("wasserstoffspeicherung", 5),
        ("wasserstofftransport", 4),
        ("wasserstoffleitung", 4),
        ("wasserstoffpipeline", 5),
        ("wasserstofftankstelle", 5),
        ("wasserstoff", 5),
        ("power-to-gas", 4),
        ("power-to-x", 4),
        ("synthetische treibstoffe", 4),
        ("ammoniak", 4),
        # 52 Brennstoffzellen
        ("brennstoffzelle", 5),
        ("brennstoffzellen", 5),
        ("brennstoffzellenanlage", 5),
    ),
    FIELD_POWER: (
        # 61 Stromerzeugung (allgemein)
        ("stromerzeugung", 2),
        ("kraftwerkstechnologie", 3),
        ("wärme-kraft-kopplung", 4),
        ("wkk", 4),
        # 62 Stromübertragung und -verteilung
        ("stromnetz", 5),
        ("übertragungsnetz", 5),
        ("höchstspannungsnetz", 5),
        ("verteilnetz", 4),
        ("netzbau", 4),
        ("netzanschluss", 4),
        ("netzausbau", 4),
        ("freileitung", 4),
        ("erdkabel", 4),
        ("supraleiter", 4),
        ("leistungselektronik", 4),
        ("wechselrichter", 4),
        ("hgü", 4),
        ("hochspannungsgleichstrom", 4),
        ("intelligentes stromnetz", 4),
        ("netzregelung", 4),
        ("netzstabilität", 4),
        ("lastmanagement", 4),
        ("virtuelles kraftwerk", 4),
        ("cybersicherheit", 3),
        # 63 Energiespeicher (ohne Fahrzeuge)
        ("batteriespeicher", 5),
        ("grossbatterie", 5),
        ("redox-flow", 5),
        ("stromspeicher", 5),
        ("energiespeicher", 4),
        ("pumpspeicher", 5),
        ("pumpspeicherkraftwerk", 5),
        ("druckluftspeicher", 4),
        ("schwungradspeicher", 4),
        ("wärmespeicher", 4),
        ("saisonalspeicher", 4),
    ),
    FIELD_CROSS: (
        # 71 & 72 Querschnitt & Grundlagenforschung
        ("energiesystemanalyse", 4),
        ("energiesystem", 2),
        ("energieperspektiven", 4),
        ("energiemodellierung", 4),
        ("energieforschung", 3),
        ("grundlagenforschung", 3),
        ("energiewirtschaft", 3),
        ("versorgungssicherheit", 3),
        ("digitalisierung energiesystem", 4),
    ),
}

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"[ \t]+")


class NsbError(Exception):
    """Die NSB-Anfrage ist nach den Wiederholungen fehlgeschlagen."""


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
    )
    return session


def _pause() -> None:
    time.sleep(REQUEST_PAUSE_SECONDS)


def request_json(
    session: requests.Session,
    path: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """GET mit Timeout, Wiederholung und exponentiellem Backoff."""
    url = f"{API_BASE}{path}"
    delay = 1.0
    last_error = "unbekannter Fehler"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = str(exc)
            logger.warning(
                "Verbindung fehlgeschlagen (%s), Versuch %s/%s: %s",
                path,
                attempt,
                MAX_ATTEMPTS,
                exc,
            )
        else:
            if response.status_code in RETRY_STATUS:
                last_error = f"HTTP {response.status_code}"
                logger.warning(
                    "HTTP %s bei %s, Versuch %s/%s",
                    response.status_code,
                    path,
                    attempt,
                    MAX_ATTEMPTS,
                )
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            elif response.status_code >= 400:
                detail = response.text[:300].replace("\n", " ")
                raise NsbError(f"HTTP {response.status_code} bei {path}: {detail}")
            else:
                try:
                    payload = response.json()
                except ValueError as exc:
                    last_error = f"kein JSON: {exc}"
                    logger.warning("Antwort ist kein JSON (%s), Versuch %s/%s", path, attempt, MAX_ATTEMPTS)
                else:
                    if not isinstance(payload, dict):
                        raise NsbError(f"Unerwartete Antwort bei {path}")
                    return payload
        if attempt < MAX_ATTEMPTS:
            time.sleep(min(delay, 30.0))
            delay = min(delay * 2, 30.0)
    raise NsbError(f"{path}: {last_error}")


def plain_text(value: Any) -> str:
    """Macht aus HTML oder einer Liste von Absätzen lesbaren Text."""
    if value is None:
        return ""
    if isinstance(value, list):
        parts = [plain_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    text = html.unescape(str(value))
    text = _TAG_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text)
    return text.strip()


def _id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, int)):
        return [str(value)]
    if isinstance(value, dict):
        for key in ("id", "topicId", "publisherId", "topicID", "publisherID"):
            if value.get(key) is not None:
                return [str(value[key])]
        return []
    if isinstance(value, list):
        found: list[str] = []
        for item in value:
            found.extend(_id_list(item))
        return found
    return []


def _unique(ids: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _keyword_in(haystack: str, keyword: str) -> bool:
    """Kurze Kürzel nur als ganzes Wort, längere Begriffe auch in Komposita."""
    needle = keyword.casefold()
    if len(needle) <= 4:
        return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack) is not None
    return needle in haystack


def _field_score(field: str, haystack: str) -> tuple[int, int, int]:
    """(höchstes Gewicht, Summe, Anzahl). Spezifischer schlägt häufiger-generisch."""
    max_weight = 0
    total_weight = 0
    count = 0
    for keyword, weight in ENERGY_KEYWORDS[field]:
        if _keyword_in(haystack, keyword):
            max_weight = max(max_weight, weight)
            total_weight += weight
            count += 1
    return max_weight, total_weight, count


def _topic_phrases(value: Any) -> list[str]:
    """Lesbare Themenbezeichnungen aus der NSB-Nutzlast."""
    phrases: list[str] = []
    if isinstance(value, dict):
        for key in ("name", "label", "title"):
            item = value.get(key)
            if isinstance(item, str):
                phrases.append(item)
        translations = value.get("translations")
        if isinstance(translations, dict):
            german = translations.get("de") or translations.get("DE")
            if isinstance(german, str):
                phrases.append(german)
            elif isinstance(german, dict):
                phrases.extend(_topic_phrases(german))
        for key in ("topic", "topics"):
            if key in value:
                phrases.extend(_topic_phrases(value[key]))
    elif isinstance(value, list):
        for item in value:
            phrases.extend(_topic_phrases(item))
    return phrases


def classify_energy_field(
    title: str,
    text: str,
    topic_ids: list[str] | set[str] | None = None,
    publisher_ids: list[str] | set[str] | None = None,
    topic_labels: list[str] | None = None,
) -> str | None:
    """Ordnet Titel, Text und Themen einem Feld 1–7 zu.

    Gewinnt das Feld mit dem spezifischsten Stichwort. Bei gleichem Score
    bleibt die kleinere Kategorienummer. Feld 8 nur für Energie-Publisher
    ohne Treffer in 1–7. Sonst ``None`` (Mitteilung wird nicht gespeichert).
    """
    topics = [str(item) for item in (topic_ids or [])]
    publishers = {str(item) for item in (publisher_ids or [])}
    mapped = [NSB_TOPIC_LABELS[topic] for topic in topics if topic in NSB_TOPIC_LABELS]
    extra = list(topic_labels or [])
    haystack = plain_text("\n".join([title, text, *extra, *mapped])).casefold()
    best_field: str | None = None
    best_score = (0, 0, 0)
    for field in CLASSIFIED_FIELDS:
        score = _field_score(field, haystack)
        if score > best_score:
            best_score = score
            best_field = field
    if best_field is not None and best_score[0] > 0:
        return best_field
    if publishers & ENERGY_PUBLISHER_IDS:
        return FIELD_UNALLOCATED
    return None


def publication_timestamp(payload: dict[str, Any]) -> datetime | None:
    """Veröffentlichungsdatum. Fallback ist das Ankündigungsdatum."""
    candidates = [payload.get("publishDate")]
    document = (payload.get("content") or {}).get("document") or {}
    metadata = document.get("metadata") or (payload.get("content") or {}).get("metadata") or {}
    systemdata = document.get("systemdata") or (payload.get("content") or {}).get("systemdata") or {}
    candidates.extend(
        [
            metadata.get("announcementDate"),
            systemdata.get("visiblePublicationDate"),
            systemdata.get("firstPublicationDate"),
        ]
    )
    for raw in candidates:
        if not raw or not isinstance(raw, str):
            continue
        stamp = raw.strip()
        if stamp.endswith("Z"):
            stamp = stamp[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(stamp)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return None


def article_record(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Baut einen articles-Datensatz oder None, wenn kein Energiefeld passt."""
    article_id = payload.get("id")
    if not isinstance(article_id, str) or article_id == "":
        return None
    title = plain_text(payload.get("title"))
    description = plain_text(payload.get("description"))
    body = plain_text(payload.get("text"))
    if description and description not in body:
        text = f"{description}\n\n{body}".strip()
    else:
        text = body or description
    topic_ids = _unique(_id_list(payload.get("topics")) + _id_list(payload.get("coPublisherTopics")))
    publisher_ids = _unique(_id_list(payload.get("publishers")) + _id_list(payload.get("coPublishers")))
    labels = _topic_phrases(payload.get("topics")) + _topic_phrases(payload.get("coPublisherTopics"))
    field = classify_energy_field(title, text, topic_ids, publisher_ids, labels)
    if field is None:
        return None
    published = publication_timestamp(payload)
    if published is None:
        logger.warning("Kein Veröffentlichungsdatum für %s", article_id)
        return None
    energy_topic = next((topic for topic in topic_ids if topic in NSB_TOPIC_LABELS), None)
    language = payload.get("lang") if isinstance(payload.get("lang"), str) else "de"
    return {
        "id": article_id,
        "title": title,
        "text": text,
        "date": published.date().isoformat(),
        "year": published.year,
        "language": language,
        "publisher_id": publisher_ids[0] if publisher_ids else None,
        "topic_id": energy_topic or (topic_ids[0] if topic_ids else None),
        "energy_field": field,
        "vector_blob": None,
    }


def iter_search_pages(
    session: requests.Session,
    start: datetime,
    end: datetime,
) -> Iterator[dict[str, Any]]:
    """Seiten der Suche. ``limit`` ist höchstens 50, ``offset`` blättert weiter."""
    offset = 0
    seen_first_id: str | None = None
    while True:
        params = {
            "start_date": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_date": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "languages": "de",
            "limit": PAGE_LIMIT,
            "offset": offset,
        }
        try:
            payload = request_json(session, SEARCH_PATH, params)
        except NsbError as exc:
            logger.error("Suchseite offset=%s übersprungen: %s", offset, exc)
            break
        finally:
            _pause()
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list) or not items:
            break
        first_id = items[0].get("id") if isinstance(items[0], dict) else None
        if isinstance(first_id, str) and first_id == seen_first_id:
            logger.warning("Suchseite offset=%s wiederholt sich, Abbruch", offset)
            break
        if isinstance(first_id, str):
            seen_first_id = first_id
        total = payload.get("pageResults")
        logger.info(
            "Suchseite offset=%s, %s Treffer auf der Seite, pageResults=%s",
            offset,
            len(items),
            total,
        )
        yield payload
        offset += len(items)
        if isinstance(total, int) and offset >= total:
            break
        if len(items) < PAGE_LIMIT:
            break


def fetch_detail(session: requests.Session, article_id: str) -> dict[str, Any]:
    """Lädt eine einzelne Mitteilung."""
    path = "/" + quote(article_id, safe="")
    try:
        return request_json(session, path)
    finally:
        _pause()


def sync_news(
    *,
    start: datetime,
    end: datetime,
    db_path: str | None = None,
) -> dict[str, int]:
    """Sucht Mitteilungen, lädt Details und speichert passende neue Artikel."""
    init_db(db_path)
    stats = {
        "listed": 0,
        "known": 0,
        "inserted": 0,
        "skipped": 0,
        "errors": 0,
    }
    session = _session()
    try:
        for page in iter_search_pages(session, start, end):
            for item in page.get("items") or []:
                if not isinstance(item, dict):
                    continue
                stats["listed"] += 1
                article_id = item.get("id")
                if not isinstance(article_id, str) or article_id == "":
                    stats["errors"] += 1
                    logger.error("Listeneintrag ohne id")
                    continue
                if get_article_by_id(article_id, db_path=db_path) is not None:
                    stats["known"] += 1
                    continue
                try:
                    detail = fetch_detail(session, article_id)
                except NsbError as exc:
                    stats["errors"] += 1
                    logger.error("Detail %s übersprungen: %s", article_id, exc)
                    continue
                record = article_record(detail)
                if record is None or not (start.year <= record["year"] <= end.year):
                    stats["skipped"] += 1
                    continue
                upsert_article(record, db_path=db_path)
                stats["inserted"] += 1
                logger.info(
                    "Gespeichert %s (%s, %s)",
                    article_id,
                    record["energy_field"],
                    record["date"],
                )
    finally:
        session.close()
    return stats


def window_for_years(
    year_from: int,
    year_to: int,
    *,
    today: datetime | None = None,
) -> tuple[datetime, datetime]:
    """Zeitfenster von Jahresanfang bis Jahresende, gekappt auf heute (UTC)."""
    if year_from > year_to:
        raise ValueError("year-from liegt nach year-to")
    now = today or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    start = datetime(year_from, 1, 1, tzinfo=timezone.utc)
    end = datetime(year_to, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    today_end = now.astimezone(timezone.utc).replace(hour=23, minute=59, second=59, microsecond=0)
    return start, min(end, today_end)


def print_storage_counts(db_path: str | None = None) -> None:
    """Gibt gespeicherte Artikel je Feld 1–8 und je Jahr ab 2014 aus."""
    year_to = datetime.now(timezone.utc).year
    with get_connection(db_path) as connection:
        field_rows = connection.execute(
            "SELECT energy_field, COUNT(*) AS n FROM articles GROUP BY energy_field"
        ).fetchall()
        year_rows = connection.execute(
            "SELECT year, COUNT(*) AS n FROM articles WHERE year >= ? GROUP BY year",
            (COUNT_YEAR_FROM,),
        ).fetchall()
    by_field = {row["energy_field"]: row["n"] for row in field_rows}
    by_year = {row["year"]: row["n"] for row in year_rows}
    print("Artikel je Energiefeld:")
    for field in ENERGY_FIELDS:
        print(f"  {field}: {by_field.get(field, 0)}")
    print("Artikel je Jahr:")
    for year in range(COUNT_YEAR_FROM, year_to + 1):
        print(f"  {year}: {by_year.get(year, 0)}")


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m src.fetch_nsb [--year-from JAHR] [--year-to JAHR]``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Deutschsprachige NSB-Mitteilungen den acht IEA/BFE-Feldern zuordnen."
    )
    parser.add_argument("--year-from", type=int, default=2014, help="Erstes Jahr (Default 2014)")
    parser.add_argument(
        "--year-to",
        type=int,
        default=datetime.now(timezone.utc).year,
        help="Letztes Jahr (Default aktuelles Jahr)",
    )
    args = parser.parse_args(argv)
    try:
        start, end = window_for_years(args.year_from, args.year_to)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    if start > end:
        logger.error("Das Zeitfenster liegt in der Zukunft.")
        return 2
    logger.info("Zeitfenster %s bis %s", start.date().isoformat(), end.date().isoformat())
    stats = sync_news(start=start, end=end)
    logger.info(
        "Fertig: %s gelistet, %s bekannt, %s neu, %s ohne Energiefeld, %s Fehler",
        stats["listed"],
        stats["known"],
        stats["inserted"],
        stats["skipped"],
        stats["errors"],
    )
    print_storage_counts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
