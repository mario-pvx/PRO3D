# Energieforschungs-Pipeline

Python-Projekt für eine ML/NLP-Pipeline zu Artikeln aus der Energieforschung.
Artikel und Förderzahlen liegen in einer lokalen SQLite-Datenbank.

Ziel des Projektes ist es aus Vernehmlassungen, Postulaten und generellen Berichterstattungen von Seiten des Bundes in der Schweiz eine Brücke zu den tatsächlichen Forschungsgeldern im Energiebereich pro Jahr herzustellen. Methodisch wandeln wir entsprechende Texte in Vektoren um via diversen Embedding-Modellen, ziehen aus der erstellten Kovarianzmatrix die Eigenvektoren und verwenden diese über die letzten zwei Jahrzehnten als Referenzpunkt. Jeder Artikelvektor wird auf die Hauptachsen bzw. Eigenvektoren projiziert und anschliessend werden diese neuen Koordinaten entlang den Hauptsachsen als Regressoren verwendet im Versuch via multipler linearer Regression ein Muster zu finden, wobei die Forschungsgeldern pro Jahr und Energiefeld als Zielvariable dienen.

## Installation

Im Projektroot:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Unter Windows die Umgebung mit `.venv\Scripts\activate` aktivieren.

`sqlite3` gehört zur Python-Standardbibliothek und steht deshalb nicht in
`requirements.txt`.

## Datenbank anlegen

```bash
python -m src.database
```

Der Befehl legt die Tabellen in `data/energy_research.db` an. Der Pfad hängt
am Projektroot, nicht am aktuellen Arbeitsverzeichnis. Dadurch trifft ein
Import aus `src` oder aus einem Notebook dieselbe Datei, solange das
Projektroot auf `PYTHONPATH` liegt (beim Start im Projektroot ist das der
Fall).

`*.db` steht in `.gitignore` und wird nicht eingecheckt.

## Mitteilungen laden

```bash
python -m src.fetch_nsb
python -m src.fetch_nsb --year-from 2024 --year-to 2025
```

Der Aufruf holt deutschsprachige Mitteilungen vom News Service Bund
(`https://www.newsd.admin.ch/v1/`) ab 2002 bis heute, sofern keine Jahre
angegeben sind. Titel, Volltext und Themen-Tags werden einem der acht
IEA/BFE-Felder zugeordnet:

1. `1_ENERGY_EFFICIENCY` — Energieeffizienz
2. `2_FOSSIL_FUELS` — fossile Energieträger
3. `3_RENEWABLE_ENERGY` — erneuerbare Energien
4. `4_NUCLEAR` — Kernenergie
5. `5_HYDROGEN_FUEL_CELLS` — Wasserstoff und Brennstoffzellen
6. `6_POWER_AND_STORAGE` — Strom und Speicher
7. `7_CROSS_CUTTING` — Querschnittsthemen
8. `8_UNALLOCATED` — energiebezogen, aber keiner Kategorie 1–7 zuordenbar

Feld 8 gilt nur, wenn kein Stichwort aus 1–7 trifft und die Mitteilung von
einem Energie-Publisher stammt (Bundesamt für Energie, ElCom oder die
Kommission für nukleare Sicherheit). Andere Mitteilungen werden übersprungen.
Treffen mehrere Felder zu, gewinnt das spezifischere Stichwort. Schon
vorhandene ids werden übersprungen und nicht erneut geladen. Am Ende stehen
die gespeicherten Anzahlen je Feld und je Jahr ab 2002. Der erste Lauf über
den ganzen Zeitraum dauert länger, weil jede neue Mitteilung einzeln
abgerufen wird.

## Embeddings

```bash
python -m src.embeddings
python -m src.embeddings --library fasttext
```

Der Aufruf liest Artikel der Jahre 2002 bis 2024 und schreibt Vektoren in die
Tabellen `fasttext`, `sentence_transformers` und `spacy`. Eingebettet werden
Titel und Text als eine Zeichenkette. Zeilen mit gesetztem `vector_blob`
bleiben stehen, ein zweiter Lauf macht also weiter. `--library` beschränkt
den Lauf auf eine Bibliothek.

FastText mittelt die Wortvektoren bekannter Tokens aus `data/cc.de.300.bin`.
Diese Datei muss separat heruntergeladen werden aufgrund ihrer Grösse (+7GB) und im Ordner /data abgespeichert werden (Bezug:
<https://fasttext.cc/docs/en/crawl-vectors.html>). sentence-transformers nutzt
`intfloat/multilingual-e5-base` mit dem Präfix `passage: ` und normalisierten
Vektoren. spaCy nutzt
`de_core_news_lg` (`python -m spacy download de_core_news_lg`).

## Hauptkomponenten

```bash
python -m src.pca_features
```

Für `fasttext`, `sentence_transformers` und `spacy` rechnet das Skript eine PCA
mit fünf Komponenten auf den Vektoren der Jahre 2002 bis 2024. Die Spalten
werden nur zentriert, nicht skaliert. Tabellen mit weniger als fünf Vektoren
werden übersprungen. Die Modelle liegen unter `data/pca_fasttext.pkl`,
`data/pca_sentence_transformers.pkl` und `data/pca_spacy.pkl`. `pc1` bis `pc5`
werden in die jeweilige Tabelle geschrieben.

## Förderung und OLS

```bash
python -m src.modeling
python -m src.modeling --table sentence_transformers --pool median --lag 2 --n-components 3
```

`data/fundings.xlsx` wird in `funding` geladen (`year`, `energy_field`,
`funding_amount`). Die Felder der Datei werden auf die acht Codes von
`1_ENERGY_EFFICIENCY` bis `8_UNALLOCATED` abgebildet. Für jedes Energiefeld
mit genug Jahren schätzt das Skript eine OLS der Fördersumme 2004–2024 auf
die verzögerten Pools von `pc1` bis `pcn`. Pool ist Mittel oder Median je
Jahr, über die Lag-Jahre dieselbe Funktion, ohne Gewichtung nach Artikelzahl.

## Modellvergleich

```bash
python iteration.py
python iteration.py config.yaml
```

`config.yaml` listet Tabellen, Pool, Komponenten, Lag und die acht
Energiefelder (480 Kombinationen) sowie die Förderjahre 2004–2024 und den
Datenbankpfad. `iteration.py` schätzt jede Kombination über `src/modeling.py`.
Die PCA wird nicht neu gerechnet. Pro Feld liegt eine nach adjustiertem R²
absteigend sortierte CSV unter `outputs/`, dazu `outputs/adj_r2_all.csv`.
Läufe ohne Schätzung bleiben mit Begründung in der Tabelle. `outputs/` wird
nicht eingecheckt.

## Prognose

```bash
python predict.py --energy-field 1_ENERGY_EFFICIENCY --pool mean --lag 2 --table fasttext --components 2,4 --year 2025
```

Eine Zahl für das Zieljahr, dazu eine Zeile mit den Parametern. Das Lag-Fenster kommt aus
`regression_frame`. Fehlen die Jahre in der Embedding-Tabelle, nennt das
Skript das auf Deutsch und verweist auf `src/fetch_nsb.py` und
`src/embeddings.py`. Sind Zeilen da, aber `pc1`–`pc5` leer, projiziert es sie
mit `data/pca_<tabelle>.pkl`, ohne die Datei neu zu schreiben.

## Visualisierungen

```bash
jupyter notebook notebooks/vis_*.ipynb
```

Die Notebooks lesen die gespeicherten PCA-Dateien, die Spalten `pc1` bis `pc3`
und die CSV-Dateien unter `outputs/`. Es zeigt die erklärte Varianz und die
größten Ladungen, sechs 3D-Streuungen (Bibliothek × Pool), die Residuen des
ausgewählten Modells und Feld und die statsmodels-Zusammenfassung von `fit_one`.
## Tabellen

**articles** — ein Artikel pro Zeile: `id`, `title`, `text`, `date`, `year`,
`language`, `publisher_id`, `topic_id`, `energy_field` und `vector_blob`
(bleibt beim Abruf leer).

**funding** — Fördersumme je Jahr und Energiefeld: `year`, `energy_field`,
`funding_amount`. Primärschlüssel ist `(year, energy_field)`.

**fasttext**, **sentence_transformers**, **spacy** — ein Vektor pro Artikel:
`id` (Primärschlüssel), `year`, `energy_field`, `vector_blob`, dazu `pc1` bis
`pc5`.

## Ordner

- `data/` — Datenbank, `fundings.xlsx`, lokale Modelle (`cc.de.300.bin`) und PCA-Dateien (`pca_*.pkl`)
- `config.yaml`, `iteration.py` — Raster und Vergleich der OLS-Modelle
- `predict.py` — eine Förderprognose für ein Zieljahr
- `outputs/` — CSV je Energiefeld, nicht eingecheckt
- `src/` — Python-Paket (`src/database.py`, `src/fetch_nsb.py`, `src/embeddings.py`, `src/pca_features.py`, `src/modeling.py`)
- `notebooks/` — `vis_*.ipynb` für Varianz, 3D-Streuung und Residuen
- `falsifikations_test/` — Kopie von Projekt, jedoch mit energie-irrelevanten Texten in der .db-Datei und wahren 'fundings', um Scheinkorrelation zu prüfen
- `schlussbericht`- Bericht über das ganze Projekt mitsamt Methodik, Resultaten und Schlussfolgerung. Als HTML und PDF.