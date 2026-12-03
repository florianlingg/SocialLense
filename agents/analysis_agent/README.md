# Analyseagent

Der Agent übernimmt die CSV 1 der SocialLense-Ingestion, bildet zusammenhängende Snippets und klassifiziert sie mit CrewAI. Bei Bedarf prüft CrewAI die Snippet-Grenzen, Relevanz und Stimmung in einem zweiten Schritt. Die CSV 2 behält die Original- und Antwort-IDs sowie die wörtlichen Ausschnitte bei.

## Start

Die Befehle im SocialLense-Projektordner mit Python 3.11 oder neuer ausführen.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r agents/analysis_agent/requirements.txt
python -m agents.analysis_agent.analysis_agent
```

Für die Python-Analyse in VS Code den Interpreter der Projektumgebung unter `.venv/bin/python` auswählen.

Falls die Installation auf einem Intel-Mac an einem fehlenden LanceDB-Paket scheitert, kann `uv` diese Abhängigkeit für den speicherlosen CrewAI-Lauf auslassen.

```bash
printf 'lancedb\n' > /tmp/sociallense-analysis-excludes.txt
uv pip install --only-binary=:all: --excludes /tmp/sociallense-analysis-excludes.txt -r agents/analysis_agent/requirements.txt
```

Mit dem lokalen `GEMINI_API_KEY` aus der Ingestion-`.env` verwendet der Agent standardmäßig Gemini. `GOOGLE_API_KEY` wird ebenfalls akzeptiert. `GROQ_API_KEY` und `BLABLADOR_API_KEY` ergänzen bei Bedarf weitere Anbieter. `ANALYSIS_PROVIDER` oder `--provider` setzen den bevorzugten Anbieter. Die kommagetrennten Variablen `GOOGLE_FALLBACK_MODELS`, `GROQ_FALLBACK_MODELS` und `BLABLADOR_FALLBACK_MODELS` überschreiben die jeweiligen Ersatzmodelllisten.

Die Eingabe ist standardmäßig `agents/ingestion_agent/csv1_raw.csv`. Die fertige Datei steht unter `data/csv2.csv`. `--input` und `--output` erlauben andere Pfade. Ohne `--output` ist `data/csv2.csv` die Schnittstelle für den nächsten Verarbeitungsschritt. Für erneute Läufe muss der Ausgabepfad frei sein. Git ignoriert die standardmäßige `data/csv2.csv`.

CSV 2 enthält 22 Spalten. Klassifikationslisten werden als JSON-Listen in CSV-Zellen gespeichert. Der Agent prüft vor der Veröffentlichung, ob alle Beiträge und ihre Textabschnitte vollständig und mit den ursprünglichen IDs enthalten sind.
