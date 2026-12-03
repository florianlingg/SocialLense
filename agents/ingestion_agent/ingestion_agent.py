import json
import os
import shutil
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

CSV_PATH = "data/csv1_raw.csv"
UPLOADS_DIR = "data/uploads"
LEGACY_CSV_PATH = "agents/ingestion_agent/csv1_raw.csv"
LEGACY_PDF_PATH = "agents/ingestion_agent/test.pdf"

PRIMARY_MODEL = "gemini/gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.8-flash",
]
OVERLOAD_COOLDOWN_SECONDS = 90.0

CSV_COLUMNS = [
    "Platform", "Community", "Post ID", "Topic", "Type",
    "Original Post", "Reply To", "User", "Date", "Time", "Content",
]

ingestion_llm = None
ingestion_agent = None

_agent_cache: dict[str, Any] = {}
_discovered_models: list[str] | None = None
_unavailable_models: set[str] = set()
_model_cooldown_until: dict[str, float] = {}


class IngestionResult(dict):
    """Strukturiertes Ergebnis der Ingestion, das sich wie ein dict und wie ein Statustext verhält."""

    def __str__(self) -> str:
        return str(self.get("message", ""))


def ensure_data_migration() -> None:
    """Stellt sicher, dass der zentrale Datenordner existiert und Legacy-Dateien migriert werden."""
    csv_dir = os.path.dirname(CSV_PATH)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH) and os.path.exists(LEGACY_CSV_PATH):
        shutil.copy2(LEGACY_CSV_PATH, CSV_PATH)

    target_test_pdf = os.path.join(UPLOADS_DIR, os.path.basename(LEGACY_PDF_PATH))
    if not os.path.exists(target_test_pdf) and os.path.exists(LEGACY_PDF_PATH):
        shutil.copy2(LEGACY_PDF_PATH, target_test_pdf)


def _get_ingestion_agent(model_name: str = PRIMARY_MODEL):
    """Initialisiert und cached LLM + CrewAI-Agent für das angegebene Gemini-Modell."""
    global ingestion_llm, ingestion_agent
    if model_name not in _agent_cache:
        from crewai import Agent, LLM

        llm = LLM(
            model=model_name,
            api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.0,
        )
        agent = Agent(
            role="Data-Ingestion & Preprocessing Specialist",
            goal="Extrahiere Social-Media-Beiträge exakt aus PDF-Texten in ein valides JSON-Array.",
            backstory="Du bist ein präziser Daten-Ingenieur. Du gibst ausschließlich valides JSON zurück.",
            llm=llm,
            verbose=False,
        )
        _agent_cache[model_name] = agent
        if model_name == PRIMARY_MODEL:
            ingestion_llm = llm
            ingestion_agent = agent
    return _agent_cache[model_name]


def _discover_gemini_fallback_models() -> list[str]:
    """Ermittelt dynamisch verfügbare Gemini-Textmodelle über die Gemini-API als Fallback."""
    global _discovered_models
    if _discovered_models is not None:
        return _discovered_models

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        _discovered_models = []
        return _discovered_models

    excluded_tokens = (
        "embedding", "imagen", "veo", "tts", "audio", "live",
        "aqa", "robotics", "computer-use", "vision", "bisect", "deep-research",
    )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        candidates: list[str] = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").removeprefix("models/")
            if not name.startswith("gemini-"):
                continue
            if name.startswith(("gemini-1.", "gemini-2.")):
                continue
            lower = name.lower()
            if any(tok in lower for tok in excluded_tokens):
                continue
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if actions and not any("generateContent" in str(a) for a in actions):
                continue
            candidates.append(f"gemini/{name}")

        def _priority(model_id: str) -> tuple[int, str]:
            low = model_id.lower()
            if low == PRIMARY_MODEL:
                return (0, low)
            if "flash-lite" in low:
                return (1, low)
            if "flash" in low and "thinking" not in low and "exp" not in low:
                return (2, low)
            if "flash" in low:
                return (3, low)
            if "pro" in low and "exp" not in low:
                return (4, low)
            return (5, low)

        candidates.sort(key=_priority)
        _discovered_models = candidates
    except Exception:
        _discovered_models = []

    return _discovered_models


def _get_candidate_models(include_discovered: bool = False) -> list[str]:
    """Liefert geordnete Liste verfügbarer Modelle (aktive Modelle vor pausierten Modellen)."""
    now = time.monotonic()
    ordered: list[str] = []
    sources = list(DEFAULT_FALLBACK_MODELS)
    if include_discovered:
        sources.extend(_discover_gemini_fallback_models())

    for model_name in sources:
        if model_name in _unavailable_models or model_name in ordered:
            continue
        ordered.append(model_name)

    ready = [m for m in ordered if _model_cooldown_until.get(m, 0.0) <= now]
    cooling = sorted(
        [m for m in ordered if _model_cooldown_until.get(m, 0.0) > now],
        key=lambda m: _model_cooldown_until.get(m, 0.0),
    )
    return ready + cooling


def _is_model_not_found_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "404" in msg
        or "not_found" in msg
        or "not found" in msg
        or "is not supported for generatecontent" in msg
        or "invalid model" in msg
    )


def _is_transient_overload_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "503", "unavailable", "high demand", "overloaded",
            "429", "resource_exhausted", "rate limit", "quota",
            "500", "502", "504", "internal", "timeout", "timed out", "connection",
        )
    )


def _short_model_label(model_name: str) -> str:
    return model_name.removeprefix("gemini/")


def _normalize_text(value: Any) -> str:
    """Normalisiert Text für den inhaltlichen Duplikat-Vergleich (Kleinschreibung, getrimmte Leerzeichen)."""
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisiert Spaltenstruktur und Datentypen für CSV 1."""
    prepared = df.copy()
    for col in CSV_COLUMNS:
        if col not in prepared.columns:
            prepared[col] = ""
    prepared = prepared[CSV_COLUMNS].fillna("").astype(str)
    prepared["Post ID"] = prepared["Post ID"].str.strip()
    prepared["User"] = prepared["User"].str.strip()
    return prepared


def _parse_llm_json(raw_llm_output: str) -> list[dict[str, Any]]:
    """Extrahiert ein JSON-Array robust aus der LLM-Antwort."""
    clean_json = (
        str(raw_llm_output)
        .strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    start = clean_json.find("[")
    end = clean_json.rfind("]") + 1
    if start != -1 and end > start:
        clean_json = clean_json[start:end]
    elif not clean_json:
        return []

    records = json.loads(clean_json)
    if isinstance(records, dict):
        return [records]
    if not isinstance(records, list):
        return []
    return [r for r in records if isinstance(r, dict)]


def _format_status_message(
    *,
    added: int,
    updated: int,
    skipped_duplicates: int,
    total_rows: int,
    csv_path: str,
    existing_cleaned: int = 0,
) -> str:
    parts = [f"{added} neu hinzugefügt"]
    if updated > 0:
        parts.append(f"{updated} aktualisiert")
    parts.append(f"{skipped_duplicates} Duplikate übersprungen")
    if existing_cleaned > 0:
        parts.append(f"{existing_cleaned} Alt-Duplikate bereinigt")
    summary = ", ".join(parts)
    return f"{summary} | Gesamt in {csv_path}: {total_rows} Zeilen."


def save_and_deduplicate(raw_llm_output: str, csv_path: str | None = None) -> IngestionResult:
    """
    Führt ein Delta-Update auf CSV 1 aus und entfernt doppelte Einträge zweistufig:
      1. Exakte Duplikate / Updates anhand von 'Post ID' (keep='last').
      2. Inhaltliche Duplikate anhand von 'User' + normalisiertem 'Content' (Kleinschreibung, getrimmt).
    """
    target_path = csv_path or CSV_PATH
    if csv_path is None:
        ensure_data_migration()
    else:
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    records = _parse_llm_json(raw_llm_output)

    if os.path.exists(target_path):
        existing_df = _prepare_dataframe(pd.read_csv(target_path, dtype=str).fillna(""))
    else:
        existing_df = pd.DataFrame(columns=CSV_COLUMNS)

    new_df = _prepare_dataframe(pd.DataFrame(records)) if records else pd.DataFrame(columns=CSV_COLUMNS)
    if not new_df.empty:
        non_empty_mask = (
            (new_df["Post ID"].str.strip() != "")
            | (new_df["User"].str.strip() != "")
            | (new_df["Content"].str.strip() != "")
        )
        new_df = new_df[non_empty_mask].reset_index(drop=True)

    extracted_count = len(new_df)
    if extracted_count == 0:
        total_rows = len(existing_df)
        message = _format_status_message(
            added=0,
            updated=0,
            skipped_duplicates=0,
            total_rows=total_rows,
            csv_path=target_path,
        )
        return IngestionResult(
            extracted=0,
            added=0,
            updated=0,
            skipped_duplicates=0,
            id_duplicates_removed=0,
            content_duplicates_removed=0,
            existing_cleaned=0,
            total_rows=total_rows,
            csv_path=target_path,
            message=message,
        )

    existing_rows_by_id: dict[str, tuple[str, ...]] = {}
    for _, row in existing_df.iterrows():
        pid = row["Post ID"].strip()
        if pid:
            existing_rows_by_id[pid] = tuple(row[col] for col in CSV_COLUMNS)

    existing_tagged = existing_df.assign(_source="existing")
    new_tagged = new_df.assign(_source="new")
    combined_df = pd.concat([existing_tagged, new_tagged], ignore_index=True)

    # Schritt 1: Exakte Duplikate / Updates anhand von Post ID bereinigen (keep="last")
    pid_series = combined_df["Post ID"].str.strip()
    id_fallback = "__no_id_" + combined_df.index.astype(str)
    combined_df["_id_key"] = pid_series.where(pid_series != "", other=id_fallback)
    before_id_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["_id_key"], keep="last")
    id_duplicates_removed = before_id_dedup - len(combined_df)

    # Schritt 2: Inhaltliche Duplikate anhand von User + normalisiertem Content bereinigen
    norm_user = combined_df["User"].map(_normalize_text)
    norm_content = combined_df["Content"].map(_normalize_text)
    content_fallback = "__no_content_" + combined_df.index.astype(str)
    combined_df["_content_key"] = (norm_user + "||" + norm_content).where(
        norm_content != "", other=content_fallback
    )
    before_content_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["_content_key"], keep="first")
    content_duplicates_removed = before_content_dedup - len(combined_df)

    surviving_new = combined_df[combined_df["_source"] == "new"]
    added = 0
    updated = 0
    unchanged_id_duplicates = 0

    for _, row in surviving_new.iterrows():
        pid = row["Post ID"].strip()
        if pid and pid in existing_rows_by_id:
            current_tuple = tuple(row[col] for col in CSV_COLUMNS)
            if current_tuple != existing_rows_by_id[pid]:
                updated += 1
            else:
                unchanged_id_duplicates += 1
        else:
            added += 1

    dropped_new_rows = extracted_count - len(surviving_new)
    skipped_duplicates = dropped_new_rows + unchanged_id_duplicates

    final_df = combined_df[CSV_COLUMNS].reset_index(drop=True)
    total_rows = len(final_df)
    existing_cleaned = max(0, len(existing_df) + added - total_rows)

    final_df.to_csv(target_path, index=False, encoding="utf-8-sig")

    message = _format_status_message(
        added=added,
        updated=updated,
        skipped_duplicates=skipped_duplicates,
        total_rows=total_rows,
        csv_path=target_path,
        existing_cleaned=existing_cleaned,
    )
    return IngestionResult(
        extracted=extracted_count,
        added=added,
        updated=updated,
        skipped_duplicates=skipped_duplicates,
        id_duplicates_removed=id_duplicates_removed,
        content_duplicates_removed=content_duplicates_removed,
        existing_cleaned=existing_cleaned,
        total_rows=total_rows,
        csv_path=target_path,
        message=message,
    )


def _extract_chunk_with_fallback(
    chunk_text: str,
    on_model_switch: Callable[[str, str, str], None] | None = None,
) -> tuple[IngestionResult, str]:
    """
    Führt die Extraktion für einen Seiten-Chunk aus und wechselt bei API-Fehlern
    (z. B. 503 UNAVAILABLE, 429 Quota/Rate-Limit oder ungültigem JSON) automatisch
    auf verfügbare Fallback-Modelle.
    """
    from crewai import Crew, Task

    task_description = f"""
            Zerlege den folgenden PDF-Text in einzelne Beiträge (Ausgangspost + jede Antwort).
            Gib AUSSCHLIESSLICH ein valides JSON-Array zurück (keinen Text davor oder danach!).
            Jedes Objekt im Array MUSS exakt diese 11 Keys haben:
            - "Platform": z.B. "Reddit", "Kununu" oder "Finanztip"
            - "Community": z.B. "Finanzen" (ohne 'r/')
            - "Post ID": z.B. "T001-P" oder "C00014"
            - "Topic": Titel des Threads
            - "Type": "Ausgangspost" oder "Antwort"
            - "Original Post": Post-ID des Ausgangsposts (z.B. "T001-P")
            - "Reply To": Post-ID, auf die geantwortet wird (bei Ausgangspost leer lassen "")
            - "User": Benutzername ohne 'u/'
            - "Date": Datum im Format TT.MM.JJJJ
            - "Time": Uhrzeit im Format HH:MM
            - "Content": Der wortwörtliche, unveränderte Beitragstext

            PDF-TEXT:
            {chunk_text}
            """

    last_error: Exception | None = None
    include_discovered = False

    # Bis zu 2 Durchläufe (Durchlauf 2 nach kurzer Pause, falls alle Modelle kurzzeitig ausgelastet waren)
    for attempt_round in range(2):
        candidates = _get_candidate_models(include_discovered=include_discovered)
        if not candidates:
            break

        idx = 0
        while idx < len(candidates):
            model_name = candidates[idx]
            try:
                agent = _get_ingestion_agent(model_name)
                task = Task(
                    description=task_description,
                    expected_output="Ein valides JSON-Array mit allen Beiträgen.",
                    agent=agent,
                )
                crew = Crew(agents=[agent], tasks=[task], verbose=False)
                raw_output = str(crew.kickoff())
                chunk_result = save_and_deduplicate(raw_output)
                # Erfolgreich -> etwaigen Cooldown zurücksetzen
                _model_cooldown_until.pop(model_name, None)
                return chunk_result, model_name
            except Exception as exc:
                last_error = exc
                if _is_model_not_found_error(exc):
                    _unavailable_models.add(model_name)
                elif _is_transient_overload_error(exc):
                    _model_cooldown_until[model_name] = time.monotonic() + OVERLOAD_COOLDOWN_SECONDS

                # Beim ersten Fehler zusätzlich dynamisch alle verfügbaren API-Modelle nachladen
                if not include_discovered:
                    include_discovered = True
                    extra = _get_candidate_models(include_discovered=True)
                    for m in extra:
                        if m not in candidates and m not in _unavailable_models:
                            candidates.append(m)

                next_model = None
                for lookahead in range(idx + 1, len(candidates)):
                    if candidates[lookahead] not in _unavailable_models:
                        next_model = candidates[lookahead]
                        break

                reason = "Überlastet / API-Fehler" if _is_transient_overload_error(exc) else (
                    "Modell nicht verfügbar" if _is_model_not_found_error(exc) else "Extraktionsfehler"
                )
                if next_model:
                    print(
                        f"   [Fallback] {_short_model_label(model_name)} ({reason}) "
                        f"-> wechsle auf {_short_model_label(next_model)}"
                    )
                    if on_model_switch:
                        on_model_switch(
                            _short_model_label(model_name),
                            _short_model_label(next_model),
                            reason,
                        )

                idx += 1

        # Kurze Pause vor zweitem Durchlauf, falls alle Modelle kurzzeitig 503/429 lieferten
        if attempt_round == 0:
            time.sleep(4.0)

    raise RuntimeError(
        f"Alle Gemini-Modelle sind fehlgeschlagen. Letzter Fehler: {last_error}"
    ) from last_error


def run_ingestion(
    pdf_path: str,
    max_pages: int | None = None,
    pages_per_chunk: int = 5,
    progress_callback: Callable[[int, int, int, int, IngestionResult], None] | None = None,
    model_switch_callback: Callable[[str, str, str], None] | None = None,
) -> IngestionResult:
    """Verarbeitet eine PDF-Datei seitenweise per LLM-Agent (inkl. automatischem Modell-Fallback)."""
    ensure_data_migration()

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    limit = min(total_pages, max_pages) if max_pages else total_pages
    total_chunks = (limit + pages_per_chunk - 1) // pages_per_chunk if limit > 0 else 0
    print(f"Starte Verarbeitung von {limit} (von {total_pages}) Seiten in {pages_per_chunk}er-Blöcken...")

    total_extracted = 0
    total_added = 0
    total_updated = 0
    total_skipped = 0
    total_id_dups = 0
    total_content_dups = 0
    total_existing_cleaned = 0
    models_used: list[str] = []
    final_total_rows = (
        len(pd.read_csv(CSV_PATH, dtype=str)) if os.path.exists(CSV_PATH) else 0
    )

    for chunk_idx, start_page in enumerate(range(0, limit, pages_per_chunk), start=1):
        end_page = min(start_page + pages_per_chunk, limit)
        chunk_text = "\n".join(reader.pages[i].extract_text() or "" for i in range(start_page, end_page))
        print(f"-> Verarbeite Seiten {start_page + 1} bis {end_page}...")

        if not chunk_text.strip():
            chunk_result = IngestionResult(
                extracted=0,
                added=0,
                updated=0,
                skipped_duplicates=0,
                id_duplicates_removed=0,
                content_duplicates_removed=0,
                existing_cleaned=0,
                total_rows=final_total_rows,
                model_used="",
                csv_path=CSV_PATH,
                message=f"Seiten {start_page + 1}–{end_page}: kein extrahierbarer Text gefunden.",
            )
            if progress_callback:
                progress_callback(chunk_idx, total_chunks, start_page + 1, end_page, chunk_result)
            continue

        chunk_result, used_model = _extract_chunk_with_fallback(
            chunk_text,
            on_model_switch=model_switch_callback,
        )
        short_model = _short_model_label(used_model)
        chunk_result["model_used"] = short_model
        if short_model not in models_used:
            models_used.append(short_model)

        print(f"   Fertig [{short_model}]: {chunk_result}")

        total_extracted += chunk_result["extracted"]
        total_added += chunk_result["added"]
        total_updated += chunk_result["updated"]
        total_skipped += chunk_result["skipped_duplicates"]
        total_id_dups += chunk_result["id_duplicates_removed"]
        total_content_dups += chunk_result["content_duplicates_removed"]
        total_existing_cleaned += chunk_result["existing_cleaned"]
        final_total_rows = chunk_result["total_rows"]

        if progress_callback:
            progress_callback(chunk_idx, total_chunks, start_page + 1, end_page, chunk_result)

    final_message = _format_status_message(
        added=total_added,
        updated=total_updated,
        skipped_duplicates=total_skipped,
        total_rows=final_total_rows,
        csv_path=CSV_PATH,
        existing_cleaned=total_existing_cleaned,
    )
    return IngestionResult(
        extracted=total_extracted,
        added=total_added,
        updated=total_updated,
        skipped_duplicates=total_skipped,
        id_duplicates_removed=total_id_dups,
        content_duplicates_removed=total_content_dups,
        existing_cleaned=total_existing_cleaned,
        total_rows=final_total_rows,
        pages_processed=limit,
        total_pages=total_pages,
        models_used=models_used,
        csv_path=CSV_PATH,
        message=final_message,
    )


if __name__ == "__main__":
    ensure_data_migration()
    print(run_ingestion(os.path.join(UPLOADS_DIR, "test.pdf"), max_pages=None, pages_per_chunk=5))
