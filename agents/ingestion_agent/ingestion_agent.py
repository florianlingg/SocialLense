"""Data-Ingestion-Agent: extrahiert Social-Media-Beiträge aus PDFs, dedupliziert zweistufig und schreibt CSV 1."""

import json
import os
import shutil
import time
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Pfade, Modell-Fallback-Ketten & CSV-1-Spaltenschema
# ---------------------------------------------------------------------------
CSV_PATH = "data/csv1_raw.csv"
UPLOADS_DIR = "data/uploads"
LEGACY_CSV_PATH = "agents/ingestion_agent/csv1_raw.csv"
LEGACY_PDF_PATH = "agents/ingestion_agent/test.pdf"

PRIMARY_MODEL = "gemini/gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-flash-lite-latest",
    "gemini/gemini-3-flash-preview",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.8-flash",
]
GROQ_FALLBACK_MODELS = [
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",
    "groq/llama-3.3-70b-versatile",
]
BLABLADOR_FALLBACK_MODELS = [
    "blablador/alias-fast",
    "blablador/alias-large",
]
OPENAI_COMPAT_ENDPOINTS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "blablador": ("https://api.blablador.fz-juelich.de/v1", "BLABLADOR_API_KEY"),
}
OVERLOAD_COOLDOWN_SECONDS = 90.0

CSV_COLUMNS = [
    "platform", "community", "post_id", "topic", "post_type",
    "original_post_id", "reply_to_id", "user", "date", "time", "content",
]

LEGACY_CSV1_COLUMNS = {
    "Platform": "platform",
    "Community": "community",
    "Post ID": "post_id",
    "Topic": "topic",
    "Type": "post_type",
    "Original Post": "original_post_id",
    "Reply To": "reply_to_id",
    "User": "user",
    "Date": "date",
    "Time": "time",
    "Content": "content",
}

ingestion_llm = None
ingestion_agent = None

_agent_cache: dict[tuple[str, str], Any] = {}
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

    if os.path.exists(CSV_PATH):
        try:
            header_cols = list(pd.read_csv(CSV_PATH, nrows=0, dtype=str).columns)
            if header_cols != CSV_COLUMNS and any(c in LEGACY_CSV1_COLUMNS for c in header_cols):
                migrated_df = _prepare_dataframe(pd.read_csv(CSV_PATH, dtype=str).fillna(""))
                migrated_df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
        except Exception:
            pass

    target_test_pdf = os.path.join(UPLOADS_DIR, os.path.basename(LEGACY_PDF_PATH))
    if not os.path.exists(target_test_pdf) and os.path.exists(LEGACY_PDF_PATH):
        shutil.copy2(LEGACY_PDF_PATH, target_test_pdf)


def _build_openai_compat_llm(base_url: str, model_id: str, api_key: str, timeout: int = 90):
    """Erstellt ein leichtgewichtiges CrewAI-BaseLLM für OpenAI-kompatible Endpunkte (Groq & Blablador)."""
    from crewai import BaseLLM

    class OpenAICompatLLM(BaseLLM):
        def call(self, messages, **kwargs):
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            payload = {
                "model": model_id,
                "temperature": 0.0,
                "max_tokens": 8000,
                "messages": messages,
            }
            req = Request(
                base_url.rstrip("/") + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "User-Agent": "SocialLense ingestion",
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            try:
                with urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"])
            except HTTPError as exc:
                code = exc.code
                exc.close()
                raise RuntimeError(f"HTTP {code} bei {model_id}") from None

        def supports_function_calling(self):
            return False

    return OpenAICompatLLM(model=model_id, temperature=0.0)


def _get_ingestion_agent(model_name: str = PRIMARY_MODEL, api_key: str | None = None):
    """Initialisiert und cached LLM + CrewAI-Agent für Gemini, Groq oder Blablador (inkl. Multi-Key)."""
    global ingestion_llm, ingestion_agent
    provider_prefix, _, raw_model = model_name.partition("/")
    if provider_prefix in OPENAI_COMPAT_ENDPOINTS:
        base_url, env_var = OPENAI_COMPAT_ENDPOINTS[provider_prefix]
        resolved_key = (api_key or os.getenv(env_var, "")).strip()
        cache_key = (model_name, resolved_key)
        if cache_key not in _agent_cache:
            from crewai import Agent

            llm = _build_openai_compat_llm(base_url, raw_model, resolved_key)
            _agent_cache[cache_key] = Agent(
                role="Data-Ingestion & Preprocessing Specialist",
                goal="Extrahiere Social-Media-Beiträge exakt aus PDF-Texten in ein valides JSON-Array.",
                backstory="Du bist ein präziser Daten-Ingenieur. Du gibst ausschließlich valides JSON zurück.",
                llm=llm,
                verbose=False,
            )
        return _agent_cache[cache_key]

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    cache_key = (model_name, resolved_key)
    if cache_key not in _agent_cache:
        from crewai import Agent, LLM

        llm = LLM(
            model=model_name,
            api_key=resolved_key,
            temperature=0.0,
        )
        agent = Agent(
            role="Data-Ingestion & Preprocessing Specialist",
            goal="Extrahiere Social-Media-Beiträge exakt aus PDF-Texten in ein valides JSON-Array.",
            backstory="Du bist ein präziser Daten-Ingenieur. Du gibst ausschließlich valides JSON zurück.",
            llm=llm,
            verbose=False,
        )
        _agent_cache[cache_key] = agent
        if model_name == PRIMARY_MODEL and ingestion_agent is None:
            ingestion_llm = llm
            ingestion_agent = agent
    return _agent_cache[cache_key]


def _discover_gemini_fallback_models() -> list[str]:
    """Ermittelt dynamisch verfügbare Gemini-Textmodelle über die Gemini-API als Fallback."""
    global _discovered_models
    if _discovered_models is not None:
        return _discovered_models

    from agents.analysis_agent.providers import load_provider_keys

    gemini_keys = load_provider_keys("gemini")
    api_key = gemini_keys[0] if gemini_keys else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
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


def _get_candidate_slots(include_discovered: bool = False) -> list[tuple[str, int, str]]:
    """
    Liefert geordnete (model_name, key_index, api_key)-Slots:
      Zuerst ALLE Gemini-Keys über alle Gemini-Modelle, danach Groq-Keys, danach Blablador-Keys.
    """
    from agents.analysis_agent.providers import load_provider_keys

    now = time.monotonic()
    ordered: list[tuple[str, int, str]] = []
    seen: set[tuple[str, str]] = set()

    def _append_provider(models: list[str], keys: list[str]) -> None:
        for model_name in models:
            if model_name in _unavailable_models:
                continue
            for key_idx, key_val in enumerate(keys, start=1):
                slot_key = (model_name, key_val)
                if slot_key in seen:
                    continue
                seen.add(slot_key)
                ordered.append((model_name, key_idx, key_val))

    gemini_keys = load_provider_keys("gemini")
    if gemini_keys:
        gemini_models = list(DEFAULT_FALLBACK_MODELS)
        if include_discovered:
            gemini_models.extend(_discover_gemini_fallback_models())
        _append_provider(gemini_models, gemini_keys)

    groq_keys = load_provider_keys("groq")
    if groq_keys:
        _append_provider(GROQ_FALLBACK_MODELS, groq_keys)

    blab_keys = load_provider_keys("blablador")
    if blab_keys:
        _append_provider(BLABLADOR_FALLBACK_MODELS, blab_keys)

    ready = [s for s in ordered if _model_cooldown_until.get(f"{s[0]}#{s[1]}", 0.0) <= now]
    cooling = sorted(
        [s for s in ordered if _model_cooldown_until.get(f"{s[0]}#{s[1]}", 0.0) > now],
        key=lambda s: _model_cooldown_until.get(f"{s[0]}#{s[1]}", 0.0),
    )
    return ready + cooling


def _get_candidate_models(include_discovered: bool = False) -> list[str]:
    """Abwärtskompatible Liste eindeutiger Modellnamen."""
    return list(dict.fromkeys(slot[0] for slot in _get_candidate_slots(include_discovered=include_discovered)))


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


# ---------------------------------------------------------------------------
# Text-Normalisierung, JSON-Parsing & zweistufige Deduplizierung
# ---------------------------------------------------------------------------
def _normalize_text(value: Any) -> str:
    """Normalisiert Text für den inhaltlichen Duplikat-Vergleich (Kleinschreibung, getrimmte Leerzeichen)."""
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisiert Spaltenstruktur (inkl. Legacy-Spaltennamen) und Datentypen für CSV 1."""
    prepared = df.copy()
    rename_map = {
        old: new
        for old, new in LEGACY_CSV1_COLUMNS.items()
        if old in prepared.columns and new not in prepared.columns
    }
    if rename_map:
        prepared = prepared.rename(columns=rename_map)
    for col in CSV_COLUMNS:
        if col not in prepared.columns:
            prepared[col] = ""
    prepared = prepared[CSV_COLUMNS].fillna("").astype(str)
    prepared["post_id"] = prepared["post_id"].str.strip()
    prepared["user"] = prepared["user"].str.strip()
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
            (new_df["post_id"].str.strip() != "")
            | (new_df["user"].str.strip() != "")
            | (new_df["content"].str.strip() != "")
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
        pid = row["post_id"].strip()
        if pid:
            existing_rows_by_id[pid] = tuple(row[col] for col in CSV_COLUMNS)

    existing_tagged = existing_df.assign(_source="existing")
    new_tagged = new_df.assign(_source="new")
    combined_df = pd.concat([existing_tagged, new_tagged], ignore_index=True)

    # Schritt 1: Exakte Duplikate / Updates anhand von post_id bereinigen (keep="last")
    pid_series = combined_df["post_id"].str.strip()
    id_fallback = "__no_id_" + combined_df.index.astype(str)
    combined_df["_id_key"] = pid_series.where(pid_series != "", other=id_fallback)
    before_id_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["_id_key"], keep="last")
    id_duplicates_removed = before_id_dedup - len(combined_df)

    # Schritt 2: Inhaltliche Duplikate anhand von user + normalisiertem content bereinigen
    norm_user = combined_df["user"].map(_normalize_text)
    norm_content = combined_df["content"].map(_normalize_text)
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
        pid = row["post_id"].strip()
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


# ---------------------------------------------------------------------------
# Inhalts-Duplikate in CSV 1 identifizieren & gezielt löschen
# ---------------------------------------------------------------------------
def find_content_duplicates_csv1(
    df: pd.DataFrame | None = None,
    csv_path: str | None = None,
) -> tuple[pd.DataFrame, int, int]:
    """
    Findet alle inhaltsgleichen Beiträge in CSV 1 (normalisierter `content`,
    unabhängig vom Nutzer). Gibt `(duplicates_df, excess_count, group_count)` zurück:
      - `duplicates_df`: alle betroffenen Zeilen mit führenden Spalten `vorkommen`
        und `duplikat_status` ("Behalten" für den ersten Eintrag, "Duplikat" für Kopien)
      - `excess_count`: Anzahl löschbarer Duplikat-Zeilen
      - `group_count`: Anzahl unterschiedlicher wiederholter Inhalte
    """
    if df is None:
        target_path = csv_path or CSV_PATH
        if not os.path.exists(target_path):
            empty = pd.DataFrame(columns=["vorkommen", "duplikat_status", *CSV_COLUMNS])
            return empty, 0, 0
        source_df = _prepare_dataframe(pd.read_csv(target_path, dtype=str).fillna(""))
    else:
        source_df = _prepare_dataframe(df)

    if source_df.empty:
        empty = pd.DataFrame(columns=["vorkommen", "duplikat_status", *CSV_COLUMNS])
        return empty, 0, 0

    norm_content = source_df["content"].map(_normalize_text)
    non_empty = norm_content[norm_content != ""]
    counts = non_empty.value_counts()
    dup_keys = counts[counts > 1]

    if dup_keys.empty:
        empty = pd.DataFrame(columns=["vorkommen", "duplikat_status", *CSV_COLUMNS])
        return empty, 0, 0

    dup_mask = norm_content.isin(dup_keys.index)
    dup_df = source_df[dup_mask].copy()
    dup_df["_norm_content"] = norm_content[dup_mask]
    dup_df["_orig_order"] = range(len(dup_df))
    dup_df["vorkommen"] = dup_df["_norm_content"].map(dup_keys).astype(int)

    # Erster Eintrag je Gruppe wird behalten, alle weiteren gelten als löschbare Duplikate
    is_excess = dup_df.duplicated(subset=["_norm_content"], keep="first")
    dup_df["duplikat_status"] = is_excess.map({False: "Behalten", True: "Duplikat"})

    dup_df = dup_df.sort_values(
        by=["vorkommen", "_norm_content", "_orig_order"],
        ascending=[False, True, True],
    )
    out_cols = ["vorkommen", "duplikat_status", *CSV_COLUMNS]
    return dup_df[out_cols].reset_index(drop=True), int(is_excess.sum()), int(len(dup_keys))


def remove_content_duplicates_csv1(csv_path: str | None = None) -> dict[str, int]:
    """
    Entfernt alle überschüssigen inhaltsgleichen Zeilen (normalisierter `content`,
    erster Eintrag bleibt erhalten) atomar aus CSV 1.
    """
    target_path = csv_path or CSV_PATH
    if not os.path.exists(target_path):
        return {"removed": 0, "remaining": 0, "groups_cleaned": 0}

    df = _prepare_dataframe(pd.read_csv(target_path, dtype=str).fillna(""))
    if df.empty:
        return {"removed": 0, "remaining": 0, "groups_cleaned": 0}

    norm_content = df["content"].map(_normalize_text)
    fallback_keys = "__empty_content_" + df.index.astype(str)
    dedup_key = norm_content.where(norm_content != "", other=fallback_keys)

    vc = norm_content[norm_content != ""].value_counts()
    groups_cleaned = int((vc > 1).sum())

    keep_mask = ~dedup_key.duplicated(keep="first")
    cleaned_df = df[keep_mask][CSV_COLUMNS].reset_index(drop=True)
    removed = int(len(df) - len(cleaned_df))

    if removed > 0:
        tmp_path = f"{target_path}.tmp"
        cleaned_df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
        os.replace(tmp_path, target_path)

    return {
        "removed": removed,
        "remaining": int(len(cleaned_df)),
        "groups_cleaned": groups_cleaned,
    }


def delete_rows_csv1(post_ids: list[str], csv_path: str | None = None) -> dict[str, int]:
    """Entfernt einzelne ausgewählte Einträge anhand ihrer `post_id` atomar aus CSV 1."""
    target_path = csv_path or CSV_PATH
    targets = {str(pid).strip() for pid in post_ids if str(pid).strip()}
    if not targets or not os.path.exists(target_path):
        return {"removed": 0, "remaining": 0}

    df = _prepare_dataframe(pd.read_csv(target_path, dtype=str).fillna(""))
    if df.empty:
        return {"removed": 0, "remaining": 0}

    keep_mask = ~df["post_id"].str.strip().isin(targets)
    cleaned_df = df[keep_mask][CSV_COLUMNS].reset_index(drop=True)
    removed = int(len(df) - len(cleaned_df))

    if removed > 0:
        tmp_path = f"{target_path}.tmp"
        cleaned_df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
        os.replace(tmp_path, target_path)

    return {"removed": removed, "remaining": int(len(cleaned_df))}


# ---------------------------------------------------------------------------
# PDF-Verarbeitung & LLM-Extraktion mit Multi-Provider-Fallback
# ---------------------------------------------------------------------------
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
            - "platform": z.B. "Reddit", "Kununu" oder "Finanztip"
            - "community": z.B. "Finanzen" (ohne 'r/')
            - "post_id": z.B. "T001-P" oder "C00014"
            - "topic": Titel des Threads
            - "post_type": "Ausgangspost" oder "Antwort"
            - "original_post_id": Post-ID des Ausgangsposts (z.B. "T001-P")
            - "reply_to_id": Post-ID, auf die geantwortet wird (bei Ausgangspost leer lassen "")
            - "user": Benutzername ohne 'u/'
            - "date": Datum im Format TT.MM.JJJJ
            - "time": Uhrzeit im Format HH:MM
            - "content": Der wortwörtliche, unveränderte Beitragstext

            PDF-TEXT:
            {chunk_text}
            """

    last_error: Exception | None = None
    include_discovered = False

    # Bis zu 3 Durchläufe (mit kurzer Pause dazwischen, falls alle Keys kurzzeitig im RPM-Limit waren)
    for attempt_round in range(3):
        candidates = _get_candidate_slots(include_discovered=include_discovered)
        if not candidates:
            break

        idx = 0
        while idx < len(candidates):
            model_name, key_idx, api_key = candidates[idx]
            slot_id = f"{model_name}#{key_idx}"
            slot_label = f"{_short_model_label(model_name)} (Key #{key_idx})"
            try:
                agent = _get_ingestion_agent(model_name, api_key=api_key)
                task = Task(
                    description=task_description,
                    expected_output="Ein valides JSON-Array mit allen Beiträgen.",
                    agent=agent,
                )
                crew = Crew(agents=[agent], tasks=[task], verbose=False)
                raw_output = str(crew.kickoff())
                chunk_result = save_and_deduplicate(raw_output)
                _model_cooldown_until.pop(slot_id, None)
                return chunk_result, model_name
            except Exception as exc:
                last_error = exc
                if _is_model_not_found_error(exc):
                    _unavailable_models.add(model_name)
                elif _is_transient_overload_error(exc):
                    _model_cooldown_until[slot_id] = time.monotonic() + OVERLOAD_COOLDOWN_SECONDS

                if not include_discovered:
                    include_discovered = True
                    extra = _get_candidate_slots(include_discovered=True)
                    existing_pairs = {(c[0], c[2]) for c in candidates}
                    for s in extra:
                        if (s[0], s[2]) not in existing_pairs and s[0] not in _unavailable_models:
                            candidates.append(s)
                            existing_pairs.add((s[0], s[2]))

                next_slot = None
                for lookahead in range(idx + 1, len(candidates)):
                    if candidates[lookahead][0] not in _unavailable_models:
                        next_slot = candidates[lookahead]
                        break

                reason = "Limit / API-Fehler" if _is_transient_overload_error(exc) else (
                    "Modell nicht verfügbar" if _is_model_not_found_error(exc) else "Extraktionsfehler"
                )
                if next_slot:
                    next_label = f"{_short_model_label(next_slot[0])} (Key #{next_slot[1]})"
                    print(f"   [Fallback] {slot_label} ({reason}) -> wechsle auf {next_label}")
                    if on_model_switch:
                        on_model_switch(slot_label, next_label, reason)

                idx += 1

        if attempt_round < 2:
            time.sleep(8.0 * (attempt_round + 1))

    raise RuntimeError(
        f"Alle konfigurierten Modelle sind fehlgeschlagen. Letzter Fehler: {last_error}"
    ) from last_error


def run_ingestion(
    pdf_path: str,
    max_pages: int | None = None,
    pages_per_chunk: int = 5,
    progress_callback: Callable[[int, int, int, int, IngestionResult], None] | None = None,
    model_switch_callback: Callable[[str, str, str], None] | None = None,
) -> IngestionResult:
    """Verarbeitet eine PDF-Datei seitenweise per LLM-Agent (inkl. automatischem Modell-Fallback)."""
    load_dotenv(override=True)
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
