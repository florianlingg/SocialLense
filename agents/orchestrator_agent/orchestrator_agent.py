"""Zentraler Orchestrierungsagent: plant Anfragen per CrewAI-LLM und steuert Ingestion, Klassifizierung, Advisory und stille Compliance-Prüfung."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.advisory_agent.advisory_agent import (
    ID_PATTERN,
    STOPWORDS,
    TOKEN_PATTERN,
    AdvisoryAgent,
    AdvisoryAnswer,
    build_schema_summary,
)
from agents.analysis_agent.csv_io import DEFAULT_INPUT, DEFAULT_OUTPUT, PROJECT_ROOT
from agents.analysis_agent.providers import (
    CsvProviderPool,
    LLMProvider,
    completion_model,
    configured_clients,
    private_crew_storage,
)

# ---------------------------------------------------------------------------
# Richtlinien & Erkennungsmuster für den Orchestrierungsagenten
# ---------------------------------------------------------------------------
ADVISORY_COMPLIANCE_GUIDELINES = (
    "Prüfe strikt gegen `analytics` und `evidence`:\n"
    "1. Alle genannten Zahlen müssen exakt den Kennzahlen in `analytics` (inkl. `csv1_posts_by_year`, "
    "`csv2_snippets_by_year`, `csv1_duplicates` und `query_result` inkl. `duplicate_analysis`) entsprechen.\n"
    "2. WICHTIG: Behauptet die Antwort fälschlicherweise, dass eine Spalte, Jahreszahl, Duplikat-Auswertung "
    "oder Kennzahl (z. B. Datum/Jahr, inhaltsgleiche Posts/Duplikate, Plattform, User, Produkt, Modell) "
    "in den Daten fehlt oder nicht auswertbar ist, OBWOHL diese in `analytics` oder `csv1_columns`/`csv2_columns` "
    "vorhanden ist -> zwingend NEEDS_REVISION mit den korrekten Zahlen aus `analytics`!\n"
    "3. Alle zitierten IDs müssen in `evidence` existieren.\n"
    "4. Handlungsempfehlungen müssen interne Vorschläge ohne unzulässige Rendite-/Garantieversprechen sein.\n"
    "Wenn alle Kriterien erfüllt sind, gib APPROVED zurück."
)

ORCHESTRATOR_BACKSTORY = (
    "Du bist der zentrale Orchestrierungsagent von SocialLense. "
    "Du analysierst die Nutzerfrage gegen das exakte Spaltenschema von CSV 1 und CSV 2, "
    "erkennst die Absicht (Intent) sowie alle relevanten Spaltenfilter (z. B. Jahr, Monat, Plattform, "
    "Community, User, Beitragstyp, Produkt, Themencluster, Sentiment, Modell, Gruppierung) "
    "und erstellst einen strukturierten Arbeitsplan für den Advisory-Agenten. "
    "Du beantwortest die Frage NICHT selbst, sondern planst ausschließlich die Datenselektion."
)

ORCHESTRATOR_PLANNING_INSTRUCTIONS = """
Erstelle einen präzisen, strukturierten `ChatPlan` für die Nutzerfrage anhand des verfügbaren Schemas (`schema`).

REGELN:
1. Erkenne den passenden `intent`:
   - `conversation`: reine Begrüßung oder allgemeine Hilfe-Frage ohne Datenbezug (`target_agent="none"`).
   - `topic_summary`: Zusammenfassung/Einschätzung eines Themas inkl. Handlungsempfehlungen.
   - `faq`: Kundenfragen / FAQ-Antworten / Website-Optimierung.
   - `campaign`: Marketing-Kampagnenvorschläge / Verbesserungen aus Kundenkommentaren.
   - `recommendations`: Handlungsempfehlungen, Handlungsbefehle, Maßnahmen, Priorisierung.
   - `lookup`: konkrete Beitrags-/Snippet-IDs (`T001-P`, `C03566` usw.).
   - `comparison`: Vergleiche zwischen Produkten, Themen, Zeiträumen oder Plattformen.
   - `summary`: allgemeine Übersicht/Datenlage.
   - `analysis`: sonstige analytische Zähl-, Filter- oder Fachfragen (z. B. Beiträge pro Jahr, User, Plattform).
2. Extrahiere ALLE relevanten Spaltenfilter in `filters`:
   - `year`: 4-stellige Jahreszahl als Integer (z. B. `2016`), wenn nach einem Jahr gefragt wird.
   - `month`: Monatsnummer `1`–`12`, wenn nach einem Monat gefragt wird.
   - `platform`, `community`, `user`, `post_type` (`"Ausgangspost"` / `"Antwort"`), `product`, `theme_cluster`, `intent`, `nuance`, `analysis_model`, `keyword`.
   - `sentiment_group`: `"negative"`, `"neutral"` oder `"positive"`, wenn nach Stimmung gefiltert wird.
   - `group_by`: Spaltenname für Aufschlüsselungen (z. B. `"year"`, `"month"`, `"platform"`, `"community"`, `"user"`, `"post_type"`, `"product"`, `"theme_cluster"`, `"analysis_model"`).
   - `check_duplicates`: `true`, wenn nach Duplikaten, inhaltsgleichen/identischen/doppelten Posts, Kommentaren, Texten oder Copy-Paste gefragt wird (sonst `false`).
   - Lasse nicht gefragte Filterfelder auf `null`.
3. Setze `needs_recommendations=true` bei `recommendations`, `campaign`, `faq`, `topic_summary` oder wenn der Nutzer Maßnahmen/Verbesserungen/Handlungsbefehle anfordert.
"""

AUDIT_LOG_PATH = Path("data/compliance_audit.jsonl")

GREETING_RE = re.compile(
    r"^(?:hallo|hi|hey|servus|moin|guten\s+(?:tag|morgen|abend)|was\s+kannst\s+du|hilfe|help)[!?.,\s]*$",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(20[1-3]\d)\b")
RECOMMENDATION_RE = re.compile(
    r"(?:handlungs(?:empfehlung|befehl|vorschlag|bedarf)|empfehlung|maßnahm|massnahm|"
    r"verbesser|optimier|prioris|priorität|was\s+sollten\s+wir|was\s+tun|nächste\s+schritte|action)",
    re.IGNORECASE,
)
FAQ_RE = re.compile(r"(?:\bfaq\b|kundenfrag|häufig(?:e|ste)\s+frag|website\s+.*optimier)", re.IGNORECASE)
CAMPAIGN_RE = re.compile(r"(?:kampagn|marketing|werb|zielgruppe|botschaft)", re.IGNORECASE)
TOPIC_RE = re.compile(r"(?:themen[-\s]?analyse|einschätzung\s+des\s+themas|thema\s+zusammenfass)", re.IGNORECASE)
COMPARISON_RE = re.compile(
    r"(?:vergleich|unterschied|gegenüber|versus|\bvs\.?\b|besser\s+als|schlechter\s+als)",
    re.IGNORECASE,
)
DUPLICATE_RE = re.compile(
    r"(?:duplikat|doppelt|inhaltsgleich|identisch(?:e|en|er|es)?\s+(?:post|beitr|kommentar|text|inhalt|snippet)|"
    r"mehrfach(?:e|en|er)?\s+(?:post|beitr|kommentar|text|inhalt)|copy[-\s]?paste|"
    r"wiederhol(?:t|ung|ende)\s+(?:post|beitr|kommentar|text|inhalt))",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Strukturierte Planungs- & Ergebnismodelle
# ---------------------------------------------------------------------------
PlanIntent = Literal[
    "analysis",
    "topic_summary",
    "faq",
    "campaign",
    "comparison",
    "summary",
    "recommendations",
    "lookup",
    "conversation",
]


class QueryFilters(BaseModel):
    """Strukturierte Spaltenfilter für dynamische Abfragen über alle Spalten von CSV 1 und CSV 2."""

    model_config = ConfigDict(extra="forbid")

    year: int | None = None
    month: int | None = None
    platform: str | None = None
    community: str | None = None
    user: str | None = None
    post_type: str | None = None
    product: str | None = None
    theme_cluster: str | None = None
    sentiment_group: Literal["negative", "neutral", "positive"] | None = None
    intent: str | None = None
    nuance: str | None = None
    analysis_model: str | None = None
    keyword: str | None = None
    group_by: str | None = None
    check_duplicates: bool = False


class ChatPlan(BaseModel):
    """Strukturierter Aufgabenplan des Orchestrierungsagenten für den Chat-Flow."""

    model_config = ConfigDict(extra="forbid")

    intent: PlanIntent
    objectives: list[str] = Field(min_length=1)
    needs_recommendations: bool = False
    focus_terms: list[str] = Field(default_factory=list)
    mentioned_ids: list[str] = Field(default_factory=list)
    filters: QueryFilters = Field(default_factory=QueryFilters)
    target_agent: Literal["advisory_agent", "none"] = "advisory_agent"

    @field_validator("objectives", mode="before")
    @classmethod
    def _cap_objectives(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return ["Frage faktenbasiert beantworten"]
        cleaned = [str(x).strip() for x in v if str(x).strip()][:6]
        return cleaned or ["Frage faktenbasiert beantworten"]

    @field_validator("focus_terms", "mentioned_ids", mode="before")
    @classmethod
    def _cap_plan_lists(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        return list(dict.fromkeys(str(x).strip() for x in v if str(x).strip()))[:20]


@dataclass
class WorkflowStep:
    """Dokumentiert einen groben Schritt im Multi-Agenten-Ablauf."""

    agent: str
    status: str
    detail: str
    duration_ms: float = 0.0


@dataclass
class OrchestratedChatResponse:
    """Gesamtergebnis eines orchestrierten Chat-Durchlaufs."""

    plan: ChatPlan
    answer: AdvisoryAnswer
    analytics: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    compliance: dict[str, Any] | None = None
    workflow_steps: list[WorkflowStep] = field(default_factory=list)
    model_used: str = ""


# ---------------------------------------------------------------------------
# Zentraler Orchestrierungsagent (inkl. integriertem Chat-Flow)
# ---------------------------------------------------------------------------
class OrchestratorAgent:
    """
    Zentraler Koordinator für alle Fachagenten in SocialLense:
      1. Daten-Import (Ingestion Agent)
      2. Klassifizierung (Analysis Agent)
      3. Integrierter Chat- & Reporting-Flow (CrewAI-Planung -> Advisory Agent -> stilles Compliance-Gate)
    """

    def __init__(
        self,
        *,
        csv1_path: Path = DEFAULT_INPUT,
        csv2_path: Path = DEFAULT_OUTPUT,
        audit_log_path: Path = AUDIT_LOG_PATH,
    ):
        self.csv1_path = Path(csv1_path)
        self.csv2_path = Path(csv2_path)
        self.audit_log_path = Path(audit_log_path)

    # ------------------------------------------------------------------
    # 1. Ingestion-Orchestrierung (PDF -> CSV 1)
    # ------------------------------------------------------------------
    def orchestrate_ingestion(
        self,
        pdf_path: str,
        *,
        max_pages: int | None = None,
        pages_per_chunk: int = 5,
        progress_callback: Callable | None = None,
        model_switch_callback: Callable | None = None,
        run_compliance: bool = False,
    ) -> dict[str, Any]:
        """Steuert den Data-Ingestion-Agenten und protokolliert optional ein Hintergrund-Audit."""
        import agents.ingestion_agent.ingestion_agent as ingestion_module

        result = ingestion_module.run_ingestion(
            pdf_path,
            max_pages=max_pages,
            pages_per_chunk=pages_per_chunk,
            progress_callback=progress_callback,
            model_switch_callback=model_switch_callback,
        )

        compliance_summary = None
        if run_compliance:
            try:
                import agents.compliance_agent.compliance_agent as compliance_module

                decision = compliance_module.audit_csv1_sample(
                    csv1_path=self.csv1_path,
                    sample_size=20,
                    audit_log_path=self.audit_log_path,
                )
                compliance_summary = {"status": decision.status, "risk_level": decision.risk_level}
            except Exception:
                compliance_summary = None

        return {"ingestion": result, "compliance": compliance_summary}

    # ------------------------------------------------------------------
    # 2. Klassifizierungs-Orchestrierung (CSV 1 -> CSV 2)
    # ------------------------------------------------------------------
    def orchestrate_classification(
        self,
        *,
        limit: int | None = None,
        provider: str | None = None,
        progress: Callable[..., None] | None = None,
        run_compliance: bool = False,
    ) -> dict[str, Any]:
        """Steuert den Analyse- & Klassifizierungsagenten inkl. optionalem Hintergrund-Audit."""
        import agents.analysis_agent.analysis_agent as analysis_module

        result = analysis_module.run_incremental_analysis(
            input_path=self.csv1_path,
            output_path=self.csv2_path,
            limit=limit,
            provider=provider,
            progress=progress,
        )

        compliance_summary = None
        if run_compliance and result.get("total_snippets", 0) > 0:
            try:
                import agents.compliance_agent.compliance_agent as compliance_module

                decision = compliance_module.audit_csv2_sample(
                    csv1_path=self.csv1_path,
                    csv2_path=self.csv2_path,
                    sample_size=15,
                    audit_log_path=self.audit_log_path,
                )
                compliance_summary = {"status": decision.status, "risk_level": decision.risk_level}
            except Exception:
                compliance_summary = None

        return {"classification": result, "compliance": compliance_summary}

    # ------------------------------------------------------------------
    # 2b. Vollständige End-to-End-Pipeline: PDF -> CSV 1 -> CSV 2 -> Prüfung
    # ------------------------------------------------------------------
    def orchestrate_full_pipeline(
        self,
        pdf_paths: list[str],
        *,
        pages_per_chunk: int = 5,
        classify_limit: int | None = None,
        fallback_classify_limit: int = 20,
        provider: str | None = None,
        ingestion_progress_callback: Callable | None = None,
        model_switch_callback: Callable | None = None,
        classification_progress_callback: Callable[..., None] | None = None,
        step_callback: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """
        Orchestriert die gesamte Kette durchgängig aus einer Hand:
          1. Daten-Import (PDF -> CSV 1) über den Ingestion-Agenten
          2. Stille Compliance-Prüfung von CSV 1 (Gate zwischen CSV 1 und CSV 2)
          3. Klassifizierung (CSV 1 -> CSV 2) über den Analyse-Agenten
             (bevorzugt neu importierte Beiträge; sonst Fallback-Batch offener Beiträge)
          4. Stille Compliance-Prüfung von CSV 2 gegen CSV 1 im Hintergrund
        """
        import pandas as pd

        import agents.analysis_agent.analysis_agent as analysis_module
        import agents.ingestion_agent.ingestion_agent as ingestion_module

        steps: list[WorkflowStep] = []

        # Schritt 0: Orchestrierung initialisieren & bisherigen Bestand von CSV 1 sichern
        t_orch = perf_counter()
        if step_callback:
            step_callback("Orchestrierung startet Vollprozess (PDF → CSV 1 → Prüfung → CSV 2 → Prüfung)...")

        before_ids: set[str] = set()
        if self.csv1_path.exists():
            try:
                prev_df = ingestion_module._prepare_dataframe(
                    pd.read_csv(self.csv1_path, dtype=str).fillna("")
                )
                before_ids = set(prev_df["post_id"].str.strip()) - {""}
            except Exception:
                before_ids = set()

        steps.append(
            WorkflowStep(
                agent="Orchestrierung",
                status="completed",
                detail=f"{len(pdf_paths)} PDF(s) eingeplant",
                duration_ms=(perf_counter() - t_orch) * 1000,
            )
        )

        # Schritt 1: Daten-Import (PDF -> CSV 1)
        t_ing = perf_counter()
        agg_added = 0
        agg_updated = 0
        agg_skipped = 0
        agg_existing_cleaned = 0
        final_total = len(before_ids)
        processed_files: list[str] = []

        for idx, pdf_path in enumerate(pdf_paths, start=1):
            pdf_name = Path(pdf_path).name
            if step_callback:
                step_callback(f"Schritt 1/4 · Daten-Import ({idx}/{len(pdf_paths)}): {pdf_name} → CSV 1...")

            def _file_progress(chunk_idx, total_chunks, page_from, page_to, chunk_res, _name=pdf_name):
                if ingestion_progress_callback is not None:
                    ingestion_progress_callback(_name, chunk_idx, total_chunks, page_from, page_to, chunk_res)

            def _file_switch(old_model, new_model, reason, _name=pdf_name):
                if model_switch_callback is not None:
                    model_switch_callback(_name, old_model, new_model, reason)

            ing_res = ingestion_module.run_ingestion(
                pdf_path,
                max_pages=None,
                pages_per_chunk=pages_per_chunk,
                progress_callback=_file_progress,
                model_switch_callback=_file_switch,
            )
            agg_added += ing_res["added"]
            agg_updated += ing_res["updated"]
            agg_skipped += ing_res["skipped_duplicates"]
            agg_existing_cleaned += ing_res.get("existing_cleaned", 0)
            final_total = ing_res["total_rows"]
            processed_files.append(pdf_name)

        after_ids: set[str] = set()
        if self.csv1_path.exists():
            try:
                after_df = ingestion_module._prepare_dataframe(
                    pd.read_csv(self.csv1_path, dtype=str).fillna("")
                )
                after_ids = set(after_df["post_id"].str.strip()) - {""}
            except Exception:
                after_ids = set()
        new_post_ids = after_ids - before_ids

        steps.append(
            WorkflowStep(
                agent="Daten-Import",
                status="completed",
                detail=f"+{agg_added} neu · {agg_skipped} Duplikate",
                duration_ms=(perf_counter() - t_ing) * 1000,
            )
        )

        # Schritt 2: Stille Compliance-Prüfung zwischen CSV 1 und CSV 2
        t_comp1 = perf_counter()
        if step_callback:
            step_callback("Schritt 2/4 · Prüfung von CSV 1 vor der Klassifizierung...")

        compliance_summary: dict[str, Any] = {"csv1_status": "SKIPPED", "csv2_status": "SKIPPED"}
        try:
            import agents.compliance_agent.compliance_agent as compliance_module

            if self.csv1_path.exists():
                dec1 = compliance_module.audit_csv1_sample(
                    csv1_path=self.csv1_path,
                    sample_size=20,
                    audit_log_path=self.audit_log_path,
                )
                compliance_summary["csv1_status"] = dec1.status
                compliance_summary["csv1_risk"] = dec1.risk_level
                if dec1.status == "REJECTED":
                    raise RuntimeError(
                        "Prozess nach Prüfung von CSV 1 gestoppt (schwerwiegender Qualitäts-/Datenschutzverstoß)."
                    )
        except RuntimeError:
            raise
        except Exception:
            compliance_summary["csv1_error"] = "background_audit_skipped"

        steps.append(
            WorkflowStep(
                agent="Prüfung CSV 1",
                status="completed",
                detail="geprüft",
                duration_ms=(perf_counter() - t_comp1) * 1000,
            )
        )

        # Schritt 3: Klassifizierung (CSV 1 -> CSV 2)
        t_cls = perf_counter()
        if new_post_ids:
            if step_callback:
                step_callback(
                    f"Schritt 3/4 · Klassifizierung: {len(new_post_ids):,} neue Beiträge → CSV 2..."
                )
            cls_result = analysis_module.run_incremental_analysis(
                input_path=self.csv1_path,
                output_path=self.csv2_path,
                limit=classify_limit,
                provider=provider,
                only_post_ids=new_post_ids,
                progress=classification_progress_callback,
            )
        else:
            if step_callback:
                step_callback(
                    f"Schritt 3/4 · Klassifizierung: nächste offene Beiträge (max. {fallback_classify_limit}) → CSV 2..."
                )
            cls_result = analysis_module.run_incremental_analysis(
                input_path=self.csv1_path,
                output_path=self.csv2_path,
                limit=classify_limit or fallback_classify_limit,
                provider=provider,
                progress=classification_progress_callback,
            )

        steps.append(
            WorkflowStep(
                agent="Klassifizierung",
                status="completed",
                detail=f"{cls_result['processed_posts']} Beiträge · +{cls_result['new_snippets']} Snippets",
                duration_ms=(perf_counter() - t_cls) * 1000,
            )
        )

        # Schritt 4: Stille Compliance-Prüfung von CSV 2 im Hintergrund
        t_comp2 = perf_counter()
        if step_callback:
            step_callback("Schritt 4/4 · Abschließende Prüfung von CSV 2 im Hintergrund...")

        try:
            import agents.compliance_agent.compliance_agent as compliance_module

            if self.csv2_path.exists() and cls_result.get("total_snippets", 0) > 0:
                dec2 = compliance_module.audit_csv2_sample(
                    csv1_path=self.csv1_path,
                    csv2_path=self.csv2_path,
                    sample_size=15,
                    audit_log_path=self.audit_log_path,
                )
                compliance_summary["csv2_status"] = dec2.status
                compliance_summary["csv2_risk"] = dec2.risk_level
        except Exception:
            compliance_summary["csv2_error"] = "background_audit_skipped"

        steps.append(
            WorkflowStep(
                agent="Prüfung CSV 2",
                status="completed",
                detail="geprüft",
                duration_ms=(perf_counter() - t_comp2) * 1000,
            )
        )

        return {
            "ingestion": {
                "files": processed_files,
                "added": agg_added,
                "updated": agg_updated,
                "skipped_duplicates": agg_skipped,
                "existing_cleaned": agg_existing_cleaned,
                "total_rows": final_total,
                "new_post_ids_count": len(new_post_ids),
            },
            "classification": cls_result,
            "compliance": compliance_summary,
            "workflow_steps": steps,
        }

    # ------------------------------------------------------------------
    # 3. Integrierter Chat-Flow: Regelbasierter Fallback + CrewAI-Planer
    # ------------------------------------------------------------------
    def _fallback_plan(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        *,
        topic_filter: str | None = None,
    ) -> ChatPlan:
        """Deterministischer Planungs-Fallback (auch Basis für Offline-Tests & Sicherheitsnetz)."""
        q = question.strip()
        if GREETING_RE.match(q):
            return ChatPlan(
                intent="conversation",
                objectives=["Nutzer begrüßen und verfügbare KI-Funktionen kurz nennen"],
                needs_recommendations=False,
                target_agent="none",
            )

        mentioned_ids = list(dict.fromkeys(m.upper() for m in ID_PATTERN.findall(q)))
        year_match = YEAR_RE.search(q)
        detected_year = int(year_match.group(1)) if year_match else None
        wants_duplicates = bool(DUPLICATE_RE.search(q))

        needs_recs = bool(RECOMMENDATION_RE.search(q))
        is_faq = bool(FAQ_RE.search(q))
        is_campaign = bool(CAMPAIGN_RE.search(q))
        is_topic_summary = bool(TOPIC_RE.search(q)) or bool(topic_filter and not is_faq and not is_campaign and not needs_recs)
        is_comparison = bool(COMPARISON_RE.search(q))
        is_summary = any(w in q.casefold() for w in ("zusammenfass", "überblick", "übersicht", "datenlage", "status"))

        if is_campaign:
            intent: PlanIntent = "campaign"
            needs_recs = True
            objectives = ["Marketing-Kampagnenvorschläge und Produktverbesserungen aus Kundenkommentaren ableiten"]
        elif is_faq:
            intent = "faq"
            needs_recs = True
            objectives = ["Häufigste Kundenfragen beantworten und Website-Optimierungen vorschlagen"]
        elif is_topic_summary:
            intent = "topic_summary"
            needs_recs = True
            objectives = [f"Thema '{topic_filter or 'Alle Themen'}' zusammenfassen und Handlungsempfehlungen ableiten"]
        elif needs_recs:
            intent = "recommendations"
            objectives = ["Kritikpunkte identifizieren und priorisierte Handlungsempfehlungen erstellen"]
        elif mentioned_ids and len(q) < 140:
            intent = "lookup"
            objectives = [f"Beiträge ({', '.join(mentioned_ids[:4])}) im Original-Thread-Kontext einschätzen"]
        elif is_comparison:
            intent = "comparison"
            objectives = ["Themen, Produkte, Zeiträume oder Plattformen vergleichen"]
        elif is_summary:
            intent = "summary"
            objectives = ["Datenlage aus CSV 1 und CSV 2 kompakt zusammenfassen"]
        else:
            intent = "analysis"
            objectives = ["Frage faktenbasiert anhand aller Spalten von CSV 1 und CSV 2 beantworten"]

        focus_terms = [
            t.casefold()
            for t in TOKEN_PATTERN.findall(q)
            if t.casefold() not in STOPWORDS
        ]
        if len(focus_terms) < 2 and history:
            for msg in reversed(history[-4:]):
                if msg.get("role") == "user":
                    focus_terms.extend(
                        t.casefold()
                        for t in TOKEN_PATTERN.findall(msg.get("content", ""))
                        if t.casefold() not in STOPWORDS
                    )
                    break

        return ChatPlan(
            intent=intent,
            objectives=objectives,
            needs_recommendations=needs_recs,
            focus_terms=list(dict.fromkeys(focus_terms))[:12],
            mentioned_ids=mentioned_ids[:12],
            filters=QueryFilters(
                year=detected_year,
                theme_cluster=topic_filter or None,
                check_duplicates=wants_duplicates,
            ),
            target_agent="advisory_agent",
        )

    def _run_planner_crew(
        self,
        payload: dict[str, Any],
        client: LLMProvider,
    ) -> ChatPlan:
        """Führt den CrewAI-Planungsagenten zur Spalten- und Filtererkennung aus."""
        os.environ["OTEL_SDK_DISABLED"] = "true"
        os.environ["CREWAI_TRACING_ENABLED"] = "false"
        with private_crew_storage():
            from crewai import Agent, Crew, CrewOutput, Process, Task

            agent = Agent(
                role="Orchestrierungsagent für SocialLense",
                goal="Analysiere Nutzeranfragen gegen das CSV-1/CSV-2-Schema und erstelle einen präzisen Abfrage- & Arbeitsplan.",
                backstory=ORCHESTRATOR_BACKSTORY,
                llm=completion_model(client),
                allow_delegation=False,
                allow_code_execution=False,
                tools=[],
                max_iter=1,
                max_retry_limit=0,
                respect_context_window=False,
                verbose=False,
            )
            task = Task(
                description=ORCHESTRATOR_PLANNING_INSTRUCTIONS + "\nDATA (JSON): {plan_data}",
                expected_output="Ein JSON-Objekt nach diesem Schema: {output_schema}",
                agent=agent,
                output_pydantic=ChatPlan,
            )
            crew = Crew(
                agents=[agent],
                tasks=[task],
                process=Process.sequential,
                memory=False,
                verbose=False,
                cache=False,
                tracing=False,
                stream=False,
            )
            result = crew.kickoff(
                inputs={
                    "plan_data": json.dumps(payload, ensure_ascii=False),
                    "output_schema": json.dumps(ChatPlan.model_json_schema(), ensure_ascii=False),
                }
            )
        output = result.pydantic if isinstance(result, CrewOutput) else None
        if not isinstance(output, ChatPlan):
            raise RuntimeError("Orchestrierungsagent lieferte keinen gültigen ChatPlan.")
        return output

    def plan_question(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        *,
        topic_filter: str | None = None,
        provider: str | None = None,
        use_llm: bool = False,
    ) -> ChatPlan:
        """Plant die Anfrage (im Live-Betrieb über echten CrewAI-Planer mit Spaltenschema, sonst deterministisch)."""
        base_plan = self._fallback_plan(question, history=history, topic_filter=topic_filter)
        if not use_llm or base_plan.target_agent == "none":
            return base_plan

        load_dotenv(PROJECT_ROOT / ".env", override=True)
        try:
            schema = build_schema_summary(self.csv1_path, self.csv2_path)
            payload = {
                "question": question,
                "active_topic_filter": topic_filter or "",
                "history": (history or [])[-4:],
                "schema": schema,
            }
            clients = configured_clients(provider)
            pool = CsvProviderPool(clients)
            llm_plan: ChatPlan = pool.classify(lambda client: self._run_planner_crew(payload, client))

            # Sicherheitsnetz: explizit genannte Jahre, Duplikat-Prüfung, IDs oder aktiven Thema-Filter stets erhalten
            filters = llm_plan.filters
            if filters.year is None and base_plan.filters.year is not None:
                filters = filters.model_copy(update={"year": base_plan.filters.year})
            if not filters.check_duplicates and base_plan.filters.check_duplicates:
                filters = filters.model_copy(update={"check_duplicates": True})
            if not filters.theme_cluster and topic_filter:
                filters = filters.model_copy(update={"theme_cluster": topic_filter})
            merged_ids = list(dict.fromkeys([*llm_plan.mentioned_ids, *base_plan.mentioned_ids]))[:12]
            return llm_plan.model_copy(update={"filters": filters, "mentioned_ids": merged_ids})
        except Exception:
            return base_plan

    # ------------------------------------------------------------------
    # 4. Integrierter Chat-Flow: CrewAI-Orchestrierung -> Advisory -> Stilles Gate
    # ------------------------------------------------------------------
    def orchestrate_chat(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        provider: str | None = None,
        topic_filter: str | None = None,
        run_compliance: bool = True,
        status_callback: Callable[[str], None] | None = None,
    ) -> OrchestratedChatResponse:
        """
        Führt den vollständigen Chat-Flow zentral im Orchestrierungsagenten aus:
          1. Orchestrierung (echter CrewAI-Planer erkennt Intent & alle CSV-Spaltenfilter).
          2. Advisory-Agent liest CSV 1 & CSV 2, filtert spaltenbasiert und erstellt Antwort/Maßnahmen.
          3. Compliance-Agent prüft still im Hintergrund Fakten, Spaltenverfügbarkeit & Richtlinien.
        """
        steps: list[WorkflowStep] = []

        # Schritt 1: Echte CrewAI-Planung & Spaltenfilter-Erkennung
        t0 = perf_counter()
        if status_callback:
            status_callback("Orchestrierung analysiert Anfrage & CSV-Spalten...")
        plan = self.plan_question(
            question,
            history=history,
            topic_filter=topic_filter,
            provider=provider,
            use_llm=True,
        )
        steps.append(
            WorkflowStep(
                agent="Orchestrierung",
                status="completed",
                detail=plan.intent,
                duration_ms=(perf_counter() - t0) * 1000,
            )
        )

        # Begrüßungen direkt beantworten
        if plan.target_agent == "none":
            greeting_answer = AdvisoryAnswer(
                answer=(
                    "Hallo! Du kannst mir Fragen zu allen Spalten von CSV 1 und CSV 2 stellen "
                    "(z. B. nach Jahren, Plattformen, Nutzern, Themen oder Produkten) oder direkt eine "
                    "Themen-Analyse, FAQ-Antworten, Marketing-Kampagnenvorschläge sowie "
                    "Handlungsempfehlungen anfordern – inklusive PDF- und PowerPoint-Export."
                ),
                key_findings=[],
                recommendations=[],
                cited_ids=[],
                data_scope_note="",
            )
            return OrchestratedChatResponse(
                plan=plan,
                answer=greeting_answer,
                workflow_steps=steps,
                model_used="local",
            )

        # Schritt 2: Advisory-Agent führt spaltenbasierte Auswertung auf CSV 1 & CSV 2 aus
        t1 = perf_counter()
        if status_callback:
            status_callback("Advisory-Agent wertet CSV 1 & CSV 2 aus...")
        advisory = AdvisoryAgent(provider=provider)
        draft, analytics, evidence, used_model = advisory.answer(
            question,
            plan=plan.model_dump(mode="json"),
            history=history,
            csv1_path=self.csv1_path,
            csv2_path=self.csv2_path,
            topic_filter=topic_filter,
        )
        steps.append(
            WorkflowStep(
                agent="Advisory",
                status="completed",
                detail=used_model,
                duration_ms=(perf_counter() - t1) * 1000,
            )
        )

        # Schritt 3: Stilles Compliance-Gate im Hintergrund (unsichtbar im UI, inkl. Fakten-/Spaltencheck)
        compliance_info: dict[str, Any] | None = None
        final_answer = draft

        if run_compliance:
            t2 = perf_counter()
            if status_callback:
                status_callback("Ergebnis wird geprüft...")
            try:
                import agents.compliance_agent.compliance_agent as compliance_module

                source_payload = json.dumps(
                    {"analytics": analytics, "evidence": evidence[:12]},
                    ensure_ascii=False,
                )

                decision = compliance_module.run_compliance_review(
                    compliance_task=compliance_module.advisory_review_task,
                    source_data=source_payload,
                    agent_output=final_answer.model_dump_json(),
                    guidelines=ADVISORY_COMPLIANCE_GUIDELINES,
                    stage="advisory_chat",
                    audit_log_path=self.audit_log_path,
                )

                # Bei Korrekturbedarf (z. B. übersehene Spalte/Jahreszahl): stille Nachbesserung
                if decision.status == "NEEDS_REVISION" and decision.suggested_fix:
                    if status_callback:
                        status_callback("Antwort wird verfeinert...")
                    final_answer, _, _, used_model = advisory.answer(
                        question,
                        plan=plan.model_dump(mode="json"),
                        history=history,
                        csv1_path=self.csv1_path,
                        csv2_path=self.csv2_path,
                        topic_filter=topic_filter,
                        review_feedback=decision.suggested_fix,
                        precomputed_analytics=analytics,
                        precomputed_evidence=evidence,
                    )
                    decision = compliance_module.run_compliance_review(
                        compliance_task=compliance_module.advisory_review_task,
                        source_data=source_payload,
                        agent_output=final_answer.model_dump_json(),
                        guidelines=ADVISORY_COMPLIANCE_GUIDELINES,
                        stage="advisory_chat_revised",
                        audit_log_path=self.audit_log_path,
                    )

                compliance_info = {"status": decision.status, "risk_level": decision.risk_level}
                steps.append(
                    WorkflowStep(
                        agent="Freigabe",
                        status="completed",
                        detail="geprüft",
                        duration_ms=(perf_counter() - t2) * 1000,
                    )
                )
            except Exception:
                compliance_info = None

        return OrchestratedChatResponse(
            plan=plan,
            answer=final_answer,
            analytics=analytics,
            evidence=evidence,
            compliance=compliance_info,
            workflow_steps=steps,
            model_used=used_model,
        )
