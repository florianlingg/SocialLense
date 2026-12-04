from __future__ import annotations

import html
import importlib
import inspect
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

import agents.advisory_agent.advisory_agent as advisory_module
import agents.advisory_agent.pptx_builder as pptx_builder_module
import agents.analysis_agent.analysis_agent as analysis_module
import agents.analysis_agent.csv_io as analysis_csv_io
import agents.analysis_agent.providers as analysis_providers
import agents.ingestion_agent.ingestion_agent as ingestion_module
import agents.orchestrator_agent.orchestrator_agent as orchestrator_module

# Bei laufendem Streamlit-Server Änderungen an Agenten-Modulen automatisch nachladen
_INGESTION_MTIME = os.path.getmtime(ingestion_module.__file__)
if st.session_state.get("_ingestion_module_mtime") != _INGESTION_MTIME:
    ingestion_module = importlib.reload(ingestion_module)
    st.session_state["_ingestion_module_mtime"] = _INGESTION_MTIME

_ANALYSIS_MTIME = (
    os.path.getmtime(analysis_module.__file__),
    os.path.getmtime(analysis_csv_io.__file__),
    os.path.getmtime(analysis_providers.__file__),
)
if st.session_state.get("_analysis_module_mtime") != _ANALYSIS_MTIME:
    analysis_csv_io = importlib.reload(analysis_csv_io)
    analysis_providers = importlib.reload(analysis_providers)
    analysis_module = importlib.reload(analysis_module)
    st.session_state["_analysis_module_mtime"] = _ANALYSIS_MTIME

_ORCH_MTIME = (
    os.path.getmtime(pptx_builder_module.__file__),
    os.path.getmtime(advisory_module.__file__),
    os.path.getmtime(orchestrator_module.__file__),
)
if st.session_state.get("_orchestrator_module_mtime") != _ORCH_MTIME:
    pptx_builder_module = importlib.reload(pptx_builder_module)
    advisory_module = importlib.reload(advisory_module)
    orchestrator_module = importlib.reload(orchestrator_module)
    st.session_state["_orchestrator_module_mtime"] = _ORCH_MTIME

CSV_COLUMNS = ingestion_module.CSV_COLUMNS
CSV_PATH = ingestion_module.CSV_PATH
UPLOADS_DIR = ingestion_module.UPLOADS_DIR
ensure_data_migration = ingestion_module.ensure_data_migration

CSV2_PATH = analysis_csv_io.DEFAULT_OUTPUT
CSV2_FIELDS = analysis_csv_io.CSV2_FIELDS

# ---------------------------------------------------------------------------
# Initialisierung & automatische Migration beim Start
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SocAIlLens",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_data_migration()

DEFAULT_PAGES_PER_CHUNK = 5

# ---------------------------------------------------------------------------
# Animierter Tag/Nacht-Toggle-Switch (Streamlit Components v2)
# ---------------------------------------------------------------------------
THEME_TOGGLE_HTML = """
<div class="sl-theme-wrapper">
  <div class="sl-theme-meta">
    <span class="sl-theme-title" id="sl-theme-title">Tagmodus</span>
    <span class="sl-theme-sub" id="sl-theme-sub">Helles Design</span>
  </div>
  <button
    type="button"
    class="sl-switch"
    id="sl-theme-switch"
    role="switch"
    aria-checked="false"
    aria-label="Zwischen Tag- und Nachtmodus umschalten"
    title="Tag- / Nachtmodus umschalten"
  >
    <span class="sl-track">
      <!-- Sterne für Nachtmodus -->
      <span class="sl-stars" aria-hidden="true">
        <svg class="sl-star sl-star-1" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 2l2.2 6.8L21 11l-6.8 2.2L12 20l-2.2-6.8L3 11l6.8-2.2z"/>
        </svg>
        <svg class="sl-star sl-star-2" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 2l2.2 6.8L21 11l-6.8 2.2L12 20l-2.2-6.8L3 11l6.8-2.2z"/>
        </svg>
        <span class="sl-star-dot sl-dot-1"></span>
        <span class="sl-star-dot sl-dot-2"></span>
      </span>

      <!-- Wolken für Tagmodus -->
      <span class="sl-clouds" aria-hidden="true">
        <span class="sl-cloud sl-cloud-1"></span>
        <span class="sl-cloud sl-cloud-2"></span>
      </span>

      <!-- Gleitender Sonne/Mond-Regler -->
      <span class="sl-thumb">
        <span class="sl-sun-rays" aria-hidden="true"></span>
        <span class="sl-orb">
          <span class="sl-crater sl-crater-1"></span>
          <span class="sl-crater sl-crater-2"></span>
          <span class="sl-crater sl-crater-3"></span>
        </span>
      </span>
    </span>
  </button>
</div>
"""

THEME_TOGGLE_CSS = """
:host {
  display: block;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
}

.sl-theme-wrapper {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 12px 14px;
  border-radius: 14px;
  background: var(--sl-toggle-card-bg, rgba(255, 255, 255, 0.78));
  border: 1px solid var(--sl-toggle-card-border, rgba(15, 23, 42, 0.08));
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
  transition: background 0.45s cubic-bezier(0.4, 0, 0.2, 1),
              border-color 0.45s cubic-bezier(0.4, 0, 0.2, 1),
              box-shadow 0.45s cubic-bezier(0.4, 0, 0.2, 1);
}

.sl-theme-wrapper.is-dark {
  background: rgba(30, 41, 59, 0.82);
  border-color: rgba(148, 163, 184, 0.18);
  box-shadow: 0 4px 16px rgba(2, 6, 23, 0.35);
}

.sl-theme-meta {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.sl-theme-title {
  font-size: 0.88rem;
  font-weight: 600;
  color: #0f172a;
  letter-spacing: -0.01em;
  transition: color 0.35s ease;
}

.sl-theme-wrapper.is-dark .sl-theme-title {
  color: #f8fafc;
}

.sl-theme-sub {
  font-size: 0.74rem;
  color: #64748b;
  transition: color 0.35s ease;
}

.sl-theme-wrapper.is-dark .sl-theme-sub {
  color: #94a3b8;
}

.sl-switch {
  position: relative;
  width: 78px;
  height: 38px;
  padding: 0;
  border: none;
  background: transparent;
  cursor: pointer;
  flex-shrink: 0;
  outline: none;
  border-radius: 999px;
}

.sl-switch:focus-visible .sl-track {
  box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.45), inset 0 2px 6px rgba(15, 23, 42, 0.22);
}

.sl-track {
  position: relative;
  display: block;
  width: 100%;
  height: 100%;
  border-radius: 999px;
  overflow: hidden;
  background: linear-gradient(135deg, #38bdf8 0%, #60a5fa 55%, #93c5fd 100%);
  box-shadow: inset 0 2px 6px rgba(15, 23, 42, 0.18), 0 1px 2px rgba(255, 255, 255, 0.5);
  transition: background 0.55s cubic-bezier(0.4, 0, 0.2, 1),
              box-shadow 0.45s ease;
}

.sl-switch.is-dark .sl-track {
  background: linear-gradient(135deg, #0b1120 0%, #1e293b 52%, #312e81 100%);
  box-shadow: inset 0 2px 8px rgba(0, 0, 0, 0.55), 0 0 14px rgba(99, 102, 241, 0.28);
}

/* --- Wolken (Tag) --- */
.sl-clouds {
  position: absolute;
  inset: 0;
  pointer-events: none;
  transition: opacity 0.4s ease, transform 0.55s cubic-bezier(0.4, 0, 0.2, 1);
  opacity: 1;
  transform: translateY(0);
}

.sl-switch.is-dark .sl-clouds {
  opacity: 0;
  transform: translateY(14px);
}

.sl-cloud {
  position: absolute;
  background: rgba(255, 255, 255, 0.9);
  border-radius: 999px;
  filter: drop-shadow(0 1px 2px rgba(15, 23, 42, 0.1));
}

.sl-cloud-1 {
  width: 22px;
  height: 8px;
  right: 10px;
  bottom: 9px;
}

.sl-cloud-1::before {
  content: "";
  position: absolute;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.95);
  top: -5px;
  left: 4px;
}

.sl-cloud-2 {
  width: 14px;
  height: 5px;
  right: 22px;
  top: 9px;
  opacity: 0.75;
}

/* --- Sterne (Nacht) --- */
.sl-stars {
  position: absolute;
  inset: 0;
  pointer-events: none;
  opacity: 0;
  transform: translateY(-10px) scale(0.85);
  transition: opacity 0.45s ease 0.08s, transform 0.55s cubic-bezier(0.34, 1.4, 0.64, 1);
}

.sl-switch.is-dark .sl-stars {
  opacity: 1;
  transform: translateY(0) scale(1);
}

.sl-star {
  position: absolute;
  color: #fef08a;
  filter: drop-shadow(0 0 3px rgba(254, 240, 138, 0.85));
}

.sl-star-1 {
  width: 10px;
  height: 10px;
  left: 11px;
  top: 8px;
  animation: sl-twinkle 2.8s ease-in-out infinite;
}

.sl-star-2 {
  width: 7px;
  height: 7px;
  left: 25px;
  bottom: 9px;
  animation: sl-twinkle 2.2s ease-in-out infinite 0.7s;
}

.sl-star-dot {
  position: absolute;
  width: 2.5px;
  height: 2.5px;
  border-radius: 50%;
  background: #e0e7ff;
  box-shadow: 0 0 4px #c7d2fe;
}

.sl-dot-1 {
  left: 22px;
  top: 10px;
}

.sl-dot-2 {
  left: 12px;
  bottom: 11px;
}

@keyframes sl-twinkle {
  0%, 100% { opacity: 0.95; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.76); }
}

/* --- Sonne / Mond Orb --- */
.sl-thumb {
  position: absolute;
  top: 4px;
  left: 4px;
  width: 30px;
  height: 30px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  transform: translateX(0) rotate(0deg);
  transition: transform 0.58s cubic-bezier(0.34, 1.45, 0.64, 1);
}

.sl-switch.is-dark .sl-thumb {
  transform: translateX(40px) rotate(360deg);
}

.sl-sun-rays {
  position: absolute;
  inset: -4px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(253, 224, 71, 0.45) 0%, rgba(251, 191, 36, 0) 72%);
  opacity: 1;
  transform: scale(1);
  transition: opacity 0.35s ease, transform 0.45s ease;
}

.sl-switch.is-dark .sl-sun-rays {
  opacity: 0;
  transform: scale(0.5);
}

.sl-orb {
  position: relative;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: radial-gradient(circle at 32% 32%, #fef08a 0%, #fbbf24 55%, #f59e0b 100%);
  box-shadow: 0 0 12px rgba(251, 191, 36, 0.7), inset -2px -2px 4px rgba(217, 119, 6, 0.35);
  transition: background 0.5s ease, box-shadow 0.5s ease;
  overflow: hidden;
}

.sl-switch.is-dark .sl-orb {
  background: radial-gradient(circle at 35% 30%, #f8fafc 0%, #e2e8f0 58%, #cbd5e1 100%);
  box-shadow: 0 0 12px rgba(226, 232, 240, 0.65), inset -3px -2px 5px rgba(71, 85, 105, 0.35);
}

/* Mondkrater (nur im Nachtmodus sichtbar) */
.sl-crater {
  position: absolute;
  border-radius: 50%;
  background: rgba(148, 163, 184, 0.52);
  box-shadow: inset 0 1px 1.5px rgba(71, 85, 105, 0.35);
  opacity: 0;
  transform: scale(0.4);
  transition: opacity 0.38s ease 0.12s, transform 0.45s ease 0.1s;
}

.sl-switch.is-dark .sl-crater {
  opacity: 1;
  transform: scale(1);
}

.sl-crater-1 {
  width: 7px;
  height: 7px;
  top: 6px;
  left: 7px;
}

.sl-crater-2 {
  width: 5px;
  height: 5px;
  bottom: 7px;
  right: 6px;
}

.sl-crater-3 {
  width: 3.5px;
  height: 3.5px;
  top: 14px;
  left: 14px;
}

.sl-switch:hover .sl-orb {
  filter: brightness(1.06);
}
"""

THEME_TOGGLE_JS = """
export default function(component) {
  const { parentElement } = component;
  const STORAGE_KEY = "sociallens-theme";

  const wrapper = parentElement.querySelector(".sl-theme-wrapper");
  const btn = parentElement.querySelector("#sl-theme-switch");
  const titleEl = parentElement.querySelector("#sl-theme-title");
  const subEl = parentElement.querySelector("#sl-theme-sub");

  if (!wrapper || !btn) return;

  function applyTheme(theme) {
    const isDark = theme === "dark";
    document.documentElement.setAttribute("data-sociallens-theme", isDark ? "dark" : "light");
    btn.classList.toggle("is-dark", isDark);
    wrapper.classList.toggle("is-dark", isDark);
    btn.setAttribute("aria-checked", isDark ? "true" : "false");
    if (titleEl) titleEl.textContent = isDark ? "Nachtmodus" : "Tagmodus";
    if (subEl) subEl.textContent = isDark ? "Dunkles Design" : "Helles Design";
    try {
      window.localStorage.setItem(STORAGE_KEY, isDark ? "dark" : "light");
    } catch (_) {}
  }

  let initialTheme = "light";
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "dark" || saved === "light") {
      initialTheme = saved;
    } else if (document.documentElement.getAttribute("data-sociallens-theme") === "dark") {
      initialTheme = "dark";
    }
  } catch (_) {}

  applyTheme(initialTheme);

  btn.onclick = () => {
    const current = document.documentElement.getAttribute("data-sociallens-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  };
}
"""

theme_toggle_component = st.components.v2.component(
    "sociallens_theme_toggle",
    html=THEME_TOGGLE_HTML,
    css=THEME_TOGGLE_CSS,
    js=THEME_TOGGLE_JS,
)


# ---------------------------------------------------------------------------
# Wortmarke: Soc + grünes gestapeltes A/I (SVG) + lLens (exakt nach Logo-Vorlage)
# ---------------------------------------------------------------------------
def brand_wordmark_html(variant: str = "hero") -> str:
    cls = "sl-wordmark sl-wordmark--hero" if variant == "hero" else "sl-wordmark sl-wordmark--sidebar"
    ai_svg = (
        '<svg class="sl-wm-ai-svg" viewBox="0 0 46 64" fill="none" aria-hidden="true">'
        '<path fill="currentColor" fill-rule="evenodd" clip-rule="evenodd" '
        'd="M17.5 2H28.5L44 30H34.2L31.2 24H14.8L11.8 30H2L17.5 2ZM23 10.2L17.6 19.2H28.4L23 10.2Z"/>'
        '<path fill="currentColor" '
        'd="M8 34.5H38V41H28.6V55.5H38V62H8V55.5H17.4V41H8V34.5Z"/>'
        "</svg>"
    )
    return (
        f'<span class="{cls}" aria-label="SocAIlLens">'
        f'<span class="sl-wm-text">Soc</span>'
        f"{ai_svg}"
        f'<span class="sl-wm-text">lLens</span>'
        f"</span>"
    )


# ---------------------------------------------------------------------------
# Globales Theme-CSS (Light & Dark Mode mit weichen Übergängen)
# ---------------------------------------------------------------------------
def inject_theme_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --sl-bg: #f4f7fb;
            --sl-bg-gradient: radial-gradient(circle at top right, rgba(0, 102, 204, 0.07), transparent 46%),
                              radial-gradient(circle at bottom left, rgba(0, 55, 129, 0.05), transparent 42%);
            --sl-sidebar-bg: #ffffff;
            --sl-sidebar-border: #e2e8f0;
            --sl-card-bg: #ffffff;
            --sl-card-subtle: #f8fafc;
            --sl-card-border: #e2e8f0;
            --sl-card-shadow: 0 4px 20px rgba(15, 23, 42, 0.05);
            --sl-text: #0f172a;
            --sl-text-muted: #475569;
            --sl-text-soft: #64748b;
            --sl-accent: #0052cc;
            --sl-accent-bright: #2563eb;
            --sl-accent-soft: rgba(37, 99, 235, 0.08);
            --sl-brand-navy: #081e4c;
            --sl-brand-green: #00d084;
            --sl-ai-pill-bg: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
            --sl-ai-pill-shadow: 0 3px 10px rgba(37, 99, 235, 0.28);
            --sl-status-header-bg: #eef2f7;
            --sl-progress-track: #e2e8f0;
            --sl-btn-primary-bg: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
            --sl-btn-primary-shadow: 0 4px 14px rgba(37, 99, 235, 0.28);
            --sl-btn-disabled-bg: #e2e8f0;
            --sl-btn-disabled-border: #cbd5e1;
            --sl-btn-disabled-text: #64748b;
            --sl-success-bg: #ecfdf5;
            --sl-success-border: #a7f3d0;
            --sl-success-text: #065f46;
            --sl-input-bg: #ffffff;
            --sl-input-border: #cbd5e1;
            --sl-dropzone-bg: #f8fafc;
            --sl-dropzone-border: #94a3b8;
            --sl-divider: #e2e8f0;
            --sl-transition: background-color 0.45s cubic-bezier(0.4, 0, 0.2, 1),
                             color 0.35s ease,
                             border-color 0.35s ease,
                             box-shadow 0.35s ease;
        }

        :root[data-sociallens-theme="dark"] {
            --sl-bg: #0b1120;
            --sl-bg-gradient: radial-gradient(circle at top right, rgba(59, 130, 246, 0.13), transparent 48%),
                              radial-gradient(circle at bottom left, rgba(99, 102, 241, 0.09), transparent 44%);
            --sl-sidebar-bg: #0f172a;
            --sl-sidebar-border: #1e293b;
            --sl-card-bg: #111c33;
            --sl-card-subtle: #16223d;
            --sl-card-border: #1e2d4d;
            --sl-card-shadow: 0 8px 28px rgba(2, 6, 23, 0.45);
            --sl-text: #f1f5f9;
            --sl-text-muted: #cbd5e1;
            --sl-text-soft: #94a3b8;
            --sl-accent: #60a5fa;
            --sl-accent-bright: #3b82f6;
            --sl-accent-soft: rgba(59, 130, 246, 0.16);
            --sl-brand-navy: #f8fafc;
            --sl-brand-green: #00e290;
            --sl-ai-pill-bg: linear-gradient(135deg, #3b82f6 0%, #38bdf8 100%);
            --sl-ai-pill-shadow: 0 3px 14px rgba(56, 189, 248, 0.35);
            --sl-status-header-bg: #172544;
            --sl-progress-track: #1e293b;
            --sl-btn-primary-bg: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
            --sl-btn-primary-shadow: 0 4px 16px rgba(59, 130, 246, 0.35);
            --sl-btn-disabled-bg: #1e293b;
            --sl-btn-disabled-border: #334155;
            --sl-btn-disabled-text: #64748b;
            --sl-success-bg: rgba(6, 78, 59, 0.42);
            --sl-success-border: rgba(52, 211, 153, 0.35);
            --sl-success-text: #6ee7b7;
            --sl-input-bg: #0f172a;
            --sl-input-border: #334155;
            --sl-dropzone-bg: #0f1a2e;
            --sl-dropzone-border: #334155;
            --sl-divider: #1e293b;
        }

        /* Deploy-Button & Drei-Punkte-Menü oben rechts ausblenden */
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        [data-testid="stMainMenu"],
        #MainMenu,
        [data-testid="stToolbarActions"] {
            display: none !important;
            visibility: hidden !important;
        }

        /* Haupt-Canvas & Header */
        html, body, .stApp {
            background-color: var(--sl-bg) !important;
            background-image: var(--sl-bg-gradient) !important;
            color: var(--sl-text) !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stHeader"] {
            background: transparent !important;
        }

        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] button {
            color: var(--sl-text-muted) !important;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--sl-sidebar-bg) !important;
            border-right: 1px solid var(--sl-sidebar-border) !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stSidebar"] * {
            color: var(--sl-text);
            transition: color 0.3s ease;
        }

        /* Allgemeine Typografie (inkl. Listenpunkte für Tag- & Nachtmodus) */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp span,
        .stApp li, .stApp ul, .stApp ol, .stApp strong {
            color: var(--sl-text);
        }

        .stApp [data-testid="stCaptionContainer"] p {
            color: var(--sl-text-soft) !important;
        }

        /* Wortmarke: Soc + grünes gestapeltes A/I (SVG) + lLens */
        .sl-wordmark {
            display: inline-flex;
            align-items: baseline;
            font-family: -apple-system, BlinkMacSystemFont, "Montserrat", "Inter", "Segoe UI", Roboto, sans-serif;
            letter-spacing: -0.03em;
            color: var(--sl-brand-navy) !important;
            line-height: 1;
            user-select: none;
        }

        .sl-wordmark--hero {
            font-size: 2.35rem;
        }

        .sl-wordmark--sidebar {
            font-size: 1.48rem;
        }

        .sl-wm-text {
            font-weight: 800;
            color: var(--sl-brand-navy) !important;
            transition: color 0.35s ease;
        }

        .sl-wm-ai-svg {
            display: inline-block;
            height: 0.80em;
            width: auto;
            margin: 0 0.03em;
            color: var(--sl-brand-green) !important;
            vertical-align: baseline;
            transform: translateY(0.03em);
            flex-shrink: 0;
            transition: color 0.35s ease;
        }

        .sl-wm-ai-svg path {
            fill: var(--sl-brand-green) !important;
            transition: fill 0.35s ease;
        }

        /* Hero-Bereich */
        .sl-hero {
            background: var(--sl-card-bg);
            border: 1px solid var(--sl-card-border);
            border-radius: 18px;
            padding: 22px 26px;
            margin-bottom: 20px;
            box-shadow: var(--sl-card-shadow);
            display: flex;
            align-items: center;
            transition: var(--sl-transition);
        }

        /* KPI-Karten */
        .sl-kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 22px;
        }

        @media (max-width: 768px) {
            .sl-kpi-grid {
                grid-template-columns: 1fr;
            }
        }

        .sl-kpi-card {
            background: var(--sl-card-bg);
            border: 1px solid var(--sl-card-border);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: var(--sl-card-shadow);
            transition: var(--sl-transition);
        }

        .sl-kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--sl-text-soft) !important;
            margin-bottom: 6px;
        }

        .sl-kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: var(--sl-text) !important;
            line-height: 1.1;
        }

        /* Sektions-Überschrift */
        .sl-section-title {
            font-size: 1.08rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: var(--sl-text) !important;
            margin: 6px 0 10px 2px;
        }

        /* Streamlit Border-Container als moderne Karten */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--sl-card-bg) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 18px !important;
            padding: 8px 10px !important;
            box-shadow: var(--sl-card-shadow) !important;
            transition: var(--sl-transition) !important;
        }

        /* File Uploader */
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--sl-dropzone-bg) !important;
            border: 1.5px dashed var(--sl-dropzone-border) !important;
            border-radius: 14px !important;
            color: var(--sl-text) !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--sl-accent-bright) !important;
            background-color: var(--sl-accent-soft) !important;
        }

        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderFileName"] {
            color: var(--sl-text-muted) !important;
        }

        [data-testid="stFileUploaderFile"] {
            background-color: var(--sl-card-subtle) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 10px !important;
            color: var(--sl-text) !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stFileUploaderFile"] *,
        [data-testid="stFileUploaderFile"] svg {
            color: var(--sl-text) !important;
            fill: var(--sl-text-muted) !important;
        }

        /* Inputs, Selectbox, Code-Chips & Tabs */
        [data-testid="stTextInput"] > div,
        [data-testid="stTextInput"] > div > div,
        [data-testid="stTextInput"] input {
            background-color: var(--sl-input-bg) !important;
            color: var(--sl-text) !important;
            border-color: var(--sl-input-border) !important;
            border-radius: 10px !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stTextInput"] input::placeholder,
        [data-testid="stChatInput"] textarea::placeholder {
            color: var(--sl-text-soft) !important;
            opacity: 0.9 !important;
            -webkit-text-fill-color: var(--sl-text-soft) !important;
        }

        [data-testid="stSelectbox"] [data-baseweb="select"],
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div > div {
            background-color: var(--sl-input-bg) !important;
            color: var(--sl-text) !important;
            border-color: var(--sl-input-border) !important;
            border-radius: 10px !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            border: 1px solid var(--sl-input-border) !important;
        }

        [data-testid="stSelectbox"] [data-baseweb="select"] *,
        [data-testid="stSelectbox"] svg {
            color: var(--sl-text) !important;
            fill: var(--sl-text-muted) !important;
        }

        .stApp code {
            background-color: var(--sl-accent-soft) !important;
            color: var(--sl-accent) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 6px !important;
            padding: 1px 6px !important;
            font-size: 0.84em !important;
        }

        [data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
        }

        [data-baseweb="popover"] ul,
        [data-baseweb="menu"] {
            background-color: var(--sl-card-bg) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 10px !important;
        }

        [data-baseweb="popover"] li,
        [data-baseweb="menu"] li {
            color: var(--sl-text) !important;
        }

        [data-baseweb="popover"] li:hover,
        [data-baseweb="menu"] li:hover {
            background-color: var(--sl-accent-soft) !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid var(--sl-divider) !important;
            margin-bottom: 14px;
        }

        [data-testid="stTabs"] button[role="tab"] {
            background: transparent !important;
            color: var(--sl-text-soft) !important;
            font-weight: 600 !important;
            padding: 8px 16px !important;
            border-radius: 10px 10px 0 0 !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            color: var(--sl-accent-bright) !important;
        }

        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
            color: var(--sl-accent-bright) !important;
        }

        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            background-color: var(--sl-accent-bright) !important;
        }

        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            background: var(--sl-btn-primary-bg) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 11px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.35rem !important;
            box-shadow: var(--sl-btn-primary-shadow) !important;
            transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.2s ease, background 0.3s ease !important;
        }

        .stButton > button[kind="primary"] *,
        button[data-testid="stBaseButton-primary"] * {
            color: #ffffff !important;
        }

        .stButton > button[kind="primary"]:hover:not(:disabled),
        button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
            filter: brightness(1.07);
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.38) !important;
        }

        .stButton > button[kind="primary"]:disabled,
        button[data-testid="stBaseButton-primary"]:disabled {
            background: var(--sl-btn-disabled-bg) !important;
            border: 1px solid var(--sl-btn-disabled-border) !important;
            box-shadow: none !important;
            opacity: 1 !important;
            cursor: not-allowed !important;
        }

        .stButton > button[kind="primary"]:disabled *,
        button[data-testid="stBaseButton-primary"]:disabled * {
            color: var(--sl-btn-disabled-text) !important;
        }

        .stButton > button[kind="secondary"],
        [data-testid="stDownloadButton"] > button,
        [data-testid="stFileUploaderDropzone"] button {
            background-color: var(--sl-card-subtle) !important;
            color: var(--sl-text) !important;
            border: 1px solid var(--sl-input-border) !important;
            border-radius: 10px !important;
            transition: var(--sl-transition) !important;
        }

        /* Ergebnis-Banner nach Ingestion */
        .sl-result-banner {
            background: var(--sl-success-bg);
            border: 1px solid var(--sl-success-border);
            color: var(--sl-success-text) !important;
            border-radius: 14px;
            padding: 14px 16px;
            margin-top: 12px;
            transition: var(--sl-transition);
        }

        .sl-result-banner strong,
        .sl-result-banner span,
        .sl-result-banner div {
            color: var(--sl-success-text) !important;
        }

        .sl-result-metrics {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-top: 8px;
        }

        .sl-result-chip {
            display: inline-flex;
            align-items: center;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            line-height: 1.3;
            white-space: nowrap;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.28);
        }

        /* Sidebar */
        .sl-sidebar-brand {
            padding: 4px 2px 16px 2px;
            border-bottom: 1px solid var(--sl-divider);
            margin-bottom: 16px;
        }

        .sl-sidebar-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--sl-text-soft) !important;
            margin: 18px 0 8px 2px;
        }

        .sl-sidebar-card {
            background: var(--sl-card-subtle);
            border: 1px solid var(--sl-card-border);
            border-radius: 12px;
            padding: 10px 14px;
            font-size: 0.82rem;
            transition: var(--sl-transition);
        }

        .sl-file-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding: 5px 0;
            border-bottom: 1px solid var(--sl-divider);
            font-size: 0.8rem;
        }

        .sl-file-item:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }

        /* Top-Right Running/Stop-Pill im Header sauber & kompakt */
        [data-testid="stStatusWidget"] {
            background-color: var(--sl-card-bg) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 999px !important;
            padding: 2px 10px !important;
            box-shadow: var(--sl-card-shadow) !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            width: auto !important;
            min-width: 0 !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stStatusWidget"] img,
        [data-testid="stStatusWidget"] svg {
            display: none !important;
        }

        [data-testid="stStatusWidget"]::before {
            content: "";
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--sl-accent-bright);
            box-shadow: 0 0 0 3px var(--sl-accent-soft);
            flex-shrink: 0;
            animation: sl-pulse 1.5s ease-in-out infinite;
        }

        [data-testid="stStatusWidget"] button,
        [data-testid="stStatusWidget"] label,
        [data-testid="stStatusWidget"] span {
            color: var(--sl-text) !important;
            font-weight: 600 !important;
            font-size: 0.8rem !important;
            padding: 0 2px !important;
            margin: 0 !important;
            background: transparent !important;
            border: none !important;
        }

        @keyframes sl-pulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(0.82); }
        }

        /* st.status() / Expander-Box im Tag- & Nachtmodus klar lesbar */
        [data-testid="stExpander"],
        [data-testid="stExpander"] details {
            background-color: var(--sl-card-bg) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 14px !important;
            overflow: hidden !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stExpander"] summary {
            background-color: var(--sl-status-header-bg) !important;
            color: var(--sl-text) !important;
            padding: 12px 16px !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary div {
            color: var(--sl-text) !important;
            font-weight: 600 !important;
        }

        [data-testid="stExpander"] summary svg {
            color: var(--sl-text) !important;
            fill: var(--sl-text) !important;
        }

        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background-color: var(--sl-card-bg) !important;
            color: var(--sl-text) !important;
            padding-top: 12px !important;
            transition: var(--sl-transition) !important;
        }

        /* Fortschrittsbalken im Tag- & Nachtmodus (klarer Kontrast zwischen Track & Balken) */
        [data-testid="stProgress"] [role="progressbar"] {
            background-color: transparent !important;
        }

        [data-testid="stProgress"] [role="progressbar"] > div {
            background: var(--sl-progress-track) !important;
            background-color: var(--sl-progress-track) !important;
            height: 8px !important;
            border-radius: 999px !important;
            overflow: hidden !important;
        }

        [data-testid="stProgress"] [role="progressbar"] > div > div {
            background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 100%) !important;
            height: 100% !important;
            border-radius: 999px !important;
            transition: width 0.35s ease !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 14px !important;
            overflow: hidden !important;
            transition: var(--sl-transition) !important;
        }

        :root[data-sociallens-theme="dark"] [data-testid="stDataFrame"] > div {
            filter: invert(0.91) hue-rotate(180deg);
        }

        /* Chatbot, Empfehlungen & Agenten-Trace */
        [data-testid="stChatMessage"] {
            background-color: var(--sl-card-bg) !important;
            border: 1px solid var(--sl-card-border) !important;
            border-radius: 16px !important;
            padding: 14px 18px !important;
            margin-bottom: 10px !important;
            box-shadow: var(--sl-card-shadow) !important;
            transition: var(--sl-transition) !important;
        }

        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] textarea {
            background-color: var(--sl-input-bg) !important;
            color: var(--sl-text) !important;
            border-color: var(--sl-input-border) !important;
            transition: var(--sl-transition) !important;
        }

        .sl-rec-card {
            background: var(--sl-card-subtle);
            border: 1px solid var(--sl-card-border);
            border-left: 4px solid var(--sl-accent-bright);
            border-radius: 12px;
            padding: 12px 15px;
            margin: 10px 0;
            transition: var(--sl-transition);
        }

        .sl-rec-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 6px;
        }

        .sl-rec-title {
            font-weight: 700;
            font-size: 0.94rem;
            color: var(--sl-text) !important;
        }

        .sl-rec-badges {
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
        }

        .sl-rec-badge {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
            border: 1px solid var(--sl-card-border);
            background: var(--sl-card-bg);
            color: var(--sl-text-muted) !important;
        }

        .sl-prio-hoch {
            background: rgba(239, 68, 68, 0.14) !important;
            border-color: rgba(239, 68, 68, 0.35) !important;
            color: #ef4444 !important;
        }

        .sl-prio-mittel {
            background: rgba(245, 158, 11, 0.14) !important;
            border-color: rgba(245, 158, 11, 0.35) !important;
            color: #d97706 !important;
        }

        .sl-prio-niedrig {
            background: rgba(16, 185, 129, 0.14) !important;
            border-color: rgba(16, 185, 129, 0.35) !important;
            color: #10b981 !important;
        }

        .sl-rec-body {
            font-size: 0.86rem;
            line-height: 1.48;
            color: var(--sl-text-muted) !important;
        }

        .sl-rec-body strong {
            color: var(--sl-text) !important;
        }

        .sl-trace-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 10px;
        }

        .sl-trace-step {
            font-size: 0.76rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            background: var(--sl-card-subtle);
            border: 1px solid var(--sl-card-border);
            color: var(--sl-text-muted) !important;
        }

        hr {
            border-color: var(--sl-divider) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Hilfsfunktionen für Daten & Uploads
# ---------------------------------------------------------------------------
def load_csv_data() -> pd.DataFrame:
    if not os.path.exists(CSV_PATH):
        return pd.DataFrame(columns=CSV_COLUMNS)
    df = pd.read_csv(CSV_PATH, dtype=str).fillna("")
    return ingestion_module._prepare_dataframe(df)


def load_csv2_data() -> pd.DataFrame:
    if not CSV2_PATH.exists():
        return pd.DataFrame(columns=list(CSV2_FIELDS))
    try:
        rows = analysis_csv_io.read_existing_csv2_rows(CSV2_PATH)
    except Exception:
        return pd.DataFrame(columns=list(CSV2_FIELDS))
    if not rows:
        return pd.DataFrame(columns=list(CSV2_FIELDS))
    return pd.DataFrame(rows, columns=list(CSV2_FIELDS)).fillna("")


def list_uploaded_pdfs() -> list[Path]:
    uploads_path = Path(UPLOADS_DIR)
    if not uploads_path.exists():
        return []
    return sorted(
        [p for p in uploads_path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def save_uploaded_pdf(uploaded_file) -> Path:
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    safe_name = os.path.basename(uploaded_file.name)
    target_path = Path(UPLOADS_DIR) / safe_name
    target_path.write_bytes(uploaded_file.getbuffer())
    return target_path


# ---------------------------------------------------------------------------
# UI-Aufbau
# ---------------------------------------------------------------------------
inject_theme_styles()

df = load_csv_data()
df2 = load_csv2_data()
uploaded_pdfs = list_uploaded_pdfs()
orchestrator = orchestrator_module.OrchestratorAgent(
    csv1_path=Path(CSV_PATH),
    csv2_path=CSV2_PATH,
)

classified_post_ids = (
    set(df2["post_id"].str.strip()) - {""} if not df2.empty else set()
)
all_csv1_ids = set(df["post_id"].str.strip()) - {""} if not df.empty else set()
classified_count = len(classified_post_ids & all_csv1_ids) if all_csv1_ids else len(classified_post_ids)
pending_count = max(0, len(df) - classified_count)

# --- Sidebar: Wortmarke, Animierter Tag/Nacht-Switch & Gespeicherte PDFs ---
with st.sidebar:
    st.markdown(
        f'<div class="sl-sidebar-brand">{brand_wordmark_html("sidebar")}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sl-sidebar-section-label">Erscheinungsbild</div>', unsafe_allow_html=True)
    theme_toggle_component(key="sociallens_theme_switch")

    if uploaded_pdfs:
        st.markdown('<div class="sl-sidebar-section-label">Gespeicherte PDFs</div>', unsafe_allow_html=True)
        items_html = "".join(
            f'<div class="sl-file-item">'
            f'<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{html.escape(p.name)}</span>'
            f'<span style="color:var(--sl-text-soft);flex-shrink:0;">{format_file_size(p.stat().st_size)}</span>'
            f"</div>"
            for p in uploaded_pdfs
        )
        st.markdown(f'<div class="sl-sidebar-card">{items_html}</div>', unsafe_allow_html=True)


# --- Hauptbereich: Header & KPI-Übersicht ---
st.markdown(
    f"""
    <div class="sl-hero">
      {brand_wordmark_html("hero")}
    </div>

    <div class="sl-kpi-grid">
      <div class="sl-kpi-card">
        <div class="sl-kpi-label">Einträge</div>
        <div class="sl-kpi-value">{len(df):,}</div>
      </div>
      <div class="sl-kpi-card">
        <div class="sl-kpi-label">Klassifiziert</div>
        <div class="sl-kpi-value">{classified_count:,} <span style="font-size:1rem;font-weight:500;color:var(--sl-text-soft);">/ {len(df):,}</span></div>
      </div>
      <div class="sl-kpi-card">
        <div class="sl-kpi-label">PDFs</div>
        <div class="sl-kpi-value">{len(uploaded_pdfs)}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_import, tab_classify, tab_chat = st.tabs(["Daten-Import", "Klassifizierung", "Chatbot"])

# ===========================================================================
# TAB 1: PDF-Upload & Live-Ingestion (CSV 1)
# ===========================================================================
with tab_import:
    st.markdown('<h2 class="sl-section-title">PDF-Upload</h2>', unsafe_allow_html=True)

    with st.container(border=True):
        uploaded_files = st.file_uploader(
            "PDF-Upload",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        # Steuerleiste: Orchestrierter Vollprozess (PDF -> CSV 1 -> Prüfung -> CSV 2 -> Prüfung) oder reiner CSV-1-Import
        pipe_col, import_col, info_col = st.columns([1.35, 1.05, 2.2], vertical_alignment="center")
        with pipe_col:
            pipeline_clicked = st.button(
                "Vollprozess starten",
                type="primary",
                disabled=not uploaded_files,
                width="stretch",
                help="Orchestrierter Ablauf: PDF-Import → CSV 1 → Compliance-Prüfung → CSV 2 → Compliance-Prüfung",
            )
        with import_col:
            process_clicked = st.button(
                "Nur CSV 1",
                type="secondary",
                disabled=not uploaded_files,
                width="stretch",
                help="Nur PDF-Daten in CSV 1 importieren",
            )
        with info_col:
            if uploaded_files:
                names = ", ".join(f.name for f in uploaded_files)
                st.caption(f"{len(uploaded_files)} Datei(en): {names}")
            else:
                st.caption("PDF → CSV 1 → Prüfung → CSV 2 → Prüfung (Orchestrierung)")

        # --- Orchestrierter Vollprozess: PDF -> CSV 1 -> Prüfung -> CSV 2 -> Prüfung ---
        if pipeline_clicked and uploaded_files:
            saved_paths = [str(save_uploaded_pdf(uf)) for uf in uploaded_files]
            with st.status(
                f"Vollprozess läuft ({len(saved_paths)} PDF · PDF → CSV 1 → Prüfung → CSV 2 → Prüfung)...",
                expanded=True,
            ) as pipe_status:
                ing_bar = st.progress(0.0, text="Schritt 1/4 · Daten-Import wird vorbereitet...")
                cls_bar = st.progress(0.0, text="Schritt 3/4 · Wartet auf CSV 1 & Prüfung...")

                def _on_pipe_step(msg: str) -> None:
                    st.write(msg)

                def _on_pipe_ing_progress(
                    file_name: str,
                    chunk_idx: int,
                    total_chunks: int,
                    page_from: int,
                    page_to: int,
                    chunk_res,
                ) -> None:
                    ratio = chunk_idx / total_chunks if total_chunks > 0 else 1.0
                    model_tag = f" [{chunk_res['model_used']}]" if chunk_res.get("model_used") else ""
                    ing_bar.progress(
                        min(ratio, 1.0),
                        text=(
                            f"Import {file_name}: Seiten {page_from}–{page_to} "
                            f"({chunk_idx}/{total_chunks}){model_tag} · "
                            f"+{chunk_res['added']} neu, {chunk_res['skipped_duplicates']} Duplikate"
                        ),
                    )

                def _on_pipe_switch(file_name: str, old_model: str, new_model: str, reason: str) -> None:
                    st.caption(f"↻ {file_name}: {old_model} ({reason}) → Fallback auf {new_model}")

                def _on_pipe_cls_progress(
                    done: int,
                    total: int,
                    total_cls: int,
                    total_snips: int,
                    model_name: str = "",
                ) -> None:
                    ratio = done / total if total > 0 else 1.0
                    mtag = f" [{model_name}]" if model_name else ""
                    cls_bar.progress(
                        min(ratio, 1.0),
                        text=f"Klassifizierung: {done:,}/{total:,} Beiträge{mtag} · {total_snips:,} Snippets",
                    )

                try:
                    pipe_res = orchestrator.orchestrate_full_pipeline(
                        saved_paths,
                        pages_per_chunk=DEFAULT_PAGES_PER_CHUNK,
                        fallback_classify_limit=20,
                        ingestion_progress_callback=_on_pipe_ing_progress,
                        model_switch_callback=_on_pipe_switch,
                        classification_progress_callback=_on_pipe_cls_progress,
                        step_callback=_on_pipe_step,
                    )
                    ing_bar.progress(1.0, text="Schritt 1/4 · Daten-Import abgeschlossen.")
                    cls_bar.progress(1.0, text="Schritt 3/4 · Klassifizierung abgeschlossen.")
                    ing_r = pipe_res["ingestion"]
                    cls_r = pipe_res["classification"]
                    pipe_status.update(
                        label=(
                            f"Vollprozess fertig: +{ing_r['added']} neu · "
                            f"{cls_r['processed_posts']} klassifiziert (+{cls_r['new_snippets']} Snippets)"
                        ),
                        state="complete",
                        expanded=False,
                    )
                    st.session_state.pop("last_ingestion_summary", None)
                    st.session_state["last_pipeline_summary"] = {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "ingestion": ing_r,
                        "classification": cls_r,
                        "workflow_steps": [
                            {
                                "agent": s.agent,
                                "detail": s.detail,
                                "duration_ms": s.duration_ms,
                            }
                            for s in pipe_res["workflow_steps"]
                        ],
                    }
                    st.rerun()
                except Exception as exc:
                    ing_bar.empty()
                    cls_bar.empty()
                    pipe_status.update(label="Fehler im Vollprozess", state="error", expanded=True)
                    st.error(str(exc))

        if process_clicked and uploaded_files:
            run_ingestion = ingestion_module.run_ingestion
            run_params = inspect.signature(run_ingestion).parameters

            per_file_results = []
            agg_added = 0
            agg_updated = 0
            agg_skipped = 0
            agg_existing_cleaned = 0
            final_total = len(df)
            had_error = False

            with st.status(
                f"Verarbeitung läuft ({len(uploaded_files)} PDF)...",
                expanded=True,
            ) as status_box:
                for file_idx, uf in enumerate(uploaded_files, start=1):
                    saved_path = save_uploaded_pdf(uf)
                    progress_bar = st.progress(0.0, text=f"{saved_path.name}...")

                    def _on_progress(
                        chunk_idx: int,
                        total_chunks: int,
                        page_from: int,
                        page_to: int,
                        chunk_res,
                        _bar=progress_bar,
                        _name=saved_path.name,
                    ) -> None:
                        ratio = chunk_idx / total_chunks if total_chunks > 0 else 1.0
                        model_tag = f" [{chunk_res['model_used']}]" if chunk_res.get("model_used") else ""
                        _bar.progress(
                            min(ratio, 1.0),
                            text=(
                                f"{_name}: Seiten {page_from}–{page_to} "
                                f"({chunk_idx}/{total_chunks}){model_tag} · "
                                f"+{chunk_res['added']} neu, {chunk_res['skipped_duplicates']} Duplikate"
                            ),
                        )

                    def _on_model_switch(
                        old_model: str,
                        new_model: str,
                        reason: str,
                        _name=saved_path.name,
                    ) -> None:
                        st.caption(f"↻ {_name}: {old_model} ({reason}) → Fallback auf {new_model}")

                    try:
                        call_kwargs = {
                            "max_pages": None,
                            "pages_per_chunk": DEFAULT_PAGES_PER_CHUNK,
                            "progress_callback": _on_progress,
                        }
                        if "model_switch_callback" in run_params:
                            call_kwargs["model_switch_callback"] = _on_model_switch

                        orch_res = orchestrator.orchestrate_ingestion(str(saved_path), **call_kwargs)
                        result = orch_res["ingestion"]
                        progress_bar.progress(1.0, text=f"{saved_path.name}: fertig.")
                        st.write(f"↳ {result}")

                        agg_added += result["added"]
                        agg_updated += result["updated"]
                        agg_skipped += result["skipped_duplicates"]
                        agg_existing_cleaned += result.get("existing_cleaned", 0)
                        final_total = result["total_rows"]
                        per_file_results.append({"file": saved_path.name, **dict(result)})
                    except Exception as exc:
                        had_error = True
                        progress_bar.empty()
                        st.error(f"Fehler bei {saved_path.name}: {exc}")

                if had_error and not per_file_results:
                    status_box.update(label="Fehler bei der Verarbeitung", state="error", expanded=True)
                else:
                    status_box.update(
                        label=f"Fertig: +{agg_added} neu · {agg_skipped} Duplikate übersprungen",
                        state="complete",
                        expanded=False,
                    )

            if per_file_results:
                st.session_state.pop("last_pipeline_summary", None)
                st.session_state["last_ingestion_summary"] = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "files": [r["file"] for r in per_file_results],
                    "added": agg_added,
                    "updated": agg_updated,
                    "skipped_duplicates": agg_skipped,
                    "existing_cleaned": agg_existing_cleaned,
                    "total_rows": final_total,
                }
                if not had_error:
                    st.rerun()
                df = load_csv_data()
                uploaded_pdfs = list_uploaded_pdfs()

        if "last_pipeline_summary" in st.session_state:
            psum = st.session_state["last_pipeline_summary"]
            ing_s = psum["ingestion"]
            cls_s = psum["classification"]
            file_list = html.escape(", ".join(ing_s["files"]))
            pipe_chips = [
                f'<span class="sl-result-chip">✅ {ing_s["added"]} neu (CSV 1)</span>',
                f'<span class="sl-result-chip">🛡️ {ing_s["skipped_duplicates"]} Duplikate</span>',
                f'<span class="sl-result-chip">🧩 {cls_s["processed_posts"]} klassifiziert (+{cls_s["new_snippets"]} Snippets)</span>',
                f'<span class="sl-result-chip">📊 Gesamt: {ing_s["total_rows"]:,}</span>',
            ]
            step_pills = "".join(
                f'<span class="sl-trace-step">{html.escape(s["agent"])} ({s["duration_ms"] / 1000:.1f}s)</span>'
                for s in psum.get("workflow_steps", [])
            )
            st.markdown(
                f'<div class="sl-result-banner">'
                f'<div><strong>Vollprozess abgeschlossen ({psum["timestamp"]})</strong> · {file_list}</div>'
                f'<div class="sl-result-metrics">{"".join(pipe_chips)}</div>'
                f"</div>"
                f'<div class="sl-trace-row" style="margin-top:10px;margin-bottom:0;">{step_pills}</div>',
                unsafe_allow_html=True,
            )

        if "last_ingestion_summary" in st.session_state:
            summary = st.session_state["last_ingestion_summary"]
            file_list = html.escape(", ".join(summary["files"]))
            # Chips kompakt ohne Leerzeilen/Einrückung zusammensetzen, damit Markdown
            # keine eingerückte Zeile versehentlich als Codeblock rendert.
            result_chips = [
                f'<span class="sl-result-chip">✅ {summary["added"]} neu</span>',
            ]
            if summary["updated"] > 0:
                result_chips.append(
                    f'<span class="sl-result-chip">🔄 {summary["updated"]} aktualisiert</span>'
                )
            result_chips.append(
                f'<span class="sl-result-chip">🛡️ {summary["skipped_duplicates"]} Duplikate übersprungen</span>'
            )
            if summary.get("existing_cleaned", 0) > 0:
                result_chips.append(
                    f'<span class="sl-result-chip">🧹 {summary["existing_cleaned"]} Alt-Duplikate bereinigt</span>'
                )
            result_chips.append(
                f'<span class="sl-result-chip">📊 Gesamt: {summary["total_rows"]:,}</span>'
            )
            chips_html = "".join(result_chips)
            st.markdown(
                f'<div class="sl-result-banner">'
                f'<div><strong>Verarbeitung abgeschlossen ({summary["timestamp"]})</strong> · {file_list}</div>'
                f'<div class="sl-result-metrics">{chips_html}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # --- Tabellen-Vorschau von CSV 1 (inkl. Duplikate anzeigen & löschen) ---
    st.markdown('<h2 class="sl-section-title" style="margin-top:22px;">Datenbank-Vorschau</h2>', unsafe_allow_html=True)

    with st.container(border=True):
        dup_df, dup_excess_count, dup_group_count = ingestion_module.find_content_duplicates_csv1(df=df)
        show_dups = bool(st.session_state.get("csv1_show_duplicates", False))

        search_col, dup_show_col, dup_del_col, export_col = st.columns(
            [2.6, 1.2, 1.15, 1.15], vertical_alignment="bottom"
        )
        with search_col:
            search_query = st.text_input(
                "Suche CSV 1",
                placeholder="Suchen...",
                label_visibility="collapsed",
            )
        with dup_show_col:
            dup_btn_label = (
                "Alle Einträge"
                if show_dups
                else f"Duplikate ({dup_excess_count})"
            )
            if st.button(
                dup_btn_label,
                key="btn_toggle_csv1_dups",
                disabled=(dup_excess_count == 0 and not show_dups),
                width="stretch",
            ):
                st.session_state["csv1_show_duplicates"] = not show_dups
                st.rerun()
        with dup_del_col:
            if st.button(
                "Duplikate löschen",
                key="btn_delete_csv1_dups",
                disabled=(dup_excess_count == 0),
                width="stretch",
            ):
                clean_res = ingestion_module.remove_content_duplicates_csv1()
                st.session_state["csv1_show_duplicates"] = False
                st.session_state["csv1_dedup_notice"] = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    **clean_res,
                }
                st.rerun()
        with export_col:
            csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="CSV herunterladen",
                data=csv_bytes,
                file_name="csv1_raw.csv",
                mime="text/csv",
                width="stretch",
            )

        if "csv1_dedup_notice" in st.session_state:
            dn = st.session_state["csv1_dedup_notice"]
            notice_title = dn.get("title", "Duplikate bereinigt")
            notice_unit = dn.get("unit", "Duplikate")
            st.markdown(
                f'<div class="sl-result-banner" style="margin-top:8px;margin-bottom:10px;">'
                f'<div><strong>{html.escape(notice_title)} ({dn["timestamp"]})</strong></div>'
                f'<div class="sl-result-metrics">'
                f'<span class="sl-result-chip">🧹 {dn["removed"]:,} {html.escape(notice_unit)} gelöscht</span>'
                f'<span class="sl-result-chip">📊 Verbleibend: {dn["remaining"]:,} Einträge</span>'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if show_dups:
            st.caption(
                f"Inhaltsgleiche Beiträge: {len(dup_df):,} Zeilen in {dup_group_count} Gruppen "
                f"({dup_excess_count:,} löschbare Duplikate)"
            )
            preview_df = dup_df
        else:
            preview_df = df

        if search_query.strip() and not preview_df.empty:
            q = search_query.strip().lower()
            mask = (
                preview_df["content"].str.lower().str.contains(q, regex=False)
                | preview_df["user"].str.lower().str.contains(q, regex=False)
                | preview_df["topic"].str.lower().str.contains(q, regex=False)
                | preview_df["post_id"].str.lower().str.contains(q, regex=False)
            )
            preview_df = preview_df[mask]

        csv1_col_config = {
            "vorkommen": st.column_config.NumberColumn("vorkommen", width="small"),
            "duplikat_status": st.column_config.TextColumn("duplikat_status", width="small"),
            "platform": st.column_config.TextColumn("platform", width="small"),
            "community": st.column_config.TextColumn("community", width="small"),
            "post_id": st.column_config.TextColumn("post_id", width="small"),
            "topic": st.column_config.TextColumn("topic", width="medium"),
            "post_type": st.column_config.TextColumn("post_type", width="small"),
            "original_post_id": st.column_config.TextColumn("original_post_id", width="small"),
            "reply_to_id": st.column_config.TextColumn("reply_to_id", width="small"),
            "user": st.column_config.TextColumn("user", width="medium"),
            "date": st.column_config.TextColumn("date", width="small"),
            "time": st.column_config.TextColumn("time", width="small"),
            "content": st.column_config.TextColumn("content", width="large"),
        }
        csv1_df_ver = st.session_state.get("csv1_df_ver", 0)
        csv1_sel = st.dataframe(
            preview_df.reset_index(drop=True),
            width="stretch",
            height=440,
            hide_index=True,
            on_select="rerun",
            selection_mode="multi-row",
            key=f"csv1_table_{csv1_df_ver}",
            column_config=csv1_col_config,
        )

        # Einzelne oder mehrere markierte Zeilen direkt aus CSV 1 löschen
        sel_rows_1 = list(csv1_sel.selection.rows) if csv1_sel and csv1_sel.selection else []
        del1_info_col, del1_btn_col = st.columns([4, 1.3], vertical_alignment="center")
        with del1_info_col:
            if sel_rows_1:
                st.caption(f"{len(sel_rows_1)} Eintrag/Einträge ausgewählt")
            else:
                st.caption("Zeilen links markieren, um einzelne Einträge zu löschen")
        with del1_btn_col:
            del1_label = f"Auswahl löschen ({len(sel_rows_1)})" if sel_rows_1 else "Auswahl löschen"
            if st.button(
                del1_label,
                key="btn_delete_selected_csv1",
                disabled=not sel_rows_1,
                width="stretch",
            ):
                reset_preview_1 = preview_df.reset_index(drop=True)
                valid_idxs = [i for i in sel_rows_1 if 0 <= i < len(reset_preview_1)]
                chosen_pids = reset_preview_1.iloc[valid_idxs]["post_id"].tolist()
                del_res = ingestion_module.delete_rows_csv1(chosen_pids)
                st.session_state["csv1_df_ver"] = csv1_df_ver + 1
                st.session_state["csv1_dedup_notice"] = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "title": "Auswahl gelöscht",
                    "unit": "Eintrag/Einträge",
                    **del_res,
                }
                st.rerun()


# ===========================================================================
# TAB 2: Klassifizierungsagent (CSV 1 -> CSV 2)
# ===========================================================================
with tab_classify:
    st.markdown('<h2 class="sl-section-title">Klassifizierung</h2>', unsafe_allow_html=True)

    with st.container(border=True):
        key_counts = analysis_providers.provider_key_counts()
        active_provider_keys = [k for k, cnt in key_counts.items() if cnt > 0]
        provider_labels = {"gemini": "Gemini", "groq": "Groq", "blablador": "Blablador"}
        active_names = [
            f"{provider_labels[k]} ×{key_counts[k]}" if key_counts[k] > 1 else provider_labels[k]
            for k in active_provider_keys
            if k in provider_labels
        ]

        provider_options: dict[str, str | None] = {
            f"Auto ({', '.join(active_names)})" if active_names else "Auto (kein Key)": None,
            f"Gemini (×{key_counts.get('gemini', 0)})" if key_counts.get("gemini", 0) > 1 else "Gemini": "gemini",
            f"Groq (×{key_counts.get('groq', 0)})" if key_counts.get("groq", 0) > 1 else "Groq": "groq",
            f"Blablador (×{key_counts.get('blablador', 0)})" if key_counts.get("blablador", 0) > 1 else "Blablador": "blablador",
        }
        batch_options = {
            "40 Beiträge": 40,
            "160 Beiträge": 160,
            "500 Beiträge": 500,
            "Alle offenen": None,
        }
        ctrl_btn_col, ctrl_limit_col, ctrl_prov_col, ctrl_info_col = st.columns(
            [1.1, 1.15, 1.35, 1.8], vertical_alignment="center"
        )
        with ctrl_limit_col:
            selected_batch_label = st.selectbox(
                "Umfang",
                options=list(batch_options.keys()),
                index=0,
                label_visibility="collapsed",
            )
        with ctrl_prov_col:
            selected_provider_label = st.selectbox(
                "Anbieter",
                options=list(provider_options.keys()),
                index=0,
                label_visibility="collapsed",
            )
        with ctrl_btn_col:
            classify_clicked = st.button(
                "Klassifizieren",
                type="primary",
                disabled=pending_count == 0 or not active_provider_keys,
                width="stretch",
            )
        with ctrl_info_col:
            if pending_count > 0:
                st.caption(f"{pending_count:,} offen · {len(df2):,} Snippets")
            else:
                st.caption(f"Alle {len(df):,} klassifiziert · {len(df2):,} Snippets")

        if classify_clicked and pending_count > 0:
            limit_val = batch_options[selected_batch_label]
            selected_provider = provider_options[selected_provider_label]
            target_count = min(pending_count, limit_val) if limit_val else pending_count

            with st.status(
                f"Klassifizierung läuft ({target_count:,} Beiträge)...",
                expanded=True,
            ) as cls_status:
                cls_progress = st.progress(0.0, text="Starte Klassifizierung...")

                def _on_classify_progress(
                    done: int,
                    total: int,
                    total_cls: int,
                    total_snips: int,
                    model_name: str = "",
                ) -> None:
                    ratio = done / total if total > 0 else 1.0
                    mtag = f" [{model_name}]" if model_name else ""
                    cls_progress.progress(
                        min(ratio, 1.0),
                        text=f"{done:,}/{total:,} Beiträge klassifiziert{mtag} · {total_snips:,} Snippets gespeichert",
                    )

                try:
                    orch_cls = orchestrator.orchestrate_classification(
                        limit=limit_val,
                        provider=selected_provider,
                        progress=_on_classify_progress,
                    )
                    cls_result = orch_cls["classification"]
                    cls_progress.progress(1.0, text="Klassifizierung abgeschlossen.")
                    cls_status.update(
                        label=(
                            f"Fertig: {cls_result['processed_posts']:,} Beiträge · "
                            f"+{cls_result['new_snippets']:,} Snippets"
                        ),
                        state="complete",
                        expanded=False,
                    )
                    st.session_state["last_classification_summary"] = {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        **cls_result,
                    }
                    st.rerun()
                except Exception as exc:
                    cls_progress.empty()
                    cls_status.update(label="Fehler bei der Klassifizierung", state="error", expanded=True)
                    st.error(str(exc))

        if "last_classification_summary" in st.session_state:
            csum = st.session_state["last_classification_summary"]
            cls_chips_html = "".join(
                [
                    f'<span class="sl-result-chip">✅ {csum["processed_posts"]:,} Beiträge</span>',
                    f'<span class="sl-result-chip">🧩 +{csum["new_snippets"]:,} Snippets</span>',
                    f'<span class="sl-result-chip">📊 Gesamt: {csum["classified_posts"]:,} / {csum["total_posts_csv1"]:,}</span>',
                    f'<span class="sl-result-chip">⏳ Offen: {csum["remaining_posts"]:,}</span>',
                ]
            )
            st.markdown(
                f'<div class="sl-result-banner">'
                f'<div><strong>Klassifizierung abgeschlossen ({csum["timestamp"]})</strong></div>'
                f'<div class="sl-result-metrics">{cls_chips_html}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # --- Tabellen-Vorschau von CSV 2 ---
    st.markdown('<h2 class="sl-section-title" style="margin-top:22px;">Klassifizierte Ergebnisse (CSV 2)</h2>', unsafe_allow_html=True)

    with st.container(border=True):
        s2_col, exp2_col = st.columns([4, 1], vertical_alignment="bottom")
        with s2_col:
            search_csv2 = st.text_input(
                "Suche CSV 2",
                placeholder="Suchen...",
                label_visibility="collapsed",
            )
        with exp2_col:
            csv2_bytes = df2.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button(
                label="CSV 2 herunterladen",
                data=csv2_bytes,
                file_name="csv2.csv",
                mime="text/csv",
                disabled=df2.empty,
                width="stretch",
            )

        preview_df2 = df2
        if search_csv2.strip() and not preview_df2.empty:
            q2 = search_csv2.strip().lower()
            mask2 = (
                preview_df2["snippet"].str.lower().str.contains(q2, regex=False)
                | preview_df2["original_content"].str.lower().str.contains(q2, regex=False)
                | preview_df2["product"].str.lower().str.contains(q2, regex=False)
                | preview_df2["theme_cluster"].str.lower().str.contains(q2, regex=False)
                | preview_df2["nuance"].str.lower().str.contains(q2, regex=False)
                | preview_df2["intent"].str.lower().str.contains(q2, regex=False)
                | preview_df2["post_id"].str.lower().str.contains(q2, regex=False)
                | preview_df2["analysis_model"].str.lower().str.contains(q2, regex=False)
            )
            preview_df2 = preview_df2[mask2]

        if "csv2_delete_notice" in st.session_state:
            dn2 = st.session_state["csv2_delete_notice"]
            st.markdown(
                f'<div class="sl-result-banner" style="margin-top:8px;margin-bottom:10px;">'
                f'<div><strong>Auswahl aus CSV 2 gelöscht ({dn2["timestamp"]})</strong></div>'
                f'<div class="sl-result-metrics">'
                f'<span class="sl-result-chip">🧹 {dn2["removed"]:,} Snippet(s) gelöscht</span>'
                f'<span class="sl-result-chip">📊 Verbleibend: {dn2["remaining"]:,} Snippets</span>'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        csv2_df_ver = st.session_state.get("csv2_df_ver", 0)
        csv2_sel = st.dataframe(
            preview_df2.reset_index(drop=True),
            width="stretch",
            height=440,
            hide_index=True,
            on_select="rerun",
            selection_mode="multi-row",
            key=f"csv2_table_{csv2_df_ver}",
            column_config={
                "snippet_id": st.column_config.TextColumn("snippet_id", width="small"),
                "post_id": st.column_config.TextColumn("post_id", width="small"),
                "platform": st.column_config.TextColumn("platform", width="small"),
                "community": st.column_config.TextColumn("community", width="small"),
                "topic": st.column_config.TextColumn("topic", width="medium"),
                "post_type": st.column_config.TextColumn("post_type", width="small"),
                "original_post_id": st.column_config.TextColumn("original_post_id", width="small"),
                "reply_to_id": st.column_config.TextColumn("reply_to_id", width="small"),
                "user": st.column_config.TextColumn("user", width="small"),
                "date": st.column_config.TextColumn("date", width="small"),
                "time": st.column_config.TextColumn("time", width="small"),
                "is_relevant": st.column_config.TextColumn("is_relevant", width="small"),
                "product": st.column_config.TextColumn("product", width="medium"),
                "feedback_context": st.column_config.TextColumn("feedback_context", width="small"),
                "theme_cluster": st.column_config.TextColumn("theme_cluster", width="medium"),
                "sentiment": st.column_config.TextColumn("sentiment", width="small"),
                "nuance": st.column_config.TextColumn("nuance", width="small"),
                "intent": st.column_config.TextColumn("intent", width="small"),
                "snippet": st.column_config.TextColumn("snippet", width="large"),
                "original_content": st.column_config.TextColumn("original_content", width="large"),
                "analysis_model": st.column_config.TextColumn("analysis_model", width="medium"),
            },
        )

        # Einzelne oder mehrere markierte Snippets direkt aus CSV 2 löschen
        sel_rows_2 = list(csv2_sel.selection.rows) if csv2_sel and csv2_sel.selection else []
        del2_info_col, del2_btn_col = st.columns([4, 1.3], vertical_alignment="center")
        with del2_info_col:
            if sel_rows_2:
                st.caption(f"{len(sel_rows_2)} Snippet(s) ausgewählt")
            else:
                st.caption("Zeilen links markieren, um einzelne Snippets zu löschen")
        with del2_btn_col:
            del2_label = f"Auswahl löschen ({len(sel_rows_2)})" if sel_rows_2 else "Auswahl löschen"
            if st.button(
                del2_label,
                key="btn_delete_selected_csv2",
                disabled=not sel_rows_2,
                width="stretch",
            ):
                reset_preview_2 = preview_df2.reset_index(drop=True)
                valid_idxs_2 = [i for i in sel_rows_2 if 0 <= i < len(reset_preview_2)]
                chosen_sids = reset_preview_2.iloc[valid_idxs_2]["snippet_id"].tolist()
                del2_res = analysis_csv_io.delete_csv2_rows(CSV2_PATH, chosen_sids)
                st.session_state["csv2_df_ver"] = csv2_df_ver + 1
                st.session_state["csv2_delete_notice"] = {
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    **del2_res,
                }
                st.rerun()


# ===========================================================================
# TAB 3: KI-Assistent / Chatbot (Orchestrierung -> Advisory -> stilles Gate)
# ===========================================================================
def _render_assistant_message(turn_idx: int, question: str, msg: dict) -> None:
    """Rendert die vollständige Antwort direkt sichtbar inkl. Maßnahmen, PDF/PPTX-Export & groben Schritten."""
    st.markdown(msg["content"])

    # Wichtigste Erkenntnisse (kompakte Stichpunkte)
    key_findings = msg.get("key_findings") or []
    if key_findings:
        st.markdown("**Wichtigste Erkenntnisse**")
        for finding in key_findings:
            st.markdown(f"- {finding}")

    # Strukturierte Handlungsempfehlungen / Kampagnen / FAQ-Maßnahmen
    recommendations = msg.get("recommendations") or []
    if recommendations:
        st.markdown("**Handlungsempfehlungen**")
        for rec in recommendations:
            prio = str(rec.get("priority", "Mittel"))
            prio_cls = {
                "Hoch": "sl-prio-hoch",
                "Mittel": "sl-prio-mittel",
                "Niedrig": "sl-prio-niedrig",
            }.get(prio, "sl-prio-mittel")
            eids = rec.get("evidence_ids") or []
            eids_html = (
                f"<br><strong>Belege:</strong> <code>{html.escape(', '.join(eids))}</code>"
                if eids
                else ""
            )
            st.markdown(
                f'<div class="sl-rec-card">'
                f'<div class="sl-rec-header">'
                f'<span class="sl-rec-title">{html.escape(str(rec.get("title", "")))}</span>'
                f'<span class="sl-rec-badges">'
                f'<span class="sl-rec-badge {prio_cls}">{html.escape(prio)}</span>'
                f'<span class="sl-rec-badge">{html.escape(str(rec.get("department", "")))}</span>'
                f"</span>"
                f"</div>"
                f'<div class="sl-rec-body">'
                f'<strong>Problem:</strong> {html.escape(str(rec.get("problem", "")))}<br>'
                f'<strong>Maßnahme:</strong> {html.escape(str(rec.get("action", "")))}<br>'
                f'<strong>Erfolgskriterium:</strong> {html.escape(str(rec.get("success_criterion", "")))}{eids_html}'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Grobe Agenten-Schritte (ohne interne Compliance-Details oder Tabellen)
    steps = msg.get("workflow_steps") or []
    if steps:
        chips = "".join(
            f'<span class="sl-trace-step">{html.escape(s["agent"])} ({s["duration_ms"] / 1000:.1f}s)</span>'
            for s in steps
        )
        st.markdown(f'<div class="sl-trace-row">{chips}</div>', unsafe_allow_html=True)

    # Direkter PDF- und PowerPoint-Export (Deferred-Callable: generiert erst bei Klick, 0 ms Rerun-Overhead)
    def _build_pdf_bytes(_q: str = question, _m: dict = msg) -> bytes:
        return advisory_module.export_answer_to_pdf(_q, _m)

    def _build_pptx_bytes(_q: str = question, _m: dict = msg) -> bytes:
        return advisory_module.export_answer_to_pptx(_q, _m, use_llm_planner=True)

    exp_pdf_col, exp_pptx_col, exp_note_col = st.columns([1, 1.1, 3.2], vertical_alignment="center")
    with exp_pdf_col:
        st.download_button(
            label="PDF Export",
            data=_build_pdf_bytes,
            file_name=f"socaillens_report_{turn_idx + 1}.pdf",
            mime="application/pdf",
            key=f"dl_pdf_{turn_idx}",
            width="stretch",
        )
    with exp_pptx_col:
        st.download_button(
            label="PowerPoint Export",
            data=_build_pptx_bytes,
            file_name=f"socaillens_slides_{turn_idx + 1}.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            key=f"dl_pptx_{turn_idx}",
            width="stretch",
        )
    with exp_note_col:
        scope_note = msg.get("data_scope_note", "")
        if scope_note:
            st.caption(scope_note)


with tab_chat:
    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []

    # Aktive Anbieter & Key-Anzahl sowie Themencluster für die Demo-Steuerung laden
    chat_key_counts = analysis_providers.provider_key_counts()
    chat_active_keys = [k for k, cnt in chat_key_counts.items() if cnt > 0]
    chat_prov_labels = {"gemini": "Gemini", "groq": "Groq", "blablador": "Blablador"}
    chat_active_names = [
        f"{chat_prov_labels[k]} ×{chat_key_counts[k]}" if chat_key_counts[k] > 1 else chat_prov_labels[k]
        for k in chat_active_keys
        if k in chat_prov_labels
    ]
    chat_provider_options: dict[str, str | None] = {
        f"Auto ({', '.join(chat_active_names)})" if chat_active_names else "Auto (kein Key)": None,
        f"Gemini (×{chat_key_counts.get('gemini', 0)})" if chat_key_counts.get("gemini", 0) > 1 else "Gemini": "gemini",
        f"Groq (×{chat_key_counts.get('groq', 0)})" if chat_key_counts.get("groq", 0) > 1 else "Groq": "groq",
        f"Blablador (×{chat_key_counts.get('blablador', 0)})" if chat_key_counts.get("blablador", 0) > 1 else "Blablador": "blablador",
    }

    available_themes = (
        sorted(df2["theme_cluster"].replace("", pd.NA).dropna().unique().tolist())
        if not df2.empty and "theme_cluster" in df2.columns
        else []
    )
    theme_options = ["Alle Themen", *available_themes]

    # Kompakte Steuerleiste + fest oben fixierte Chateingabe
    with st.container(border=True):
        bar_theme_col, bar_prov_col, bar_spacer, bar_reset_col = st.columns(
            [1.6, 1.3, 1.5, 0.9], vertical_alignment="center"
        )
        with bar_theme_col:
            selected_theme_label = st.selectbox(
                "Thema",
                options=theme_options,
                index=0,
                label_visibility="collapsed",
                key="chat_theme_select",
            )
        with bar_prov_col:
            chat_prov_label = st.selectbox(
                "Chat-Anbieter",
                options=list(chat_provider_options.keys()),
                index=0,
                label_visibility="collapsed",
                key="chat_provider_select",
            )
        with bar_reset_col:
            if st.button("Neuer Chat", width="stretch", disabled=not st.session_state["chat_turns"]):
                st.session_state["chat_turns"] = []
                st.rerun()

        # Feste Eingabezeile oben (wandert nicht nach unten)
        with st.form("chat_input_form", clear_on_submit=True):
            inp_col, send_col = st.columns([5, 1], vertical_alignment="center")
            with inp_col:
                typed_prompt = st.text_input(
                    "Frage",
                    placeholder="Frage stellen, Thema analysieren, FAQ, Kampagne oder PDF/PowerPoint anfordern...",
                    label_visibility="collapsed",
                )
            with send_col:
                send_clicked = st.form_submit_button("Senden", type="primary", width="stretch")

        # 4 kompakte Demo-Schnellfunktionen (Themen, FAQ, Marketing, Handlungsempfehlungen)
        active_topic_filter = None if selected_theme_label == "Alle Themen" else selected_theme_label
        topic_suffix = f" zum Thema '{active_topic_filter}'" if active_topic_filter else ""

        quick_actions = [
            ("Themen-Analyse", f"Erstelle eine KI-Zusammenfassung, Einschätzung und Handlungsempfehlungen{topic_suffix}."),
            ("FAQ-Antworten", f"Erstelle FAQ-Antworten für die häufigsten Kundenfragen{topic_suffix} sowie Vorschläge zur Website-Optimierung."),
            ("Marketing & Kampagnen", f"Leite konkrete Marketing-Kampagnenvorschläge und Verbesserungen aus den Kundenkommentaren{topic_suffix} ab."),
            ("Handlungsempfehlungen", f"Was sind die wichtigsten Kritikpunkte{topic_suffix} und welche priorisierten Handlungsempfehlungen leitest du ab?"),
        ]
        qa_cols = st.columns(4)
        quick_prompt: str | None = None
        for idx, (label, prompt_text) in enumerate(quick_actions):
            with qa_cols[idx]:
                if st.button(label, key=f"quick_action_{idx}", width="stretch"):
                    quick_prompt = prompt_text

    user_prompt = (typed_prompt.strip() if send_clicked and typed_prompt.strip() else None) or quick_prompt

    # Orchestrierten Agenten-Durchlauf ausführen (Compliance läuft still im Hintergrund)
    if user_prompt:
        history_for_agent = [
            item
            for turn in st.session_state["chat_turns"]
            for item in (
                {"role": "user", "content": turn["question"]},
                {"role": "assistant", "content": turn["assistant"]["content"]},
            )
        ]
        selected_chat_provider = chat_provider_options[chat_prov_label]

        with st.status("Agenten arbeiten...", expanded=True) as chat_status:
            def _on_chat_step(step_text: str) -> None:
                st.write(step_text)

            try:
                orch_resp = orchestrator.orchestrate_chat(
                    user_prompt,
                    history=history_for_agent,
                    provider=selected_chat_provider,
                    topic_filter=active_topic_filter,
                    run_compliance=True,
                    status_callback=_on_chat_step,
                )
                assistant_record = {
                    "content": orch_resp.answer.answer,
                    "key_findings": list(orch_resp.answer.key_findings),
                    "recommendations": [
                        r.model_dump(mode="json") for r in orch_resp.answer.recommendations
                    ],
                    "cited_ids": list(orch_resp.answer.cited_ids),
                    "data_scope_note": orch_resp.answer.data_scope_note,
                    "analytics": orch_resp.analytics,
                    "workflow_steps": [
                        {
                            "agent": s.agent,
                            "status": s.status,
                            "detail": s.detail,
                            "duration_ms": s.duration_ms,
                        }
                        for s in orch_resp.workflow_steps
                    ],
                }
                st.session_state["chat_turns"].append(
                    {
                        "question": user_prompt,
                        "topic_filter": active_topic_filter or "",
                        "assistant": assistant_record,
                    }
                )
                chat_status.update(label="Fertig", state="complete", expanded=False)
                st.rerun()
            except Exception as exc:
                chat_status.update(label="Fehler", state="error", expanded=True)
                st.error(str(exc))

    # Antworten direkt unter dem Eingabefeld anzeigen (neueste Antwort immer ganz oben, voll sichtbar)
    for rev_idx in range(len(st.session_state["chat_turns"]) - 1, -1, -1):
        turn = st.session_state["chat_turns"][rev_idx]
        with st.chat_message("user"):
            topic_tag = f" `[{turn['topic_filter']}]`" if turn.get("topic_filter") else ""
            st.markdown(f"{turn['question']}{topic_tag}")
        with st.chat_message("assistant"):
            _render_assistant_message(rev_idx, turn["question"], turn["assistant"])
