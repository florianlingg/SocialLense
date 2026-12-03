from __future__ import annotations

import html
import importlib
import inspect
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import agents.ingestion_agent.ingestion_agent as ingestion_module

# Bei laufendem Streamlit-Server Änderungen an ingestion_agent.py automatisch nachladen
_INGESTION_MTIME = os.path.getmtime(ingestion_module.__file__)
if st.session_state.get("_ingestion_module_mtime") != _INGESTION_MTIME:
    ingestion_module = importlib.reload(ingestion_module)
    st.session_state["_ingestion_module_mtime"] = _INGESTION_MTIME

CSV_COLUMNS = ingestion_module.CSV_COLUMNS
CSV_PATH = ingestion_module.CSV_PATH
UPLOADS_DIR = ingestion_module.UPLOADS_DIR
ensure_data_migration = ingestion_module.ensure_data_migration

# ---------------------------------------------------------------------------
# Initialisierung & automatische Migration beim Start
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SocialLense",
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
# Wortmarke: Soc + hochkant AI-Badge (A über I) + lLense
# ---------------------------------------------------------------------------
def brand_wordmark_html(variant: str = "hero") -> str:
    cls = "sl-wordmark sl-wordmark--hero" if variant == "hero" else "sl-wordmark sl-wordmark--sidebar"
    return (
        f'<span class="{cls}" aria-label="SocialLense">'
        f'<span class="sl-wm-text">Soc</span>'
        f'<span class="sl-wm-ai" aria-hidden="true">'
        f'<span class="sl-wm-ai-letter">A</span>'
        f'<span class="sl-wm-ai-letter">I</span>'
        f"</span>"
        f'<span class="sl-wm-text">lLense</span>'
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

        /* Allgemeine Typografie */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        .stApp p, .stApp label, .stApp span {
            color: var(--sl-text);
        }

        .stApp [data-testid="stCaptionContainer"] p {
            color: var(--sl-text-soft) !important;
        }

        /* Wortmarke: Soc + hochkant AI-Badge (A über I) + lLense */
        .sl-wordmark {
            display: inline-flex;
            align-items: center;
            letter-spacing: -0.025em;
            color: var(--sl-text) !important;
            line-height: 1;
            user-select: none;
        }

        .sl-wordmark--hero {
            font-size: 2.25rem;
        }

        .sl-wordmark--sidebar {
            font-size: 1.42rem;
        }

        .sl-wm-text {
            font-weight: 700;
            color: var(--sl-text) !important;
        }

        .sl-wm-ai {
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 0.03em;
            width: 0.62em;
            height: 0.94em;
            margin: 0 0.06em;
            border-radius: 0.19em;
            background: var(--sl-ai-pill-bg);
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22);
            transform: translateY(-0.03em);
            flex-shrink: 0;
            transition: background 0.4s ease, box-shadow 0.4s ease;
        }

        .sl-wm-ai-letter {
            display: block;
            font-size: 0.41em;
            font-weight: 800;
            line-height: 0.95;
            letter-spacing: 0;
            color: #ffffff !important;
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
            grid-template-columns: repeat(2, minmax(0, 1fr));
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

        /* Inputs & Buttons */
        [data-testid="stTextInput"] input {
            background-color: var(--sl-input-bg) !important;
            color: var(--sl-text) !important;
            border: 1px solid var(--sl-input-border) !important;
            border-radius: 10px !important;
            transition: var(--sl-transition) !important;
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
            gap: 8px;
            margin-top: 8px;
        }

        .sl-result-chip {
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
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
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[CSV_COLUMNS]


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
uploaded_pdfs = list_uploaded_pdfs()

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
        <div class="sl-kpi-label">PDFs</div>
        <div class="sl-kpi-value">{len(uploaded_pdfs)}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --- Sektion 1: PDF-Upload & Live-Ingestion ---
st.markdown('<h2 class="sl-section-title">PDF-Upload</h2>', unsafe_allow_html=True)

with st.container(border=True):
    uploaded_files = st.file_uploader(
        "PDF-Upload",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    action_col, info_col = st.columns([1, 3], vertical_alignment="center")
    with action_col:
        process_clicked = st.button(
            "Verarbeiten",
            type="primary",
            disabled=not uploaded_files,
            width="stretch",
        )
    with info_col:
        if uploaded_files:
            names = ", ".join(f.name for f in uploaded_files)
            st.caption(f"{len(uploaded_files)} Datei(en): {names}")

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

                    result = run_ingestion(str(saved_path), **call_kwargs)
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

    if "last_ingestion_summary" in st.session_state:
        summary = st.session_state["last_ingestion_summary"]
        file_list = html.escape(", ".join(summary["files"]))
        updated_chip = (
            f'<span class="sl-result-chip">🔄 {summary["updated"]} aktualisiert</span>'
            if summary["updated"] > 0
            else ""
        )
        cleaned_chip = (
            f'<span class="sl-result-chip">🧹 {summary["existing_cleaned"]} Alt-Duplikate bereinigt</span>'
            if summary.get("existing_cleaned", 0) > 0
            else ""
        )
        st.markdown(
            f"""
            <div class="sl-result-banner">
              <div><strong>Verarbeitung abgeschlossen ({summary["timestamp"]})</strong> · {file_list}</div>
              <div class="sl-result-metrics">
                <span class="sl-result-chip">✅ {summary["added"]} neu</span>
                {updated_chip}
                <span class="sl-result-chip">🛡️ {summary["skipped_duplicates"]} Duplikate übersprungen</span>
                {cleaned_chip}
                <span class="sl-result-chip">📊 Gesamt: {summary["total_rows"]:,}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- Sektion 2: Tabellen-Vorschau von CSV 1 ---
st.markdown('<h2 class="sl-section-title" style="margin-top:22px;">Datenbank-Vorschau</h2>', unsafe_allow_html=True)

with st.container(border=True):
    search_col, export_col = st.columns([4, 1], vertical_alignment="bottom")
    with search_col:
        search_query = st.text_input(
            "Suche",
            placeholder="Suchen...",
            label_visibility="collapsed",
        )
    with export_col:
        csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="CSV herunterladen",
            data=csv_bytes,
            file_name="csv1_raw.csv",
            mime="text/csv",
            width="stretch",
        )

    preview_df = df
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            preview_df["Content"].str.lower().str.contains(q, regex=False)
            | preview_df["User"].str.lower().str.contains(q, regex=False)
            | preview_df["Topic"].str.lower().str.contains(q, regex=False)
            | preview_df["Post ID"].str.lower().str.contains(q, regex=False)
        )
        preview_df = preview_df[mask]

    st.dataframe(
        preview_df,
        width="stretch",
        height=440,
        hide_index=True,
        column_config={
            "Platform": st.column_config.TextColumn("Plattform", width="small"),
            "Community": st.column_config.TextColumn("Community", width="small"),
            "Post ID": st.column_config.TextColumn("Post ID", width="small"),
            "Topic": st.column_config.TextColumn("Thema", width="medium"),
            "Type": st.column_config.TextColumn("Typ", width="small"),
            "User": st.column_config.TextColumn("User", width="medium"),
            "Date": st.column_config.TextColumn("Datum", width="small"),
            "Time": st.column_config.TextColumn("Uhrzeit", width="small"),
            "Content": st.column_config.TextColumn("Beitrag", width="large"),
        },
    )
