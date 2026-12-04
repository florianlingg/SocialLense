"""Flexibler, fragengetriebener PowerPoint-Generator für SocAIlLens (Heatmaps, Trends, Vergleiche, Tabellen & KPIs)."""

from __future__ import annotations

import io
import json
import re
from datetime import datetime
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Formatierungs-Helfer (deutsches Zahlenformat & sauberes Kürzen)
# ---------------------------------------------------------------------------
def _fmt_int(value: int | float) -> str:
    """Formatiert Ganzzahlen mit deutschem Tausenderpunkt (z. B. 20.381)."""
    return f"{int(round(value)):,}".replace(",", ".")


def _fmt_dec(value: float, digits: int = 2) -> str:
    """Formatiert Dezimalzahlen mit deutschem Komma (z. B. 2,95)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _short_label(text: str, max_len: int = 26) -> str:
    """Kürzt lange Achsenbeschriftungen sauber mit Auslassungspunkten."""
    clean = str(text or "").strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _parse_year_series(series: pd.Series) -> pd.Series:
    """Extrahiert vierstellige Jahreszahlen robust aus deutschen oder ISO-Datumsangaben."""
    dt = pd.to_datetime(series.astype(str).str.strip(), dayfirst=True, errors="coerce")
    return dt.dt.year.dropna().astype(int).astype(str)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


# ---------------------------------------------------------------------------
# Flexibles Blueprint-Schema (Pydantic) für maßgeschneiderte Präsentationen
# ---------------------------------------------------------------------------
ChartType = Literal["heatmap", "bar", "hbar", "stacked_hbar", "donut", "line"]
AggType = Literal["count", "row_pct", "avg_sentiment"]
SlideLayout = Literal["summary", "single_chart", "two_charts", "chart_and_insights", "table", "recommendations"]


class ChartSpec(BaseModel):
    """Beschreibung eines dynamisch aus CSV 1 oder CSV 2 berechneten Diagramms."""

    model_config = ConfigDict(extra="ignore")

    chart_type: ChartType = "hbar"
    dataset: Literal["csv2", "csv1"] = "csv2"
    title: str = "Auswertung"
    subtitle: str = ""
    x_col: str = "theme_cluster"
    y_col: str | None = None
    agg: AggType = "count"
    top_x: int = Field(default=7, ge=2, le=12)
    top_y: int = Field(default=8, ge=2, le=12)
    filter_col: str | None = None
    filter_val: str | None = None
    only_relevant: bool = True
    exclude_unknown: bool = True


class TableSpec(BaseModel):
    """Beschreibung einer dynamisch erzeugten PowerPoint-Datentabelle."""

    model_config = ConfigDict(extra="ignore")

    source: Literal["crosstab", "top_values", "duplicates", "faq", "sentiment_by_col"] = "top_values"
    dataset: Literal["csv2", "csv1"] = "csv2"
    title: str = "Datenübersicht"
    x_col: str = "theme_cluster"
    y_col: str | None = None
    max_rows: int = Field(default=8, ge=2, le=12)
    filter_col: str | None = None
    filter_val: str | None = None


class KpiSpec(BaseModel):
    """Dynamische Kennzahl für Cover und Executive Summary."""

    model_config = ConfigDict(extra="ignore")

    label: str
    metric: Literal[
        "total_posts",
        "total_snippets",
        "avg_sentiment",
        "negative_share",
        "positive_share",
        "top_value",
        "unique_count",
        "duplicate_rows",
    ] = "total_snippets"
    column: str | None = None
    dataset: Literal["csv2", "csv1"] = "csv2"


class SlidePlan(BaseModel):
    """Einzelne Folie innerhalb eines flexibel geplanten Decks."""

    model_config = ConfigDict(extra="ignore")

    layout: SlideLayout
    eyebrow: str = "Analyse"
    title: str = "Auswertung"
    charts: list[ChartSpec] = Field(default_factory=list)
    table: TableSpec | None = None
    insights: list[str] = Field(default_factory=list)

    @field_validator("charts", mode="before")
    @classmethod
    def _cap_charts(cls, v: Any) -> list[Any]:
        return v[:2] if isinstance(v, list) else []

    @field_validator("insights", mode="before")
    @classmethod
    def _cap_insights(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        return [str(x).strip() for x in v if str(x).strip()][:5]


class DeckPlan(BaseModel):
    """Fragenabhängiger Gesamtplan einer SocAIlLens-PowerPoint-Präsentation."""

    model_config = ConfigDict(extra="ignore")

    deck_title: str = "Social-Media-Analyse"
    deck_subtitle: str = "Allianz Leben · Datenbasierte KI-Auswertung"
    cover_kpis: list[KpiSpec] = Field(default_factory=list)
    slides: list[SlidePlan] = Field(default_factory=list)

    @field_validator("cover_kpis", mode="before")
    @classmethod
    def _cap_kpis(cls, v: Any) -> list[Any]:
        return v[:4] if isinstance(v, list) else []

    @field_validator("slides", mode="before")
    @classmethod
    def _cap_slides(cls, v: Any) -> list[Any]:
        return v[:6] if isinstance(v, list) else []


# ---------------------------------------------------------------------------
# Spalten-Vorbereitung & dynamische Datenabfragen für Diagramme
# ---------------------------------------------------------------------------
ALLOWED_CSV1_COLS = {
    "platform", "community", "post_id", "topic", "post_type",
    "original_post_id", "reply_to_id", "user", "date", "time", "content",
    "year", "month", "duplicate_content",
}
ALLOWED_CSV2_COLS = {
    "snippet_id", "post_id", "platform", "community", "topic", "post_type",
    "original_post_id", "reply_to_id", "user", "date", "time", "is_relevant",
    "product", "feedback_context", "theme_cluster", "sentiment", "nuance",
    "intent", "analysis_model", "year", "month", "sentiment_group",
}

COLUMN_ALIASES = {
    "nuancen": "nuance",
    "stimmung": "sentiment",
    "thema": "theme_cluster",
    "themen": "theme_cluster",
    "themencluster": "theme_cluster",
    "produkt": "product",
    "produkte": "product",
    "absicht": "intent",
    "intents": "intent",
    "kontext": "feedback_context",
    "plattform": "platform",
    "jahr": "year",
    "jahre": "year",
    "monat": "month",
    "typ": "post_type",
    "beitragstyp": "post_type",
    "modell": "analysis_model",
    "duplikate": "duplicate_content",
}


def _resolve_col(col: str | None, dataset: str) -> str:
    """Normalisiert Spaltennamen und Aliase auf gültige Spalten."""
    if not col:
        return "theme_cluster" if dataset == "csv2" else "year"
    c = str(col).strip().lower()
    c = COLUMN_ALIASES.get(c, c)
    allowed = ALLOWED_CSV2_COLS if dataset == "csv2" else ALLOWED_CSV1_COLS
    if c in allowed:
        return c
    return "theme_cluster" if dataset == "csv2" else "year"


def _prepare_frame(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    *,
    dataset: str,
    only_relevant: bool = True,
    filter_col: str | None = None,
    filter_val: str | None = None,
    topic_filter: str | None = None,
) -> pd.DataFrame:
    """Wählt CSV 1 oder CSV 2, ergänzt virtuelle Zeit-/Stimmungsspalten und wendet Filter an."""
    base = df2.copy() if (dataset == "csv2" and not df2.empty) else df1.copy()
    if base.empty:
        return base

    if dataset == "csv2" and only_relevant and "is_relevant" in base.columns:
        rel = base[base["is_relevant"].astype(str).str.upper() == "TRUE"]
        if not rel.empty:
            base = rel.copy()

    if "date" in base.columns:
        dt = pd.to_datetime(base["date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
        base["year"] = dt.dt.year.map(lambda y: str(int(y)) if pd.notna(y) else "")
        base["month"] = dt.dt.to_period("M").astype(str).replace("NaT", "")

    if "sentiment" in base.columns:
        s_num = pd.to_numeric(base["sentiment"], errors="coerce")
        base["_sent_num"] = s_num
        base["sentiment_group"] = s_num.map(
            lambda v: "Negativ (1–2)" if pd.notna(v) and v <= 2 else (
                "Neutral (3)" if pd.notna(v) and v == 3 else (
                    "Positiv (4–5)" if pd.notna(v) and v >= 4 else ""
                )
            )
        )

    if topic_filter and "theme_cluster" in base.columns:
        scoped = base[base["theme_cluster"].astype(str).str.casefold() == topic_filter.casefold()]
        if not scoped.empty:
            base = scoped.copy()

    if filter_col and filter_val:
        fcol = _resolve_col(filter_col, dataset)
        if fcol in base.columns:
            filtered = base[
                base[fcol].astype(str).str.casefold().str.contains(str(filter_val).casefold(), regex=False)
            ]
            if not filtered.empty:
                base = filtered.copy()

    return base


def _clean_cat_series(series: pd.Series, *, exclude_unknown: bool = True) -> pd.Series:
    """Bereinigt Textkategorien (entfernt leere Strings und optional 'nicht erkennbar'/'Sonstiges')."""
    s = series.astype(str).str.strip()
    if exclude_unknown:
        drop_vals = {"", "nan", "none", "nicht erkennbar", "unbekannt"}
        s = s[~s.str.casefold().isin(drop_vals)]
    else:
        s = s[~s.str.casefold().isin({"", "nan", "none"})]
    return s


# ---------------------------------------------------------------------------
# Dynamische High-DPI Matplotlib-Diagramme (Heatmap, Bar, HBar, Stacked, Donut, Line)
# ---------------------------------------------------------------------------
def _render_dynamic_heatmap(frame: pd.DataFrame, spec: ChartSpec, *, wide: bool = True) -> bytes | None:
    """Erstellt eine hochauflösende 2D-Heatmap (z. B. Nuance × Themencluster oder Produkt)."""
    x_col = _resolve_col(spec.x_col, spec.dataset)
    y_col = _resolve_col(spec.y_col or ("theme_cluster" if x_col != "theme_cluster" else "product"), spec.dataset)
    if x_col == y_col:
        y_col = "product" if x_col != "product" else "theme_cluster"
    if frame.empty or x_col not in frame.columns or y_col not in frame.columns:
        return None

    work = frame.copy()
    work["_x"] = work[x_col].astype(str).str.strip()
    work["_y"] = work[y_col].astype(str).str.strip()
    drop_vals = {"", "nan", "none", "nicht erkennbar", "unbekannt"} if spec.exclude_unknown else {"", "nan", "none"}
    work = work[~work["_x"].str.casefold().isin(drop_vals) & ~work["_y"].str.casefold().isin(drop_vals)]
    if work.empty:
        return None

    # Top-Kategorien für X und Y bestimmen (bei sentiment/year chronologisch sortieren)
    if x_col in {"sentiment", "year"}:
        top_x_vals = sorted(work["_x"].unique().tolist(), key=lambda v: (int(v) if v.isdigit() else 9999, v))[-spec.top_x :]
    else:
        top_x_vals = work["_x"].value_counts().head(spec.top_x).index.tolist()

    if y_col in {"sentiment", "year"}:
        top_y_vals = sorted(work["_y"].unique().tolist(), key=lambda v: (int(v) if v.isdigit() else 9999, v))[: spec.top_y]
    else:
        top_y_vals = work["_y"].value_counts().head(spec.top_y).index.tolist()

    sub = work[work["_x"].isin(top_x_vals) & work["_y"].isin(top_y_vals)]
    if sub.empty:
        return None

    if spec.agg == "avg_sentiment" and "_sent_num" in sub.columns:
        mat = sub.pivot_table(index="_y", columns="_x", values="_sent_num", aggfunc="mean")
        mat = mat.reindex(index=top_y_vals, columns=top_x_vals)
        cmap = plt.cm.RdYlGn
        vmin, vmax = 1.5, 4.5
        cbar_label = "Ø Sentiment (1–5)"
    else:
        mat = pd.crosstab(sub["_y"], sub["_x"]).reindex(index=top_y_vals, columns=top_x_vals, fill_value=0)
        if spec.agg == "row_pct":
            row_sums = mat.sum(axis=1).replace(0, 1)
            mat = mat.div(row_sums, axis=0) * 100.0
            cbar_label = "Zeilenanteil (%)"
        else:
            cbar_label = "Anzahl Snippets" if spec.dataset == "csv2" else "Anzahl Beiträge"
        # Maßgeschneiderte SocAIlLens-Farbskala (Eisblau -> Cyan -> Royal Blue -> Deep Navy)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "socaillens_heat",
            ["#F1F5F9", "#BAE6FD", "#38BDF8", "#2563EB", "#003781"],
        )
        vmin = 0.0
        vmax = float(mat.max().max()) or 1.0

    values = mat.to_numpy(dtype=float)
    nrows, ncols = values.shape
    if nrows == 0 or ncols == 0:
        return None

    # Sanfte Power-Norm bei stark schiefen Zählwerten (z. B. 10.646 vs. 878), damit alle Hotspots sichtbar bleiben
    norm_obj: mcolors.Normalize = mcolors.Normalize(vmin=vmin, vmax=vmax)
    if spec.agg == "count":
        pos_vals = values[values > 0]
        if len(pos_vals) >= 4 and vmax / max(float(np.median(pos_vals)), 1.0) > 8.0:
            norm_obj = mcolors.PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax)

    figsize = (10.6, 4.55) if wide else (5.75, 4.25)
    fig, ax = plt.subplots(figsize=figsize, dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    im = ax.imshow(values, cmap=cmap, norm=norm_obj, aspect="auto")

    # Weiße Trennlinien zwischen den Zellen für scharfe Kachel-Optik
    ax.set_xticks(np.arange(ncols))
    ax.set_yticks(np.arange(nrows))
    ax.set_xticklabels([_short_label(str(c), 20 if wide else 14) for c in mat.columns], fontsize=9.0 if wide else 8.0, color="#0F172A", fontweight="medium")
    ax.set_yticklabels([_short_label(str(r), 26 if wide else 18) for r in mat.index], fontsize=9.2 if wide else 8.0, color="#0F172A", fontweight="medium")
    plt.setp(ax.get_xticklabels(), rotation=26, ha="right", rotation_mode="anchor")

    ax.set_xticks(np.arange(ncols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(nrows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Werte in jeder Zelle mit automatischem Hell/Dunkel-Kontrast beschriften
    cell_font = 9.2 if (wide and ncols <= 8) else 8.0
    for i in range(nrows):
        for j in range(ncols):
            val = values[i, j]
            if np.isnan(val):
                txt = "–"
                txt_col = "#64748B"
            elif spec.agg == "avg_sentiment":
                txt = _fmt_dec(val, 2)
                txt_col = "#FFFFFF" if (val <= 2.1 or val >= 3.9) else "#0F172A"
            elif spec.agg == "row_pct":
                txt = f"{_fmt_dec(val, 1)}%" if val >= 0.5 else "0%"
                txt_col = "#FFFFFF" if float(norm_obj(val)) >= 0.54 else "#0F172A"
            else:
                txt = _fmt_int(val)
                txt_col = "#FFFFFF" if float(norm_obj(val)) >= 0.54 else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", fontsize=cell_font, fontweight="bold", color=txt_col)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8.2, colors="#475569", length=0)
    cbar.set_label(cbar_label, fontsize=8.5, color="#334155", labelpad=6)
    if spec.agg == "count":
        cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fmt_int(v)))

    fig.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _render_dynamic_bar(frame: pd.DataFrame, spec: ChartSpec, *, wide: bool = False) -> bytes | None:
    """Erstellt ein vertikales Balkendiagramm für beliebige Spalten (mit Sonderfarben für Sentiment 1–5)."""
    x_col = _resolve_col(spec.x_col, spec.dataset)
    if frame.empty or x_col not in frame.columns:
        return None

    if x_col == "sentiment":
        s_clean = pd.to_numeric(frame["sentiment"], errors="coerce").dropna().astype(int).astype(str)
        vc = s_clean.value_counts()
        keys = ["1", "2", "3", "4", "5"]
        values = [int(vc.get(k, 0)) for k in keys]
        total = sum(values)
        if total == 0:
            return None
        labels = ["1\nSehr neg.", "2\nNegativ", "3\nNeutral", "4\nPositiv", "5\nSehr pos."]
        colors = ["#DC2626", "#F97316", "#94A3B8", "#22C55E", "#059669"]
    else:
        s_clean = _clean_cat_series(frame[x_col], exclude_unknown=spec.exclude_unknown)
        if s_clean.empty:
            return None
        if x_col == "year":
            vc = s_clean.value_counts()
            items = sorted(vc.items(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 9999, kv[0]))[-spec.top_x :]
        else:
            items = list(s_clean.value_counts().head(spec.top_x).items())
        labels = [_short_label(k, 16) for k, _ in items]
        values = [int(v) for _, v in items]
        total = sum(values)
        if total == 0:
            return None
        colors = ["#003781" if i == 0 else ("#2563EB" if i < 3 else "#38BDF8") for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(9.8, 4.3) if wide else (5.7, 3.85), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    bars = ax.bar(range(len(labels)), values, color=colors, width=0.56, zorder=3)
    max_val = max(values) or 1
    ax.set_ylim(0, max_val * 1.25)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9.0, color="#1E293B", rotation=20 if (x_col != "sentiment" and len(labels) > 5) else 0)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: _fmt_int(x)))
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", labelsize=8.4, colors="#64748B", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")

    for bar, val in zip(bars, values):
        pct = (val / total) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.025,
            f"{_fmt_int(val)}\n({_fmt_dec(pct, 1)}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            linespacing=1.15,
        )

    fig.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _render_dynamic_hbar(frame: pd.DataFrame, spec: ChartSpec, *, wide: bool = False) -> bytes | None:
    """Erstellt ein horizontales Balkendiagramm (Anzahl, Ø Sentiment oder Top-Duplikate)."""
    x_col = _resolve_col(spec.x_col, spec.dataset)
    if frame.empty:
        return None

    if x_col == "duplicate_content" and "content" in frame.columns:
        norm = frame["content"].map(_normalize_text)
        vc = norm[norm != ""].value_counts()
        dups = vc[vc > 1].head(spec.top_x)
        if dups.empty:
            return None
        items = []
        for n_txt, cnt in dups.items():
            orig = str(frame.loc[norm == n_txt, "content"].iloc[0]).strip()
            items.append((_short_label(orig, 36 if wide else 24), float(cnt)))
        is_sent = False
    elif x_col in frame.columns:
        s_clean = _clean_cat_series(frame[x_col], exclude_unknown=spec.exclude_unknown)
        if s_clean.empty:
            return None
        if spec.agg == "avg_sentiment" and "_sent_num" in frame.columns:
            sub = frame.loc[s_clean.index].copy()
            sub["_cat"] = s_clean
            counts = sub["_cat"].value_counts()
            valid_cats = counts[counts >= 3].head(spec.top_x).index
            if len(valid_cats) == 0:
                valid_cats = counts.head(spec.top_x).index
            means = sub[sub["_cat"].isin(valid_cats)].groupby("_cat")["_sent_num"].mean().sort_values(ascending=True)
            items = [(_short_label(k, 32 if wide else 23), float(v)) for k, v in means.items()]
            is_sent = True
        else:
            vc = s_clean.value_counts().head(spec.top_x)
            items = [(_short_label(k, 32 if wide else 23), float(v)) for k, v in vc.items()]
            is_sent = False
    else:
        return None

    if not items:
        return None
    items = list(reversed(items))
    labels = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(9.8, 4.35) if wide else (5.75, 4.05), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    if is_sent:
        colors = ["#DC2626" if v < 2.6 else ("#F59E0B" if v < 3.2 else "#059669") for v in vals]
        xlim = 5.4
    else:
        palette = ["#93C5FD", "#60A5FA", "#38BDF8", "#0EA5E9", "#3B82F6", "#2563EB", "#003781"]
        colors = [palette[min(len(palette) - 1, int(i * len(palette) / max(len(vals), 1)))] for i in range(len(vals))]
        xlim = (max(vals) or 1) * 1.25

    y = list(range(len(labels)))
    ax.barh(y, vals, color=colors, height=0.58, zorder=3)
    ax.set_xlim(0, xlim)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color="#0F172A", fontweight="medium")
    ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    if not is_sent:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fmt_int(v)))
    ax.tick_params(axis="x", labelsize=8.3, colors="#64748B", length=0)
    ax.tick_params(axis="y", length=0, pad=6)
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")

    for yi, val in zip(y, vals):
        lbl = f"Ø {_fmt_dec(val, 2)}" if is_sent else _fmt_int(val)
        ax.text(val + xlim * 0.02, yi, lbl, va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0F172A")

    fig.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _render_dynamic_stacked_hbar(frame: pd.DataFrame, spec: ChartSpec, *, wide: bool = False) -> bytes | None:
    """Erstellt ein horizontales gestapeltes Balkendiagramm (Kritisch 1–2 vs. Neutral/Positiv 3–5) auf beliebiger Spalte."""
    x_col = _resolve_col(spec.x_col, spec.dataset)
    if frame.empty or x_col not in frame.columns or "_sent_num" not in frame.columns:
        return _render_dynamic_hbar(frame, spec, wide=wide)

    s_clean = _clean_cat_series(frame[x_col], exclude_unknown=spec.exclude_unknown)
    if s_clean.empty:
        return None
    sub = frame.loc[s_clean.index].copy()
    sub["_cat"] = s_clean
    top_cats = sub["_cat"].value_counts().head(spec.top_x).index.tolist()
    if not top_cats:
        return None

    rows = []
    for cat in reversed(top_cats):
        g = sub[sub["_cat"] == cat]
        total = int(len(g))
        neg = int((g["_sent_num"] <= 2).sum())
        rows.append((_short_label(cat, 32 if wide else 23), total, neg))

    labels = [r[0] for r in rows]
    totals = [r[1] for r in rows]
    negs = [r[2] for r in rows]
    rest = [max(0, t - n) for t, n in zip(totals, negs)]

    fig, ax = plt.subplots(figsize=(9.8, 4.35) if wide else (5.75, 4.1), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    y = list(range(len(labels)))
    ax.barh(y, negs, color="#EF4444", height=0.58, label="Kritisch (1–2)", zorder=3)
    ax.barh(y, rest, left=negs, color="#2563EB", height=0.58, label="Neutral / Positiv (3–5)", zorder=3)

    max_val = max(totals) or 1
    ax.set_xlim(0, max_val * 1.32)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color="#0F172A", fontweight="medium")
    ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: _fmt_int(x)))
    ax.tick_params(axis="x", labelsize=8.2, colors="#64748B", length=0)
    ax.tick_params(axis="y", length=0, pad=6)
    for spine in ("top", "right", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")

    for yi, total, neg in zip(y, totals, negs):
        neg_pct = (neg / total * 100) if total else 0.0
        ax.text(
            total + max_val * 0.02,
            yi,
            f"{_fmt_int(total)} ({neg_pct:.0f}% neg.)",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
        )

    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.13), ncol=2, frameon=False, fontsize=8.5, labelcolor="#334155")
    fig.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _render_dynamic_donut(frame: pd.DataFrame, spec: ChartSpec) -> bytes | None:
    """Erstellt ein modernes Donut-Diagramm für beliebige Kategorien oder Stimmungsgruppen."""
    x_col = _resolve_col(spec.x_col, spec.dataset)
    if frame.empty or x_col not in frame.columns:
        return None

    if x_col == "sentiment_group":
        vc = frame["sentiment_group"].value_counts()
        order = ["Negativ (1–2)", "Neutral (3)", "Positiv (4–5)"]
        names = [k for k in order if int(vc.get(k, 0)) > 0]
        vals = [int(vc.get(k, 0)) for k in names]
        color_map = {"Negativ (1–2)": "#EF4444", "Neutral (3)": "#94A3B8", "Positiv (4–5)": "#10B981"}
        colors = [color_map[k] for k in names]
        avg_val = float(frame["_sent_num"].mean()) if "_sent_num" in frame.columns and frame["_sent_num"].notna().any() else None
        center_top = f"Ø {_fmt_dec(avg_val)}" if avg_val is not None else _fmt_int(sum(vals))
        center_sub = "Skala 1–5" if avg_val is not None else "Gesamt"
    else:
        s_clean = _clean_cat_series(frame[x_col], exclude_unknown=spec.exclude_unknown)
        if s_clean.empty:
            return None
        vc = s_clean.value_counts()
        top_n = min(spec.top_x, 5)
        head = vc.head(top_n)
        names = [_short_label(str(k), 22) for k in head.index]
        vals = [int(v) for v in head.values]
        rest = int(vc.iloc[top_n:].sum()) if len(vc) > top_n else 0
        if rest > 0:
            names.append("Weitere")
            vals.append(rest)
        palette = ["#003781", "#2563EB", "#00D084", "#0EA5E9", "#F59E0B", "#94A3B8"]
        colors = palette[: len(vals)]
        center_top = _fmt_int(sum(vals))
        center_sub = "Snippets" if spec.dataset == "csv2" else "Beiträge"

    total = sum(vals)
    if total == 0:
        return None

    fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    wedges, _ = ax.pie(
        vals,
        colors=colors,
        startangle=140,
        counterclock=False,
        wedgeprops={"width": 0.36, "edgecolor": "#FFFFFF", "linewidth": 2.4},
        radius=0.92,
    )
    ax.text(0, 0.08, center_top, ha="center", va="center", fontsize=16, fontweight="bold", color="#003781")
    ax.text(0, -0.15, center_sub, ha="center", va="center", fontsize=9.2, color="#64748B")

    legend_labels = [f"{name}: {_fmt_int(val)} ({_fmt_dec(val / total * 100, 1)}%)" for name, val in zip(names, vals)]
    ax.legend(
        wedges,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=1,
        frameon=False,
        fontsize=8.8,
        labelcolor="#1E293B",
        handlelength=1.1,
    )
    ax.set_aspect("equal")
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _render_dynamic_line(frame: pd.DataFrame, spec: ChartSpec, *, wide: bool = False) -> bytes | None:
    """Erstellt ein Zeitverlaufs-Diagramm (Anzahl oder Ø Sentiment pro Jahr/Monat, optional nach Serie)."""
    time_col = "month" if str(spec.x_col).lower() == "month" else "year"
    if frame.empty or time_col not in frame.columns:
        return None

    work = frame[frame[time_col].astype(str).str.strip() != ""].copy()
    if work.empty:
        return None

    fig, ax = plt.subplots(figsize=(10.2, 4.35) if wide else (5.75, 4.0), dpi=220)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    series_col = _resolve_col(spec.y_col, spec.dataset) if spec.y_col else None
    if series_col and series_col != time_col and series_col in work.columns:
        # Multi-Linien-Vergleich (z. B. Top-4 Nuancen oder Produkte über die Jahre)
        s_clean = _clean_cat_series(work[series_col], exclude_unknown=spec.exclude_unknown)
        work = work.loc[s_clean.index].copy()
        work["_ser"] = s_clean
        top_sers = work["_ser"].value_counts().head(min(spec.top_y, 4)).index.tolist()
        periods = sorted(work[time_col].unique().tolist())[-12:]
        if len(periods) < 2 or not top_sers:
            plt.close(fig)
            return None
        line_colors = ["#003781", "#00D084", "#EF4444", "#F59E0B"]
        x = list(range(len(periods)))
        for idx, ser_name in enumerate(top_sers):
            g = work[work["_ser"] == ser_name]
            if spec.agg == "avg_sentiment" and "_sent_num" in g.columns:
                vals = [float(g[g[time_col] == p]["_sent_num"].mean()) for p in periods]
            else:
                vc = g[time_col].value_counts()
                vals = [int(vc.get(p, 0)) for p in periods]
            ax.plot(
                x,
                vals,
                label=_short_label(ser_name, 22),
                color=line_colors[idx % len(line_colors)],
                linewidth=2.3,
                marker="o",
                markersize=5.2,
                zorder=4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(periods, fontsize=8.4, color="#1E293B", rotation=35 if len(periods) > 8 else 0)
        if spec.agg == "avg_sentiment":
            ax.set_ylim(1.0, 5.0)
        else:
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fmt_int(v)))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=min(len(top_sers), 4), frameon=False, fontsize=8.4)
    else:
        periods = sorted(work[time_col].unique().tolist())[-14:]
        if len(periods) < 2:
            plt.close(fig)
            return None
        x = list(range(len(periods)))
        if spec.agg == "avg_sentiment" and "_sent_num" in work.columns:
            vals = [float(work[work[time_col] == p]["_sent_num"].mean()) for p in periods]
            ax.set_ylim(1.0, 5.0)
            ax.axhline(3.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=1)
        else:
            vc = work[time_col].value_counts()
            vals = [int(vc.get(p, 0)) for p in periods]
            max_val = max(vals) or 1
            ax.set_ylim(0, max_val * 1.24)
            ax.fill_between(x, vals, color="#2563EB", alpha=0.14, zorder=2)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _fmt_int(v)))

        ax.plot(
            x,
            vals,
            color="#003781",
            linewidth=2.4,
            marker="o",
            markersize=6.2,
            markerfacecolor="#00D084",
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            zorder=4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(periods, fontsize=8.5, color="#1E293B", rotation=35 if len(periods) > 8 else 0)
        step = 1 if len(periods) <= 10 else 2
        max_v = max(v for v in vals if pd.notna(v)) or 1
        for xi, val in enumerate(vals):
            if pd.isna(val):
                continue
            if xi % step == 0 or xi == len(vals) - 1 or val == max_v:
                lbl = _fmt_dec(val, 2) if spec.agg == "avg_sentiment" else _fmt_int(val)
                offset = 0.14 if spec.agg == "avg_sentiment" else max_v * 0.035
                ax.text(xi, val + offset, lbl, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#003781")

    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8.3, colors="#64748B", length=0)
    ax.tick_params(axis="x", length=0, pad=5)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.tight_layout(pad=0.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _render_chart_from_spec(
    spec: ChartSpec,
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    *,
    topic_filter: str | None = None,
    wide: bool = False,
) -> bytes | None:
    """Dispatcher: bereitet die Daten auf und rendert den gewünschten Diagrammtyp."""
    frame = _prepare_frame(
        df1,
        df2,
        dataset=spec.dataset,
        only_relevant=spec.only_relevant,
        filter_col=spec.filter_col,
        filter_val=spec.filter_val,
        topic_filter=topic_filter,
    )
    if frame.empty:
        return None
    if spec.chart_type == "heatmap":
        return _render_dynamic_heatmap(frame, spec, wide=wide)
    if spec.chart_type == "bar":
        return _render_dynamic_bar(frame, spec, wide=wide)
    if spec.chart_type == "hbar":
        return _render_dynamic_hbar(frame, spec, wide=wide)
    if spec.chart_type == "stacked_hbar":
        return _render_dynamic_stacked_hbar(frame, spec, wide=wide)
    if spec.chart_type == "donut":
        return _render_dynamic_donut(frame, spec)
    if spec.chart_type == "line":
        return _render_dynamic_line(frame, spec, wide=wide)
    return None


# ---------------------------------------------------------------------------
# Intelligenter Deck-Planer (LLM + regelbasiertes Sicherheitsnetz)
# ---------------------------------------------------------------------------
DECK_PLANNER_PROMPT = """Du bist ein Senior-Präsentationsdesigner für SocAIlLens (Allianz Leben Social-Media-Analytics).
Entwirf eine MASSGESCHNEIDERTE PowerPoint-Struktur (`DeckPlan` JSON) genau passend zur Nutzerfrage und Antwort.

WICHTIGE REGELN:
- VERWENDE KEIN starres Standard-Schema! Jeder Folienaufbau muss exakt zur Fragestellung passen.
- Wenn der Nutzer eine **Heatmap** (oder Matrix / Kreuztabelle) anfordert, MUSS eine eigene großformatige `single_chart`-Folie mit `chart_type="heatmap"` enthalten sein (z. B. `x_col="theme_cluster"`, `y_col="nuance"` oder `x_col="product"`, `y_col="nuance"` oder `x_col="sentiment"`, `y_col="nuance"`).
- Verfügbare Diagrammtypen (`chart_type`):
  * `"heatmap"`: 2D-Matrix über `y_col` (Zeilen) × `x_col` (Spalten), `agg` = `"count"`, `"row_pct"` oder `"avg_sentiment"`. Ideal auf `layout="single_chart"`!
  * `"bar"`: vertikales Balkendiagramm (`sentiment`, `year`, `platform`, `post_type`, ...).
  * `"hbar"`: horizontales Balkendiagramm (`nuance`, `theme_cluster`, `product`, `intent`, `feedback_context`, `community`, `duplicate_content`), `agg` = `"count"` oder `"avg_sentiment"`.
  * `"stacked_hbar"`: gestapelte Balken Kritisch (1–2) vs. Neutral/Positiv (3–5) für jede CSV-2-Spalte (`nuance`, `theme_cluster`, `product`, `intent`, `feedback_context`, `platform`).
  * `"donut"`: Anteils-Donut (`sentiment_group`, `nuance`, `feedback_context`, `platform`, `post_type`, `intent`).
  * `"line"`: Zeitverlauf (`x_col="year"` oder `"month"`, optional `y_col` für Multi-Linien-Vergleich, `agg="count"` oder `"avg_sentiment"`).
- Verfügbare Layouts (`layout`): `"summary"`, `"single_chart"`, `"two_charts"`, `"chart_and_insights"`, `"table"`, `"recommendations"`.
- Verfügbare Spalten:
  * CSV 2 (`dataset="csv2"`): `nuance`, `theme_cluster`, `product`, `sentiment`, `sentiment_group`, `intent`, `feedback_context`, `platform`, `community`, `post_type`, `year`, `month`, `analysis_model`.
  * CSV 1 (`dataset="csv1"`): `year`, `month`, `platform`, `community`, `post_type`, `user`, `topic`, `duplicate_content`.
- Plane 3 bis 5 prägnante, visuell abwechslungsreiche Folien (beginnend mit `"summary"`, gefolgt von 1–3 maßgeschneiderten Diagramm-/Tabellen-Folien, und am Ende `"recommendations"` NUR wenn `has_recommendations=true`).
- Wähle 4 zur Frage passende `cover_kpis`.
- Gib AUSSCHLIESSLICH valides JSON gemäß Schema zurück (kein Markdown, kein Text davor/danach).
"""


def _heuristic_deck_plan(
    question: str,
    msg: dict[str, Any],
    *,
    topic_filter: str | None = None,
) -> DeckPlan:
    """Deterministischer, stark fragenabhängiger Deck-Planer (Offline- & Sicherheits-Fallback)."""
    q = (question or "").casefold()
    has_recs = bool(msg.get("recommendations"))
    findings = [str(f).strip() for f in (msg.get("key_findings") or []) if str(f).strip()]

    wants_heatmap = any(w in q for w in ("heatmap", "heat map", "matrix", "kreuztabelle", "korrelation"))
    wants_nuance = any(w in q for w in ("nuance", "tonalität", "tonalitaet", "emotion", "sarkasmus", "frustration", "skepsis"))
    wants_product = any(w in q for w in ("produkt", "investflex", "indexselect", "perspektive", "fourmore", "komfortdynamik", "tarif"))
    wants_theme = any(w in q for w in ("thema", "themen", "cluster", "beratung", "transparenz", "service"))
    wants_trend = any(w in q for w in ("zeit", "jahr", "trend", "verlauf", "entwicklung", "2016", "2020", "2023", "2024", "2025", "2026"))
    wants_dup = any(w in q for w in ("duplikat", "inhaltsgleich", "doppelt", "copy-paste", "identisch"))
    wants_faq = any(w in q for w in ("faq", "kundenfrag", "häufige frag", "website"))
    wants_platform = any(w in q for w in ("plattform", "reddit", "kununu", "finanztip", "community"))
    wants_context = any(w in q for w in ("mitarbeiter", "kundenfeedback", "bewerber", "kontext", "feedback_context"))
    wants_intent = any(w in q for w in ("intent", "absicht", "kritik", "lob", "empfehlung", "erfahrungsbericht"))
    wants_compare = any(w in q for w in ("vergleich", "gegenüber", "vs", "unterschied"))

    slides: list[SlidePlan] = [
        SlidePlan(
            layout="summary",
            eyebrow="Executive Summary",
            title="Zusammenfassung & wichtigste Erkenntnisse",
            insights=findings[:5],
        )
    ]

    cover_kpis = [
        KpiSpec(label="Beiträge (CSV 1)", metric="total_posts", dataset="csv1"),
        KpiSpec(label="Snippets (CSV 2)", metric="total_snippets", dataset="csv2"),
        KpiSpec(label="Ø Sentiment", metric="avg_sentiment", dataset="csv2"),
        KpiSpec(label="Kritik-Anteil", metric="negative_share", dataset="csv2"),
    ]

    # 1. Spezialfall: Heatmap / Nuancen-Heatmap (z. B. "Heatmap der Nuance")
    if wants_heatmap or wants_nuance:
        if wants_nuance:
            cover_kpis = [
                KpiSpec(label="Häufigste Nuance", metric="top_value", column="nuance", dataset="csv2"),
                KpiSpec(label="Verschiedene Nuancen", metric="unique_count", column="nuance", dataset="csv2"),
                KpiSpec(label="Analysierte Snippets", metric="total_snippets", dataset="csv2"),
                KpiSpec(label="Ø Sentiment", metric="avg_sentiment", dataset="csv2"),
            ]
        # Achsen intelligent aus der Frage ableiten
        if wants_nuance and wants_product:
            hm_y, hm_x = "nuance", "product"
            hm_title = "Heatmap: Nuancen nach Produkt"
            hm2_x, hm2_title = "theme_cluster", "Heatmap: Nuancen nach Themencluster"
        elif wants_nuance and wants_platform:
            hm_y, hm_x = "nuance", "platform"
            hm_title = "Heatmap: Nuancen nach Plattform"
            hm2_x, hm2_title = "theme_cluster", "Heatmap: Nuancen nach Themencluster"
        elif wants_nuance and wants_trend:
            hm_y, hm_x = "nuance", "year"
            hm_title = "Heatmap: Entwicklung der Nuancen nach Jahr"
            hm2_x, hm2_title = "theme_cluster", "Heatmap: Nuancen nach Themencluster"
        elif wants_nuance:
            hm_y, hm_x = "nuance", "theme_cluster"
            hm_title = "Heatmap: Nuancen nach Themencluster"
            hm2_x, hm2_title = "sentiment", "Heatmap: Nuancen nach Sentiment-Stufe (1–5)"
        elif wants_product and wants_theme:
            hm_y, hm_x = "theme_cluster", "product"
            hm_title = "Heatmap: Themencluster nach Produkt"
            hm2_x, hm2_title = "sentiment", "Heatmap: Themencluster nach Sentiment-Stufe"
        else:
            hm_y, hm_x = "theme_cluster", "nuance"
            hm_title = "Heatmap: Themencluster × Nuancen"
            hm2_x, hm2_title = "product", "Heatmap: Themencluster × Produkte"

        slides.append(
            SlidePlan(
                layout="single_chart",
                eyebrow="Heatmap-Analyse",
                title=hm_title,
                charts=[
                    ChartSpec(
                        chart_type="heatmap",
                        dataset="csv2",
                        title=hm_title,
                        subtitle="Häufigkeit relevanter Snippets je Kombination (CSV 2)",
                        x_col=hm_x,
                        y_col=hm_y,
                        agg="count",
                        top_x=7,
                        top_y=8,
                    )
                ],
            )
        )
        if wants_nuance:
            slides.append(
                SlidePlan(
                    layout="two_charts",
                    eyebrow="Nuancen im Detail",
                    title="Verteilung, Tonalität & Stimmung je Nuance",
                    charts=[
                        ChartSpec(
                            chart_type="stacked_hbar",
                            dataset="csv2",
                            title="Top Nuancen (Gesamt & Kritik-Anteil)",
                            subtitle="Kritisch (1–2) vs. Neutral / Positiv (3–5)",
                            x_col="nuance",
                            top_x=8,
                        ),
                        ChartSpec(
                            chart_type="heatmap" if hm2_x == "sentiment" else "hbar",
                            dataset="csv2",
                            title=hm2_title if hm2_x == "sentiment" else "Ø Sentiment nach Nuance",
                            subtitle="Verteilung über Skala 1–5" if hm2_x == "sentiment" else "Durchschnittliche Bewertung (1–5)",
                            x_col="sentiment" if hm2_x == "sentiment" else "nuance",
                            y_col="nuance" if hm2_x == "sentiment" else None,
                            agg="count" if hm2_x == "sentiment" else "avg_sentiment",
                            top_x=5 if hm2_x == "sentiment" else 8,
                            top_y=8,
                        ),
                    ],
                )
            )
        else:
            slides.append(
                SlidePlan(
                    layout="single_chart",
                    eyebrow="Vertiefung",
                    title=hm2_title,
                    charts=[
                        ChartSpec(
                            chart_type="heatmap",
                            dataset="csv2",
                            title=hm2_title,
                            subtitle="Ø Sentiment je Kombination (1–5)" if hm2_x != "sentiment" else "Snippet-Verteilung (CSV 2)",
                            x_col=hm2_x,
                            y_col=hm_y,
                            agg="avg_sentiment" if hm2_x != "sentiment" else "count",
                            top_x=7,
                            top_y=8,
                        )
                    ],
                )
            )

    # 2. Spezialfall: Duplikat-Analyse (CSV 1)
    elif wants_dup:
        cover_kpis = [
            KpiSpec(label="Rohbeiträge (CSV 1)", metric="total_posts", dataset="csv1"),
            KpiSpec(label="Inhaltsgleiche Zeilen", metric="duplicate_rows", dataset="csv1"),
            KpiSpec(label="Plattformen", metric="unique_count", column="platform", dataset="csv1"),
            KpiSpec(label="Snippets (CSV 2)", metric="total_snippets", dataset="csv2"),
        ]
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow="Duplikat-Analyse",
                title="Häufigste inhaltsgleiche Beiträge in CSV 1",
                charts=[
                    ChartSpec(
                        chart_type="hbar",
                        dataset="csv1",
                        title="Top wiederholte Inhalte (CSV 1)",
                        subtitle="Normalisiert inhaltsgleiche Texte",
                        x_col="duplicate_content",
                        top_x=8,
                    ),
                    ChartSpec(
                        chart_type="donut",
                        dataset="csv1",
                        title="Verteilung nach Beitragstyp",
                        subtitle="Ausgangsposts vs. Antworten in CSV 1",
                        x_col="post_type",
                        top_x=5,
                    ),
                ],
            )
        )
        slides.append(
            SlidePlan(
                layout="table",
                eyebrow="Detailtabelle",
                title="Übersicht der häufigsten Duplikat-Gruppen",
                table=TableSpec(source="duplicates", dataset="csv1", title="Top inhaltsgleiche Beiträge", max_rows=8),
            )
        )

    # 3. Spezialfall: Zeitverlauf / Trend
    elif wants_trend:
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow="Zeitliche Entwicklung",
                title="Beitrags- & Stimmungsverlauf über die Jahre",
                charts=[
                    ChartSpec(
                        chart_type="line",
                        dataset="csv1",
                        title="Beitragsentwicklung pro Jahr (CSV 1)",
                        subtitle="Anzahl erfasster Social-Media-Beiträge",
                        x_col="year",
                        agg="count",
                    ),
                    ChartSpec(
                        chart_type="line",
                        dataset="csv2",
                        title="Ø Sentiment-Entwicklung pro Jahr (CSV 2)",
                        subtitle="Durchschnittliche Stimmung (Skala 1–5)",
                        x_col="year",
                        agg="avg_sentiment",
                    ),
                ],
            )
        )
        slides.append(
            SlidePlan(
                layout="single_chart",
                eyebrow="Themen im Zeitverlauf",
                title="Top-Themencluster nach Jahr",
                charts=[
                    ChartSpec(
                        chart_type="line",
                        dataset="csv2",
                        title="Entwicklung der wichtigsten Themencluster",
                        subtitle="Jährliches Snippet-Volumen (Top 4 Cluster)",
                        x_col="year",
                        y_col="theme_cluster",
                        agg="count",
                        top_y=4,
                    )
                ],
            )
        )

    # 4. Spezialfall: FAQ & Kundenfragen
    elif wants_faq:
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow="Kundenfragen-Analyse",
                title="Wo entstehen die meisten Rückfragen?",
                charts=[
                    ChartSpec(
                        chart_type="hbar",
                        dataset="csv2",
                        title="Themen mit den meisten Kundenfragen",
                        subtitle="Gefiltert auf Intent 'Frage'",
                        x_col="theme_cluster",
                        filter_col="intent",
                        filter_val="Frage",
                        top_x=7,
                    ),
                    ChartSpec(
                        chart_type="hbar",
                        dataset="csv2",
                        title="Produkte mit hohem Klärungsbedarf",
                        subtitle="Gefiltert auf Intent 'Frage'",
                        x_col="product",
                        filter_col="intent",
                        filter_val="Frage",
                        top_x=7,
                    ),
                ],
            )
        )
        slides.append(
            SlidePlan(
                layout="table",
                eyebrow="FAQ-Katalog",
                title="Wiederkehrende Kundenfragen aus der Praxis",
                table=TableSpec(source="faq", dataset="csv2", title="Häufige Kundenfragen", max_rows=7),
            )
        )

    # 5. Spezialfall: Produktvergleich / Produktfokus
    elif wants_product or wants_compare:
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow="Produktanalyse",
                title="Produktvolumen, Kritik-Anteil & Ø Sentiment",
                charts=[
                    ChartSpec(
                        chart_type="stacked_hbar",
                        dataset="csv2",
                        title="Top Produkte (Gesamt & Kritik-Anteil)",
                        subtitle="Kritisch (1–2) vs. Neutral / Positiv (3–5)",
                        x_col="product",
                        top_x=7,
                    ),
                    ChartSpec(
                        chart_type="hbar",
                        dataset="csv2",
                        title="Ø Sentiment nach Produkt (Skala 1–5)",
                        subtitle="Vergleich der durchschnittlichen Bewertung",
                        x_col="product",
                        agg="avg_sentiment",
                        top_x=7,
                    ),
                ],
            )
        )
        slides.append(
            SlidePlan(
                layout="single_chart",
                eyebrow="Kreuzanalyse",
                title="Heatmap: Produkte × Themencluster",
                charts=[
                    ChartSpec(
                        chart_type="heatmap",
                        dataset="csv2",
                        title="Heatmap: Produkte × Themencluster",
                        subtitle="Welche Themen dominieren bei welchem Produkt?",
                        x_col="theme_cluster",
                        y_col="product",
                        agg="count",
                        top_x=6,
                        top_y=7,
                    )
                ],
            )
        )

    # 6. Spezialfall: Plattformen / Feedback-Kontext
    elif wants_platform or wants_context:
        main_col = "platform" if wants_platform else "feedback_context"
        main_label = "Plattform" if wants_platform else "Feedback-Kontext"
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow=f"{main_label}-Analyse",
                title=f"Verteilung & Stimmung nach {main_label}",
                charts=[
                    ChartSpec(
                        chart_type="donut",
                        dataset="csv2",
                        title=f"Anteile nach {main_label}",
                        subtitle="Snippet-Verteilung (CSV 2)",
                        x_col=main_col,
                        top_x=5,
                    ),
                    ChartSpec(
                        chart_type="stacked_hbar",
                        dataset="csv2",
                        title=f"Kritik-Anteil nach {main_label}",
                        subtitle="Kritisch (1–2) vs. Neutral / Positiv (3–5)",
                        x_col=main_col,
                        top_x=6,
                    ),
                ],
            )
        )
        slides.append(
            SlidePlan(
                layout="single_chart",
                eyebrow="Tiefenanalyse",
                title=f"Heatmap: Themencluster nach {main_label}",
                charts=[
                    ChartSpec(
                        chart_type="heatmap",
                        dataset="csv2",
                        title=f"Themencluster × {main_label}",
                        subtitle="Schwerpunktthemen je Kanal/Zielgruppe",
                        x_col=main_col,
                        y_col="theme_cluster",
                        agg="count",
                        top_x=5,
                        top_y=7,
                    )
                ],
            )
        )

    # 7. Allgemeiner Überblick / Themenanalyse / Marketing
    else:
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow="Stimmungsbild",
                title="Sentiment-Verteilung & Stimmungsgruppen",
                charts=[
                    ChartSpec(
                        chart_type="bar",
                        dataset="csv2",
                        title="Sentiment-Verteilung (Skala 1–5)",
                        subtitle="Relevante Snippets (CSV 2)",
                        x_col="sentiment",
                    ),
                    ChartSpec(
                        chart_type="donut",
                        dataset="csv2",
                        title="Stimmungsgruppen im Überblick",
                        subtitle="Negativ vs. Neutral vs. Positiv",
                        x_col="sentiment_group",
                    ),
                ],
            )
        )
        slides.append(
            SlidePlan(
                layout="two_charts",
                eyebrow="Schwerpunkte",
                title="Top Themencluster & Produkte im Vergleich" if not wants_intent else "Themencluster & Nutzerabsichten",
                charts=[
                    ChartSpec(
                        chart_type="stacked_hbar",
                        dataset="csv2",
                        title="Top Themencluster (Gesamt & Kritik)",
                        subtitle="Sortiert nach Snippet-Volumen",
                        x_col="theme_cluster",
                        top_x=7,
                    ),
                    ChartSpec(
                        chart_type="hbar" if wants_intent else "stacked_hbar",
                        dataset="csv2",
                        title="Häufigste Kommunikationsabsichten" if wants_intent else "Top Produkte (Gesamt & Kritik)",
                        subtitle="Klassifizierte Intents" if wants_intent else "Meistdiskutierte Produkte",
                        x_col="intent" if wants_intent else "product",
                        top_x=7,
                    ),
                ],
            )
        )

    if has_recs:
        slides.append(
            SlidePlan(
                layout="recommendations",
                eyebrow="Maßnahmenplan",
                title="Priorisierte Handlungsempfehlungen",
            )
        )

    clean_q = (question or "Social-Media-Auswertung").strip()
    subtitle = (
        f"Fokus-Thema: {topic_filter}  ·  Allianz Leben Social-Media-Monitoring"
        if topic_filter
        else "Allianz Leben · Fragenbasierte KI- & Datenauswertung"
    )
    return DeckPlan(
        deck_title=clean_q,
        deck_subtitle=subtitle,
        cover_kpis=cover_kpis,
        slides=slides,
    )


def _call_fast_llm_deck_planner(
    question: str,
    msg: dict[str, Any],
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    *,
    topic_filter: str | None = None,
) -> DeckPlan | None:
    """Lässt ein schnelles LLM (Gemini → Groq → Blablador) einen maßgeschneiderten DeckPlan entwerfen."""
    try:
        from agents.analysis_agent.providers import configured_clients

        clients = configured_clients(None)
    except Exception:
        return None

    # Kompaktes Datenschema + Beispielwerte für den Deck-Designer
    schema_hint: dict[str, Any] = {
        "csv1_rows": int(len(df1)),
        "csv2_rows": int(len(df2)),
        "topic_filter": topic_filter or "",
        "has_recommendations": bool(msg.get("recommendations")),
        "top_values": {},
    }
    if not df2.empty:
        for col in ("nuance", "theme_cluster", "product", "intent", "feedback_context", "platform"):
            if col in df2.columns:
                schema_hint["top_values"][col] = (
                    _clean_cat_series(df2[col]).value_counts().head(6).index.tolist()
                )

    user_payload = {
        "question": question,
        "answer_excerpt": str(msg.get("content", ""))[:1200],
        "key_findings": (msg.get("key_findings") or [])[:5],
        "schema": schema_hint,
        "json_schema": DeckPlan.model_json_schema(),
    }
    prompt_text = (
        DECK_PLANNER_PROMPT
        + "\nINPUT:\n"
        + json.dumps(user_payload, ensure_ascii=False)
    )

    # Nur bis zu 3 schnelle Slots probieren (keine lange Wartezeit beim Download-Klick)
    for client in clients[:3]:
        try:
            raw_text = ""
            if client.name.lower() == "gemini":
                from google import genai
                from google.genai import types

                gclient = genai.Client(api_key=client.api_key)
                resp = gclient.models.generate_content(
                    model=client.model,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                raw_text = (resp.text or "").strip()
            else:
                req = Request(
                    client.base_url.rstrip("/") + "/chat/completions",
                    data=json.dumps(
                        {
                            "model": client.model,
                            "temperature": 0.1,
                            "messages": [{"role": "user", "content": prompt_text}],
                        }
                    ).encode("utf-8"),
                    headers={
                        "User-Agent": "SocAIlLens pptx-planner",
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {client.api_key}",
                    },
                    method="POST",
                )
                with urlopen(req, timeout=18) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                raw_text = str(body["choices"][0]["message"]["content"]).strip()

            cleaned = raw_text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            start, end = cleaned.find("{"), cleaned.rfind("}") + 1
            if start != -1 and end > start:
                cleaned = cleaned[start:end]
            plan = DeckPlan.model_validate_json(cleaned)
            if plan.slides:
                return plan
        except (HTTPError, URLError, Exception):
            continue
    return None


def plan_pptx_deck(
    question: str,
    msg: dict[str, Any],
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    *,
    topic_filter: str | None = None,
    use_llm: bool = True,
) -> DeckPlan:
    """Erstellt einen maßgeschneiderten DeckPlan (LLM mit deterministischem Sicherheitsnetz)."""
    fallback = _heuristic_deck_plan(question, msg, topic_filter=topic_filter)
    if not use_llm:
        return fallback

    llm_plan = _call_fast_llm_deck_planner(question, msg, df1, df2, topic_filter=topic_filter)
    if llm_plan is None:
        return fallback

    # Sicherheitsnetz: explizit gewünschte Heatmap immer sicherstellen
    q_low = (question or "").casefold()
    wants_heatmap = any(w in q_low for w in ("heatmap", "heat map", "matrix", "kreuztabelle"))
    has_heatmap = any(
        c.chart_type == "heatmap" for s in llm_plan.slides for c in s.charts
    )
    slides = list(llm_plan.slides)
    if wants_heatmap and not has_heatmap:
        fb_hm = next((s for s in fallback.slides if any(c.chart_type == "heatmap" for c in s.charts)), None)
        if fb_hm is not None:
            insert_pos = 1 if slides and slides[0].layout == "summary" else 0
            slides.insert(insert_pos, fb_hm)

    # Sicherstellen, dass Summary vorhanden ist und Recommendations nur bei vorhandenen Empfehlungen kommen
    if not any(s.layout == "summary" for s in slides):
        slides.insert(0, fallback.slides[0])
    has_recs = bool(msg.get("recommendations"))
    slides = [s for s in slides if s.layout != "recommendations"]
    if has_recs:
        slides.append(
            SlidePlan(layout="recommendations", eyebrow="Maßnahmenplan", title="Priorisierte Handlungsempfehlungen")
        )

    return llm_plan.model_copy(
        update={
            "cover_kpis": llm_plan.cover_kpis or fallback.cover_kpis,
            "slides": slides[:6],
        }
    )


# ---------------------------------------------------------------------------
# KPI- & Tabellen-Auflösung auf realen DataFrames
# ---------------------------------------------------------------------------
def _resolve_kpi_value(
    spec: KpiSpec,
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    analytics: dict[str, Any],
) -> tuple[str, str]:
    """Berechnet (Hauptwert, Untertitel) für eine dynamische KPI-Karte."""
    total_posts = int(analytics.get("csv1_total_posts", len(df1)))
    total_snippets = int(analytics.get("csv2_total_snippets", len(df2)))
    classified = int(analytics.get("csv2_classified_posts", 0))
    avg_sent = analytics.get("sentiment_avg_1_to_5")
    groups = analytics.get("sentiment_groups") or {}
    neg_cnt = int(groups.get("negative_1_2", 0))
    neu_cnt = int(groups.get("neutral_3", 0))
    pos_cnt = int(groups.get("positive_4_5", 0))
    sent_total = neg_cnt + neu_cnt + pos_cnt

    m = spec.metric
    if m == "total_posts":
        return _fmt_int(total_posts) if total_posts else "–", f"{_fmt_int(classified)} klassifiziert" if classified else ""
    if m == "total_snippets":
        rel = int(analytics.get("csv2_relevant_snippets", 0))
        return _fmt_int(total_snippets) if total_snippets else "–", f"{_fmt_int(rel)} relevant" if rel else ""
    if m == "avg_sentiment":
        sub = f"Positiv: {_fmt_dec(pos_cnt / sent_total * 100, 1)}%" if sent_total else ""
        return (f"{_fmt_dec(avg_sent)} / 5" if avg_sent is not None else "–"), sub
    if m == "negative_share":
        pct = f"{_fmt_dec(neg_cnt / sent_total * 100, 1)}%" if sent_total else "–"
        return pct, f"{_fmt_int(neg_cnt)} Snippets (1–2)" if sent_total else ""
    if m == "positive_share":
        pct = f"{_fmt_dec(pos_cnt / sent_total * 100, 1)}%" if sent_total else "–"
        return pct, f"{_fmt_int(pos_cnt)} Snippets (4–5)" if sent_total else ""
    if m == "duplicate_rows":
        dups = analytics.get("csv1_duplicates") or {}
        d_rows = int(dups.get("normalized_content_duplicate_rows", 0))
        d_grps = int(dups.get("normalized_content_duplicate_groups", 0))
        return _fmt_int(d_rows), f"{d_grps} Textgruppen" if d_grps else ""

    frame = df2 if (spec.dataset == "csv2" and not df2.empty) else df1
    col = _resolve_col(spec.column, spec.dataset)
    if not frame.empty and col in frame.columns:
        s_clean = _clean_cat_series(frame[col])
        if m == "top_value" and not s_clean.empty:
            vc = s_clean.value_counts()
            return _short_label(str(vc.index[0]), 18), f"{_fmt_int(int(vc.iloc[0]))} Nennungen"
        if m == "unique_count":
            return _fmt_int(int(s_clean.nunique())), f"Spalte: {col}"
    return "–", ""


def _build_table_data(
    spec: TableSpec,
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    analytics: dict[str, Any],
    *,
    topic_filter: str | None = None,
) -> tuple[list[str], list[list[str]]]:
    """Erzeugt (Spaltenköpfe, Zeilen) für eine datengetriebene PowerPoint-Tabelle."""
    if spec.source == "duplicates":
        dups = (analytics.get("csv1_duplicates") or {}).get("top_duplicate_contents") or []
        if not dups and not df1.empty and "content" in df1.columns:
            norm = df1["content"].map(_normalize_text)
            vc = norm[norm != ""].value_counts()
            rows = []
            for n_txt, cnt in vc[vc > 1].head(spec.max_rows).items():
                grp = df1[norm == n_txt]
                rows.append([
                    _fmt_int(int(cnt)),
                    _fmt_int(int(grp["user"].nunique())) if "user" in grp.columns else "–",
                    _short_label(str(grp["content"].iloc[0]), 72),
                    ", ".join(grp["post_id"].head(3).tolist()) if "post_id" in grp.columns else "",
                ])
            return ["Anzahl", "Nutzer", "Inhalt (Vorschau)", "Beispiel-IDs"], rows
        rows = [
            [
                _fmt_int(int(g.get("count", 0))),
                _fmt_int(int(g.get("unique_users", 0))),
                _short_label(str(g.get("content_preview", "")), 72),
                ", ".join(g.get("sample_post_ids", [])[:3]),
            ]
            for g in dups[: spec.max_rows]
        ]
        return ["Anzahl", "Nutzer", "Inhalt (Vorschau)", "Beispiel-IDs"], rows

    if spec.source == "faq":
        qs = analytics.get("top_customer_questions") or []
        rows = [
            [
                str(q.get("post_id", "")),
                _short_label(str(q.get("product") or "Allgemein"), 22),
                _short_label(str(q.get("theme_cluster") or ""), 24),
                _short_label(str(q.get("question_snippet", "")), 68),
            ]
            for q in qs[: spec.max_rows]
        ]
        return ["Post-ID", "Produkt", "Themencluster", "Kundenfrage / Snippet"], rows

    frame = _prepare_frame(
        df1, df2, dataset=spec.dataset, filter_col=spec.filter_col, filter_val=spec.filter_val, topic_filter=topic_filter
    )
    x_col = _resolve_col(spec.x_col, spec.dataset)
    if frame.empty or x_col not in frame.columns:
        return [], []

    s_clean = _clean_cat_series(frame[x_col])
    if s_clean.empty:
        return [], []
    sub = frame.loc[s_clean.index].copy()
    sub["_cat"] = s_clean
    vc = sub["_cat"].value_counts().head(spec.max_rows)
    total = int(len(sub)) or 1
    rows = []
    has_sent = "_sent_num" in sub.columns
    for cat, cnt in vc.items():
        g = sub[sub["_cat"] == cat]
        row = [_short_label(str(cat), 36), _fmt_int(int(cnt)), f"{_fmt_dec(cnt / total * 100, 1)}%"]
        if has_sent:
            avg_s = g["_sent_num"].mean()
            neg_p = (g["_sent_num"] <= 2).mean() * 100
            row.extend([_fmt_dec(float(avg_s), 2) if pd.notna(avg_s) else "–", f"{_fmt_dec(float(neg_p), 1)}%"])
        rows.append(row)
    headers = [x_col, "Anzahl", "Anteil"] + (["Ø Sentiment", "Kritik (1–2)"] if has_sent else [])
    return headers, rows


# ---------------------------------------------------------------------------
# Hauptfunktion: Flexibles Executive PowerPoint Deck (16:9)
# ---------------------------------------------------------------------------
def build_executive_pptx(
    question: str,
    msg: dict[str, Any],
    analytics: dict[str, Any] | None = None,
    *,
    df1: pd.DataFrame | None = None,
    df2: pd.DataFrame | None = None,
    use_llm_planner: bool = True,
) -> bytes:
    """Erstellt eine vollständig auf die Nutzerfrage zugeschnittene 16:9-PowerPoint-Präsentation."""
    from PIL import Image
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.lang import MSO_LANGUAGE_ID
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt

    # Live-Daten laden, falls nicht übergeben
    if df1 is None or df2 is None:
        from agents.advisory_agent.advisory_agent import _load_csv1_df, _load_csv2_df
        from agents.analysis_agent.csv_io import DEFAULT_INPUT, DEFAULT_OUTPUT

        df1 = df1 if df1 is not None else _load_csv1_df(DEFAULT_INPUT)
        df2 = df2 if df2 is not None else _load_csv2_df(DEFAULT_OUTPUT)

    stats = analytics or {}
    topic_filter = str(stats.get("topic_filter") or "").strip() or None

    # Fragenabhängigen Deck-Plan erstellen
    deck_plan = plan_pptx_deck(
        question, msg, df1, df2, topic_filter=topic_filter, use_llm=use_llm_planner
    )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SocAIlLens / Allianz Farbpalette
    NAVY = RGBColor(0x00, 0x37, 0x81)
    NAVY_DARK = RGBColor(0x00, 0x24, 0x5A)
    BLUE = RGBColor(0x25, 0x63, 0xEB)
    CYAN = RGBColor(0x0E, 0xA5, 0xE9)
    BRAND_GREEN = RGBColor(0x00, 0xD0, 0x84)
    BG_LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    BORDER = RGBColor(0xDC, 0xE4, 0xF0)
    ZEBRA = RGBColor(0xF8, 0xFA, 0xFC)
    DARK = RGBColor(0x0F, 0x17, 0x2A)
    MUTED = RGBColor(0x47, 0x55, 0x69)
    SOFT = RGBColor(0x64, 0x74, 0x8B)
    RED = RGBColor(0xDC, 0x26, 0x26)
    RED_BG = RGBColor(0xFE, 0xE2, 0xE2)
    AMBER = RGBColor(0xD9, 0x77, 0x06)
    AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
    GREEN = RGBColor(0x05, 0x96, 0x69)
    GREEN_BG = RGBColor(0xD1, 0xFA, 0xE5)
    BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
    FONT = "Calibri"
    today_str = datetime.now().strftime("%d.%m.%Y")

    def _style_run(run, size: float, color: RGBColor, *, bold: bool = False) -> None:
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.language_id = MSO_LANGUAGE_ID.GERMAN

    def _add_rect(slide, x, y, w, h, fill_rgb: RGBColor, *, border_rgb: RGBColor | None = None, rounded: bool = False):
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
        if rounded:
            shape.adjustments[0] = 0.04
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_rgb
        if border_rgb is not None:
            shape.line.color.rgb = border_rgb
            shape.line.width = Pt(1.0)
        else:
            shape.line.fill.background()
        return shape

    def _add_text(
        slide, x, y, w, h, text: str, size: float, color: RGBColor,
        *, bold: bool = False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
    ):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = valign
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        _style_run(run, size, color, bold=bold)
        return tb

    def _setup_slide(eyebrow: str, title: str):
        slide = prs.slides.add_slide(blank)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = BG_LIGHT
        _add_rect(slide, 0, 0, 9.6, 0.09, NAVY)
        _add_rect(slide, 9.6, 0, 3.733, 0.09, BRAND_GREEN)
        _add_text(slide, 0.65, 0.24, 10.0, 0.26, eyebrow.upper(), 9.5, BLUE, bold=True)
        _add_text(slide, 0.65, 0.48, 12.0, 0.52, _short_label(title, 78), 22, NAVY, bold=True)
        return slide

    def _add_kpi_card(slide, x, y, w, h, label: str, value: str, sub: str, accent: RGBColor):
        _add_rect(slide, x, y, w, h, WHITE, border_rgb=BORDER, rounded=True)
        _add_rect(slide, x + 0.16, y + 0.02, w - 0.32, 0.055, accent)
        _add_text(slide, x + 0.18, y + 0.14, w - 0.36, 0.26, _short_label(label.upper(), 24), 8.5, SOFT, bold=True)
        val_font = 21 if len(value) <= 10 else (16.5 if len(value) <= 16 else 13.5)
        _add_text(slide, x + 0.18, y + 0.38, w - 0.36, 0.46, value, val_font, DARK, bold=True)
        if sub:
            _add_text(slide, x + 0.18, y + 0.85, w - 0.36, 0.24, _short_label(sub, 30), 8.6, MUTED)

    def _add_chart_card(slide, x, y, w, h, card_title: str, subtitle: str, png_bytes: bytes):
        _add_rect(slide, x, y, w, h, WHITE, border_rgb=BORDER, rounded=True)
        _add_text(slide, x + 0.22, y + 0.15, w - 0.44, 0.34, _short_label(card_title, 65), 13.5, NAVY, bold=True)
        if subtitle:
            _add_text(slide, x + 0.22, y + 0.46, w - 0.44, 0.26, _short_label(subtitle, 85), 9.2, SOFT)
        box_x = x + 0.16
        box_y = y + (0.80 if subtitle else 0.56)
        box_w = w - 0.32
        box_h = h - (0.96 if subtitle else 0.72)

        with Image.open(io.BytesIO(png_bytes)) as im:
            img_w, img_h = im.size
        ratio = img_w / max(img_h, 1)
        if box_w / max(box_h, 0.01) > ratio:
            draw_h = box_h
            draw_w = draw_h * ratio
        else:
            draw_w = box_w
            draw_h = draw_w / ratio
        draw_x = box_x + (box_w - draw_w) / 2
        draw_y = box_y + (box_h - draw_h) / 2
        slide.shapes.add_picture(
            io.BytesIO(png_bytes),
            Inches(draw_x),
            Inches(draw_y),
            width=Inches(draw_w),
            height=Inches(draw_h),
        )

    # Dynamische KPIs auflösen
    resolved_kpis: list[tuple[str, str, str, RGBColor]] = []
    kpi_accents = [BRAND_GREEN, BLUE, CYAN, AMBER]
    for idx, kspec in enumerate(deck_plan.cover_kpis[:4]):
        val_str, sub_str = _resolve_kpi_value(kspec, df1, df2, stats)
        acc = RED if kspec.metric == "negative_share" else kpi_accents[idx % len(kpi_accents)]
        resolved_kpis.append((kspec.label, val_str, sub_str, acc))

    # ==================================================================
    # FOLIE 1: Executive Cover (SocAIlLens Branding + dynamische KPIs)
    # ==================================================================
    slide1 = prs.slides.add_slide(blank)
    bg1 = slide1.background.fill
    bg1.solid()
    bg1.fore_color.rgb = NAVY

    _add_rect(slide1, 10.6, 0, 2.733, 7.5, NAVY_DARK)
    _add_rect(slide1, 10.52, 0, 0.08, 7.5, BRAND_GREEN)
    _add_rect(slide1, 0, 0, 0.16, 7.5, BLUE)

    pill = _add_rect(slide1, 0.85, 0.75, 3.85, 0.44, RGBColor(0x0B, 0x4A, 0x9F), rounded=True)
    pill.line.color.rgb = BRAND_GREEN
    pill.line.width = Pt(1.2)
    tb_pill = slide1.shapes.add_textbox(Inches(0.95), Inches(0.78), Inches(3.65), Inches(0.38))
    tf_pill = tb_pill.text_frame
    tf_pill.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_pill = tf_pill.paragraphs[0]
    p_pill.alignment = PP_ALIGN.CENTER
    for txt_part, col_part in (("Soc", WHITE), ("AI", BRAND_GREEN), ("lLens  ·  KI-AUSWERTUNG", WHITE)):
        r_p = p_pill.add_run()
        r_p.text = txt_part
        _style_run(r_p, 11.0, col_part, bold=True)

    cover_title = (deck_plan.deck_title or question or "Social-Media-Analyse").strip()
    t_size = 32 if len(cover_title) <= 60 else (26 if len(cover_title) <= 110 else 21)
    _add_text(slide1, 0.85, 1.55, 9.2, 2.35, cover_title, t_size, WHITE, bold=True)
    _add_text(slide1, 0.85, 3.92, 9.2, 0.45, deck_plan.deck_subtitle[:110], 13.5, RGBColor(0xBA, 0xD6, 0xF7))

    for idx, (k_lbl, k_val, _, k_acc) in enumerate(resolved_kpis):
        kx = 0.85 + idx * 2.38
        ky = 4.95
        _add_rect(slide1, kx, ky, 2.22, 1.25, NAVY_DARK, border_rgb=RGBColor(0x1E, 0x56, 0xA8), rounded=True)
        _add_rect(slide1, kx + 0.14, ky + 0.02, 1.94, 0.05, k_acc)
        _add_text(slide1, kx + 0.14, ky + 0.18, 1.94, 0.28, _short_label(k_lbl.upper(), 20), 8.2, RGBColor(0x94, 0xB8, 0xE6), bold=True)
        kv_size = 18.0 if len(k_val) <= 10 else (14.5 if len(k_val) <= 16 else 12.0)
        _add_text(slide1, kx + 0.14, ky + 0.52, 1.94, 0.55, k_val, kv_size, WHITE, bold=True)

    scope_footer = str(msg.get("data_scope_note") or "").strip()
    footer_cover = f"Erstellt am {today_str}" + (f"  ·  {scope_footer}" if scope_footer else "")
    _add_text(slide1, 0.85, 6.72, 11.6, 0.4, footer_cover[:150], 9.5, RGBColor(0x94, 0xA3, 0xB8))

    # ==================================================================
    # DYNAMISCHE INHALTSFOLIEN gemäß DeckPlan
    # ==================================================================
    for splan in deck_plan.slides:
        if splan.layout == "summary":
            slide = _setup_slide(splan.eyebrow, splan.title)
            for idx, (lbl, val, sub, acc) in enumerate(resolved_kpis):
                _add_kpi_card(slide, 0.65 + idx * 3.07, 1.15, 2.88, 1.18, lbl, val, sub, acc)

            _add_rect(slide, 0.65, 2.55, 6.25, 4.35, WHITE, border_rgb=BORDER, rounded=True)
            _add_rect(slide, 0.65, 2.55, 0.08, 4.35, NAVY)
            _add_text(slide, 0.92, 2.70, 5.8, 0.34, "Einordnung & Fazit", 13.5, NAVY, bold=True)
            summary_text = str(msg.get("content") or "").strip()
            s_font = 12.5 if len(summary_text) <= 550 else (11.2 if len(summary_text) <= 950 else 10.0)
            _add_text(slide, 0.92, 3.12, 5.75, 3.60, summary_text[:1500], s_font, DARK)

            _add_rect(slide, 7.12, 2.55, 5.56, 4.35, WHITE, border_rgb=BORDER, rounded=True)
            _add_rect(slide, 7.12, 2.55, 0.08, 4.35, BRAND_GREEN)
            _add_text(slide, 7.38, 2.70, 5.1, 0.34, "Wichtigste Erkenntnisse", 13.5, NAVY, bold=True)
            findings = [str(f).strip() for f in (splan.insights or msg.get("key_findings") or []) if str(f).strip()][:5]
            if findings:
                slot_h = min(0.74, 3.65 / len(findings))
                f_font = 11.0 if len(findings) <= 4 else 10.0
                for idx, finding in enumerate(findings, start=1):
                    fy = 3.14 + (idx - 1) * slot_h
                    badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(7.38), Inches(fy + 0.04), Inches(0.32), Inches(0.32))
                    badge.fill.solid()
                    badge.fill.fore_color.rgb = BLUE
                    badge.line.fill.background()
                    _add_text(slide, 7.38, fy + 0.03, 0.32, 0.32, str(idx), 10.0, WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
                    _add_text(slide, 7.82, fy, 4.68, slot_h - 0.04, finding[:210], f_font, DARK)

        elif splan.layout == "single_chart" and splan.charts:
            cspec = splan.charts[0]
            png = _render_chart_from_spec(cspec, df1, df2, topic_filter=topic_filter, wide=True)
            if png:
                slide = _setup_slide(splan.eyebrow, splan.title)
                _add_chart_card(slide, 0.65, 1.18, 12.03, 5.72, cspec.title, cspec.subtitle, png)

        elif splan.layout == "two_charts" and splan.charts:
            rendered = []
            for cspec in splan.charts[:2]:
                png = _render_chart_from_spec(cspec, df1, df2, topic_filter=topic_filter, wide=(len(splan.charts) == 1))
                if png:
                    rendered.append((cspec, png))
            if rendered:
                slide = _setup_slide(splan.eyebrow, splan.title)
                if len(rendered) == 2:
                    (c1, p1), (c2, p2) = rendered
                    _add_chart_card(slide, 0.65, 1.18, 5.92, 5.72, c1.title, c1.subtitle, p1)
                    _add_chart_card(slide, 6.77, 1.18, 5.91, 5.72, c2.title, c2.subtitle, p2)
                else:
                    c1, p1 = rendered[0]
                    _add_chart_card(slide, 0.65, 1.18, 12.03, 5.72, c1.title, c1.subtitle, p1)

        elif splan.layout == "chart_and_insights" and splan.charts:
            cspec = splan.charts[0]
            png = _render_chart_from_spec(cspec, df1, df2, topic_filter=topic_filter, wide=False)
            if png:
                slide = _setup_slide(splan.eyebrow, splan.title)
                _add_chart_card(slide, 0.65, 1.18, 7.65, 5.72, cspec.title, cspec.subtitle, png)
                _add_rect(slide, 8.52, 1.18, 4.16, 5.72, WHITE, border_rgb=BORDER, rounded=True)
                _add_rect(slide, 8.52, 1.18, 0.08, 5.72, BRAND_GREEN)
                _add_text(slide, 8.78, 1.35, 3.7, 0.34, "Zentrale Befunde", 13.5, NAVY, bold=True)
                pts = splan.insights or (msg.get("key_findings") or [])[:4]
                for idx, pt in enumerate(pts[:5], start=1):
                    py = 1.82 + (idx - 1) * 0.94
                    _add_text(slide, 8.78, py, 3.72, 0.88, f"▸  {str(pt)[:165]}", 10.5, DARK)

        elif splan.layout == "table" and splan.table is not None:
            headers, rows = _build_table_data(splan.table, df1, df2, stats, topic_filter=topic_filter)
            if headers and rows:
                slide = _setup_slide(splan.eyebrow, splan.title)
                _add_rect(slide, 0.65, 1.18, 12.03, 5.72, WHITE, border_rgb=BORDER, rounded=True)
                tbl_shape = slide.shapes.add_table(
                    len(rows) + 1, len(headers), Inches(0.88), Inches(1.42), Inches(11.57), Inches(5.22)
                )
                tbl = tbl_shape.table
                for ci, h_txt in enumerate(headers):
                    cell = tbl.cell(0, ci)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = NAVY
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                    p = cell.text_frame.paragraphs[0]
                    r = p.add_run()
                    r.text = str(h_txt)
                    _style_run(r, 10.5, WHITE, bold=True)
                for ri, row_vals in enumerate(rows, start=1):
                    bg_c = WHITE if ri % 2 == 1 else ZEBRA
                    for ci, val in enumerate(row_vals):
                        cell = tbl.cell(ri, ci)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = bg_c
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        p = cell.text_frame.paragraphs[0]
                        r = p.add_run()
                        r.text = str(val)
                        _style_run(r, 9.8, DARK, bold=(ci == 0))

        elif splan.layout == "recommendations":
            recs = msg.get("recommendations") or []
            for chunk_start in range(0, len(recs), 2):
                slide_r = _setup_slide(splan.eyebrow, splan.title)
                for slot, rec in enumerate(recs[chunk_start : chunk_start + 2]):
                    cy = 1.22 + slot * 2.88
                    ch = 2.66
                    prio = str(rec.get("priority", "Mittel"))
                    prio_color, prio_bg = {
                        "Hoch": (RED, RED_BG),
                        "Mittel": (AMBER, AMBER_BG),
                        "Niedrig": (GREEN, GREEN_BG),
                    }.get(prio, (AMBER, AMBER_BG))

                    _add_rect(slide_r, 0.65, cy, 12.03, ch, WHITE, border_rgb=BORDER, rounded=True)
                    _add_rect(slide_r, 0.65, cy, 0.12, ch, prio_color)
                    _add_text(slide_r, 0.95, cy + 0.16, 7.8, 0.38, str(rec.get("title", "")).strip()[:110], 14.5, NAVY, bold=True)

                    _add_rect(slide_r, 8.95, cy + 0.16, 1.35, 0.32, prio_bg, rounded=True)
                    _add_text(slide_r, 8.95, cy + 0.16, 1.35, 0.32, f"Prio: {prio}", 9.5, prio_color, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

                    dept = _short_label(str(rec.get("department", "")).strip() or "Fachbereich", 22)
                    _add_rect(slide_r, 10.42, cy + 0.16, 2.05, 0.32, BLUE_BG, rounded=True)
                    _add_text(slide_r, 10.42, cy + 0.16, 2.05, 0.32, dept, 9.2, BLUE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
                    _add_rect(slide_r, 0.95, cy + 0.58, 11.52, 0.015, BORDER)

                    cols = [
                        ("PROBLEM", str(rec.get("problem", "")), 0.95, 3.65),
                        ("MASSNAHME", str(rec.get("action", "")), 4.82, 4.15),
                        ("ERFOLGSKRITERIUM", str(rec.get("success_criterion", "")), 9.18, 3.28),
                    ]
                    for c_lbl, c_val, cx, cw in cols:
                        _add_text(slide_r, cx, cy + 0.68, cw, 0.24, c_lbl, 8.5, BLUE, bold=True)
                        _add_text(slide_r, cx, cy + 0.92, cw, 1.28, c_val.strip()[:260], 10.2, DARK)

                    eids = rec.get("evidence_ids") or []
                    if eids:
                        _add_text(slide_r, 0.95, cy + 2.26, 11.5, 0.26, f"Belege: {', '.join(str(e) for e in eids[:8])}", 8.5, SOFT)

    # Einheitliche Fußzeilen & Foliennummern auf allen Inhaltsfolien
    total_slides = len(prs.slides)
    for s_idx, slide in enumerate(prs.slides, start=1):
        if s_idx == 1:
            continue
        _add_rect(slide, 0.65, 7.06, 12.03, 0.015, BORDER)
        _add_text(slide, 0.65, 7.12, 5.0, 0.26, "SocAIlLens · Allianz Leben", 8.5, SOFT)
        _add_text(slide, 5.5, 7.12, 2.4, 0.26, today_str, 8.5, SOFT, align=PP_ALIGN.CENTER)
        _add_text(slide, 10.5, 7.12, 2.18, 0.26, f"Folie {s_idx} / {total_slides}", 8.5, SOFT, bold=True, align=PP_ALIGN.RIGHT)

    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()
