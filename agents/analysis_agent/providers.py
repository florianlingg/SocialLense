"""Connect CrewAI to analysis models and preserve batch progress across provider failures."""

import json
import logging
import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


# ---------------------------------------------------------------------------
# Sicherer HTTPS-Client für OpenAI-kompatible LLM-Endpunkte (ohne Redirects)
# ---------------------------------------------------------------------------
class ProviderError(RuntimeError):
    """Safe public error, deliberately excludes headers and provider response bodies."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None):
        """Retain a safe message and whether a background job may retry it."""
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a provider credential to a redirect target.
        """Reject every HTTP redirect so provider credentials cannot reach another endpoint."""
        raise ProviderError("Weiterleitung des Live-Endpunkts wurde abgelehnt.")


def urlopen(request, timeout):
    """Small seam for the HTTP contract tests; redirects are disabled."""
    return build_opener(NoRedirect()).open(request, timeout=timeout)


class LLMProvider:
    def __init__(self, url, model, key, *, timeout=30, name="LLM", key_index: int = 1):
        """Bind a fixed HTTPS endpoint and the credentials for one model and API key."""
        address = urlparse(url)
        if (
            address.scheme != "https"
            or not address.hostname
            or address.username
            or address.password
            or address.query
            or address.fragment
        ):
            raise ProviderError("Live-Endpunkt muss eine HTTPS-URL ohne Zugangsdaten sein.")
        if not key.strip() or not model.strip():
            raise ProviderError(f"{name}: Schlüssel und Modell prüfen.")
        self.url = url
        self.model = model
        self.key = key
        self.timeout = timeout
        self.name = name
        self.key_index = key_index
        self.key_tag = f"{name} #{key_index}"

    def _invalid_response(self) -> ProviderError:
        """Report a malformed reply without exposing request or response data."""
        return ProviderError(
            f"{self.name}: Ungültige strukturierte Antwort. Modell und Anfrage prüfen."
        )

    def complete_messages(self, messages, *, max_tokens=2500, reasoning_effort=None) -> str:
        """Send a bounded JSON-mode chat request for the workspace or a CrewAI task."""
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        request = Request(
            self.url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "User-Agent": "SocialLense analysis",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.key,
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ProviderError("Live-Antwort überschreitet die erlaubte Größe.")
            body = json.loads(raw)
            content = body["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Expected JSON text")
            return content
        except ProviderError:
            raise
        except HTTPError as exc:
            status = exc.code
            exc.close()
            raise ProviderError(
                f"{self.name} ({self.model}): HTTP {status}. "
                + {
                    401: "API-Schlüssel prüfen.",
                    402: "Kontingent und Abrechnung prüfen.",
                    403: "Projekt- und Modellfreigabe prüfen.",
                    404: "Modell und Endpunkt prüfen.",
                    429: "Anfragelimit erreicht. Später erneut versuchen.",
                    503: "Das Modell ist beim Anbieter vorübergehend nicht verfügbar.",
                }.get(status, "Der Anbieter konnte die Anfrage nicht verarbeiten."),
                retryable=status == 429 or status >= 500,
                status_code=status,
            ) from None
        except TimeoutError:
            raise ProviderError(
                f"{self.name} ({self.model}): Zeitüberschreitung nach {self.timeout}s.",
                retryable=True,
                status_code=408,
            ) from None
        except OSError:
            raise ProviderError(
                f"{self.name} ({self.model}): Der Live-Endpunkt ist momentan nicht erreichbar.",
                retryable=True,
            ) from None
        except (ValueError, TypeError, KeyError, IndexError):
            # Never include response bodies, headers or chained provider errors in the UI.
            raise self._invalid_response() from None


# ---------------------------------------------------------------------------
# Anbieter-Konfiguration (Gemini, Groq, Blablador) & Client-Kette aus .env
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _Provider:
    name: str
    url: str
    keys: tuple[str, ...]
    model_prefix: str
    models: tuple[str, ...]


PROVIDERS = {
    "gemini": _Provider(
        "Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "GOOGLE",
        (
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
            "gemini-3-flash-preview",
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-3.1-flash-lite",
        ),
    ),
    "groq": _Provider(
        "Groq",
        "https://api.groq.com/openai/v1",
        ("GROQ_API_KEY", "GROC_API_KEY"),
        "GROQ",
        ("openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"),
    ),
    "blablador": _Provider(
        "Blablador",
        "https://api.blablador.fz-juelich.de/v1",
        ("BLABLADOR_API_KEY",),
        "BLABLADOR",
        ("alias-fast", "alias-large"),
    ),
}


def _matches_provider_key(var_name: str, prefixes: tuple[str, ...]) -> bool:
    """Erkennt sowohl Basisnamen (GEMINI_API_KEY) als auch nummerierte Varianten (GEMINI_API_KEY2, _3)."""
    upper = var_name.strip().upper()
    for prefix in prefixes:
        if upper == prefix or re.fullmatch(rf"{re.escape(prefix)}_?\d+", upper):
            return True
    return False


def _split_key_values(raw_value: str) -> list[str]:
    """Unterstützt einzelne Keys sowie kommagetrennte Key-Listen."""
    cleaned = raw_value.strip().strip('"').strip("'")
    if not cleaned:
        return []
    return [part.strip().strip('"').strip("'") for part in cleaned.split(",") if part.strip()]


def load_provider_keys(route: str, env_path: Path | None = None) -> list[str]:
    """
    Lädt ALLE eindeutigen API-Keys eines Anbieters in Reihenfolge aus .env und os.environ.
    Erfasst auch mehrfach vorhandene Variablennamen (z. B. zwei GROQ_API_KEY-Zeilen)
    sowie nummerierte Keys (GEMINI_API_KEY, GEMINI_API_KEY2, GEMINI_API_KEY_3 usw.).
    """
    provider = PROVIDERS.get(route)
    if provider is None:
        return []

    found: list[str] = []
    target_env = env_path or DEFAULT_ENV_PATH

    # 1. Direktes zeilenweises Lesen von .env (damit doppelte Zeilen wie GROQ_API_KEY nicht überschrieben werden)
    if target_env.exists():
        try:
            for line in target_env.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                var_name, raw_val = stripped.split("=", 1)
                if _matches_provider_key(var_name, provider.keys):
                    for key_val in _split_key_values(raw_val):
                        if key_val not in found:
                            found.append(key_val)
        except OSError:
            pass

    # 2. Ergänzend Umgebungsvariablen (os.environ) einbeziehen
    def _env_sort_key(name: str) -> tuple[int, str]:
        m = re.search(r"(\d+)$", name)
        return (int(m.group(1)) if m else 0, name)

    for var_name in sorted(os.environ, key=_env_sort_key):
        if _matches_provider_key(var_name, provider.keys):
            for key_val in _split_key_values(os.environ.get(var_name, "")):
                if key_val not in found:
                    found.append(key_val)

    return found


def provider_key_counts(env_path: Path | None = None) -> dict[str, int]:
    """Gibt die Anzahl konfigurierter eindeutiger API-Keys je Anbieter zurück."""
    return {route: len(load_provider_keys(route, env_path=env_path)) for route in PROVIDERS}


def available_providers(env_path: Path | None = None) -> list[str]:
    """Return provider routes that currently have at least one non-empty API key."""
    return [route for route in PROVIDERS if load_provider_keys(route, env_path=env_path)]


def configured_clients(
    preferred: str | None = None,
    *,
    env_path: Path | None = None,
) -> tuple[LLMProvider, ...]:
    """
    Erzeugt die geordnete Multi-Key-/Multi-Provider-Kette:
      - Standardmäßig ZUERST alle Gemini-Keys über alle Gemini-Modelle (Key #1 -> #2 -> #3 ...),
        erst danach Groq (#1 -> #2 ...) und Blablador (#1 ...).
    """
    explicit = (preferred or os.getenv("ANALYSIS_PROVIDER", "")).strip().casefold()
    if explicit in {"ai-tool", "groc"}:
        explicit = "groq"
    if explicit and explicit not in PROVIDERS:
        raise ValueError("ANALYSIS_PROVIDER muss gemini, groq oder blablador sein.")
    selection = explicit or "gemini"
    timeout = int(os.getenv("LLM_TIMEOUT", "90"))
    if not 1 <= timeout <= 180:
        raise ValueError("LLM_TIMEOUT muss zwischen 1 und 180 Sekunden liegen.")

    clients: list[LLMProvider] = []
    for route in dict.fromkeys((selection, *PROVIDERS)):
        provider = PROVIDERS[route]
        keys = load_provider_keys(route, env_path=env_path)
        if not keys:
            if explicit and route == selection:
                raise ProviderError(
                    f"{provider.name}: {' oder '.join(provider.keys)} in .env eintragen."
                )
            continue
        model = os.getenv(f"{provider.model_prefix}_MODEL", "").strip() or provider.models[0]
        overrides = os.getenv(f"{provider.model_prefix}_FALLBACK_MODELS")
        fallbacks = provider.models if overrides is None else tuple(overrides.split(","))
        ordered_models = [item.strip() for item in dict.fromkeys((model, *fallbacks)) if item.strip()]

        # Modellweise über alle Keys dieses Anbieters rotieren (z. B. Gemini #1 -> #2 -> #3 auf flash-lite,
        # danach nächstes Gemini-Modell auf #1 -> #2 -> #3, erst nach allen Gemini-Keys zu Groq/Blablador)
        for candidate in ordered_models:
            for key_idx, key_val in enumerate(keys, start=1):
                clients.append(
                    LLMProvider(
                        provider.url,
                        candidate,
                        key_val,
                        timeout=timeout,
                        name=provider.name,
                        key_index=key_idx,
                    )
                )
    if not clients:
        raise ProviderError(
            "Kein API-Schlüssel gefunden. Bitte GEMINI_API_KEY, GROQ_API_KEY oder BLABLADOR_API_KEY in .env eintragen."
        )
    return tuple(clients)


STORAGE_LOCK = Lock()
logger = logging.getLogger(__name__)


@contextmanager
def private_crew_storage():
    """Keep CrewAI's automatic replay cache away from account or project data."""
    with STORAGE_LOCK, TemporaryDirectory(prefix="voiceai-crew-") as directory:
        previous = os.environ.get("CREWAI_STORAGE_DIR")
        os.environ["CREWAI_STORAGE_DIR"] = directory
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("CREWAI_STORAGE_DIR", None)
            else:
                os.environ["CREWAI_STORAGE_DIR"] = previous


# ---------------------------------------------------------------------------
# CrewAI-Adapter & automatischer Multi-Provider-Fallback-Pool mit Cooldown
# ---------------------------------------------------------------------------
def completion_model(client: LLMProvider):
    """Adapt our selected HTTPS client to CrewAI's tool-free completion interface."""
    from crewai import BaseLLM

    class CompletionLLM(BaseLLM):
        def call(self, messages, **kwargs):
            """Return JSON as the final answer without interpreting any quoted answer markers."""
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            reasoning = (
                "low"
                if client.name == "Gemini"
                or (client.name == "Blablador" and client.model == PROVIDERS["blablador"].models[0])
                else None
            )
            content = client.complete_messages(
                messages, max_tokens=8000, reasoning_effort=reasoning
            )
            try:
                answer = json.loads(content)
            except ValueError:
                raise ProviderError(
                    f"{client.name}: Die Modellantwort ist kein gültiges JSON."
                ) from None
            if not isinstance(answer, dict):
                raise ProviderError(f"{client.name}: Die Modellantwort ist kein JSON-Objekt.")
            payload = json.dumps(answer, ensure_ascii=False)
            # CrewAI splits on its answer marker, which can also occur in a quoted post.
            return "Final Answer: " + payload.replace("Final Answer:", r"Final Answer\u003a")

        def supports_function_calling(self):
            """Keep analysis and review independent of remote tools."""
            return False

    return CompletionLLM(model=client.model, temperature=0)


CSV_LIMIT_ERRORS = {402: 900, 408: 15, 429: 60, 503: 30}


class CsvModelOutputError(ProviderError):
    """The model responded but its output could not be used for CSV 2."""


@dataclass
class _CsvModel:
    """Track one model's retry eligibility for the lifetime of a single export."""

    client: LLMProvider
    retry_at: float = 0
    failures: int = 0

    def pause(self, error: ProviderError) -> None:
        """Delay probes after an outage, increasing the delay when it persists."""
        self.failures += 1
        status_code = error.status_code
        initial = CSV_LIMIT_ERRORS.get(status_code, 15) if status_code is not None else 15
        delay = min(initial * 2 ** min(self.failures - 1, 6), 3600)
        self.retry_at = max(self.retry_at, monotonic() + delay)


class CsvProviderPool:
    """Rotiert über alle konfigurierten Keys & Modelle (zuerst alle Gemini-Keys, danach Groq & Blablador)."""

    def __init__(self, clients: tuple[LLMProvider, ...]):
        """Behält jeden eindeutigen (Anbieter, API-Key, Modell)-Slot in exakt konfigurierter Reihenfolge."""
        seen: set[tuple[str, str, str]] = set()
        self.models: list[_CsvModel] = []
        for client in clients:
            slot = (client.name, client.key, client.model)
            if slot not in seen:
                seen.add(slot)
                self.models.append(_CsvModel(client))
        self.active = self.models[0]

    def classify(self, request: Callable[[LLMProvider], Any]) -> Any:
        """Rotiert bei 429/503/402 automatisch auf den nächsten freien Key bzw. das nächste Modell."""
        last_error = None
        output_error = None
        invalid_models: set[int] = set()
        for attempt in range(4):
            if attempt:
                # Wenn alle Keys/Modelle kurzzeitig im Cooldown sind, bis zum nächsten freien Slot warten
                next_retry = min(
                    (
                        model.retry_at
                        for index, model in enumerate(self.models)
                        if index not in invalid_models
                    ),
                    default=float("inf"),
                )
                delay = next_retry - monotonic()
                if delay > 120:
                    break
                sleep(max(0, delay))
            for index, model in enumerate(self.models):
                if index in invalid_models or model.retry_at > monotonic():
                    continue
                try:
                    rows = request(model.client)
                except CsvModelOutputError as exc:
                    output_error = exc
                    invalid_models.add(index)
                    continue
                except ProviderError as exc:
                    if exc.status_code in {401, 402}:
                        # Nur Slots mit exakt diesem API-Key pausieren/deaktivieren (andere Keys bleiben aktiv!)
                        for same_key_slot in self.models:
                            if same_key_slot.client.key == model.client.key:
                                if exc.status_code == 401:
                                    same_key_slot.retry_at = float("inf")
                                else:
                                    same_key_slot.pause(exc)
                    elif exc.status_code in {403, 404}:
                        model.retry_at = float("inf")
                    elif exc.retryable or exc.status_code in {408, 429}:
                        model.pause(exc)
                    elif exc.status_code in {400, 413, 422}:
                        invalid_models.add(index)
                        output_error = CsvModelOutputError(str(exc))
                    else:
                        raise
                    last_error = exc
                    continue
                model.retry_at = 0
                model.failures = 0
                if model is not self.active:
                    logger.warning(
                        "Key-/Modellwechsel: %s (%s) -> %s (%s).",
                        self.active.client.key_tag,
                        self.active.client.model,
                        model.client.key_tag,
                        model.client.model,
                    )
                    self.active = model
                return rows
        if output_error is not None:
            raise output_error
        raise ProviderError(
            f"Für die CSV-Analyse ist derzeit kein Modell/Key verfügbar. {last_error or ''}".rstrip(),
            retryable=True,
        )
