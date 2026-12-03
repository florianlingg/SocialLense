"""Connect CrewAI to analysis models and preserve batch progress across provider failures."""

import json
import logging
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener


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
    def __init__(self, url, model, key, *, timeout=30, name="LLM"):
        """Bind a fixed HTTPS endpoint and the credentials for one model."""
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
                f"{self.name}: HTTP {status}. "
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
        except OSError:
            raise ProviderError(
                f"{self.name}: Der Live-Endpunkt ist momentan nicht erreichbar.", retryable=True
            ) from None
        except (ValueError, TypeError, KeyError, IndexError):
            # Never include response bodies, headers or chained provider errors in the UI.
            raise self._invalid_response() from None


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
        ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
    ),
    "groq": _Provider(
        "Groq",
        "https://api.groq.com/openai/v1",
        ("GROQ_API_KEY",),
        "GROQ",
        ("openai/gpt-oss-120b", "openai/gpt-oss-20b"),
    ),
    "blablador": _Provider(
        "Blablador",
        "https://api.blablador.fz-juelich.de/v1",
        ("BLABLADOR_API_KEY",),
        "BLABLADOR",
        ("alias-fast", "alias-large"),
    ),
}


def configured_clients(preferred: str | None = None) -> tuple[LLMProvider, ...]:
    """Build the ordered model chain using SocialLense's local provider credentials."""
    selection = (preferred or os.getenv("ANALYSIS_PROVIDER", "gemini")).strip().casefold()
    if selection == "ai-tool":
        selection = "groq"
    if selection not in PROVIDERS:
        raise ValueError("ANALYSIS_PROVIDER muss gemini, groq oder blablador sein.")
    timeout = int(os.getenv("LLM_TIMEOUT", "30"))
    if not 1 <= timeout <= 120:
        raise ValueError("LLM_TIMEOUT muss zwischen 1 und 120 Sekunden liegen.")
    clients = []
    for route in dict.fromkeys((selection, *PROVIDERS)):
        provider = PROVIDERS[route]
        key = next((value for name in provider.keys if (value := os.getenv(name, "").strip())), "")
        if not key:
            if route == selection:
                raise ProviderError(
                    f"{provider.name}: {' oder '.join(provider.keys)} in .env eintragen."
                )
            continue
        model = os.getenv(f"{provider.model_prefix}_MODEL", "").strip() or provider.models[0]
        overrides = os.getenv(f"{provider.model_prefix}_FALLBACK_MODELS")
        fallbacks = provider.models if overrides is None else tuple(overrides.split(","))
        for candidate in dict.fromkeys(item.strip() for item in (model, *fallbacks)):
            if candidate:
                clients.append(
                    LLMProvider(provider.url, candidate, key, timeout=timeout, name=provider.name)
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
                if client.name == "Blablador" and client.model == PROVIDERS["blablador"].models[0]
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


CSV_LIMIT_ERRORS = {402: 900, 429: 60}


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
    """Try models in provider order, with cooldowns scoped to one CSV run."""

    def __init__(self, clients: tuple[LLMProvider, ...]):
        """Keep models from one provider together in the order they were configured."""
        by_provider: dict[str, dict[str, LLMProvider]] = {}
        for client in clients:
            by_provider.setdefault(client.name, {}).setdefault(client.model, client)
        self.models = [
            _CsvModel(client) for models in by_provider.values() for client in models.values()
        ]
        self.active = self.models[0]

    def classify(self, request: Callable[[LLMProvider], list[dict]]) -> list[dict]:
        """Retry only the outstanding step and return to the preferred healthy model."""
        last_error = None
        output_error = None
        invalid_models = set()
        for attempt in range(2):
            if attempt:
                # When every option is temporarily paused, wait for the nearest short cooldown.
                next_retry = min(
                    (
                        model.retry_at
                        for index, model in enumerate(self.models)
                        if index not in invalid_models
                    ),
                    default=float("inf"),
                )
                delay = next_retry - monotonic()
                if delay > 60:
                    break
                sleep(max(0, delay))
            for index, model in enumerate(self.models):
                if index in invalid_models or model.retry_at > monotonic():
                    continue
                try:
                    rows = request(model.client)
                except CsvModelOutputError as exc:
                    # A different batch can still succeed on this model after a format error.
                    output_error = exc
                    invalid_models.add(index)
                    continue
                except ProviderError as exc:
                    if exc.status_code in {401, 402}:
                        # The models of one provider share the API key and billing account.
                        for same_provider in self.models:
                            if same_provider.client.name == model.client.name:
                                if exc.status_code == 401:
                                    same_provider.retry_at = float("inf")
                                else:
                                    same_provider.pause(exc)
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
                # Report successful switches. Each new call still starts in preference order.
                if model is not self.active:
                    logger.warning(
                        "CSV-Analyse wechselt von %s (%s) zu %s (%s).",
                        self.active.client.name,
                        self.active.client.model,
                        model.client.name,
                        model.client.model,
                    )
                    self.active = model
                return rows
        if output_error is not None:
            raise output_error
        raise ProviderError(
            f"Für die CSV-Analyse ist derzeit kein Modell verfügbar. {last_error or ''}".rstrip(),
            retryable=True,
        )
