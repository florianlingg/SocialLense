"""Read the SocialLense CSV 1 handoff and publish the verified 22-column CSV 2."""

import csv
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "agents" / "ingestion_agent" / "csv1_raw.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "csv2.csv"
IDENTITY = re.compile(r"[\w-]{1,160}")

RAW_FIELDS = {
    "source": ("Platform",),
    "community": ("Community",),
    "identity": ("Post ID",),
    "title": ("Thread Title", "Topic"),
    "kind": ("Type",),
    "root": ("Original Post ID", "Original Post"),
    "parent": ("Reply To ID", "Reply To"),
    "author": ("User",),
    "date": ("Date",),
    "time": ("Time",),
    "text": ("Content",),
}

PRIVATE_DATA = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}\b|"
    r"(?<!\w)\+\d{1,3}(?:[ /-]?\d){8,14}\b|"
    r"(?i:\b(?:telefon|tel\.?|mobil|handynummer|vertrags(?:nummer|-nr)|policennummer|versicherungsnummer)\s*[:#]?\s*)(?:\(?[+A-Z0-9]|[+0-9])[A-Z0-9()/ -]{4,}[A-Z0-9]|"
    r"(?i:\b(?:mein name ist|ich heiße|name:|frau|herr)\s+)[A-ZÄÖÜ][a-zäöüß-]+[ ]+[A-ZÄÖÜ][a-zäöüß-]+|"
    r"(?<!\w)u/[A-Za-z0-9_-]+",
)


def redact(text: str) -> str:
    """Mask a small, explicit set of recognizable personal-data patterns."""
    return PRIVATE_DATA.sub("[geschwärzt]", text)


def spreadsheet_cell(value) -> str:
    """Prefix formula-like text before passing any untrusted value to a spreadsheet."""
    text = str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def csv_reader(text: str) -> csv.DictReader:
    """Detect the delimiter from the header, independently of quoted or multiline post text."""
    if not text.strip():
        raise ValueError("CSV ist leer.")
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;")
    except csv.Error:
        dialect = csv.excel
    # Header-only sniffing cannot see doubled quotes in later data rows.
    reader = csv.DictReader(io.StringIO(text), dialect=dialect, strict=True, doublequote=True)
    try:
        if len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise ValueError("CSV enthält doppelte Spaltennamen.")
    except csv.Error:
        raise ValueError("CSV-Kopfzeile konnte nicht gelesen werden.") from None
    return reader


METADATA = {
    "post_id": RAW_FIELDS["identity"],
    "platform": RAW_FIELDS["source"],
    "source_reference": ("Source Reference", "URL", "Source URL"),
    "community": RAW_FIELDS["community"],
    "thread_title": RAW_FIELDS["title"],
    "post_type": (*RAW_FIELDS["kind"], "Art des Posts"),
    "root_post_id": RAW_FIELDS["root"],
    "parent_post_id": RAW_FIELDS["parent"],
    "published_date": RAW_FIELDS["date"],
    "published_time": RAW_FIELDS["time"],
}
CSV2_FIELDS = (
    "snippet_id",
    *METADATA,
    "is_relevant",
    "product",
    "feedback_context",
    "theme_cluster",
    "aspect",
    "sentiment_score",
    "sentiment_nuance",
    "context_basis",
    "review_reason",
    "snippet_text",
    "original_text",
)


@dataclass(frozen=True)
class OriginalPost:
    metadata: dict[str, str]
    text: str

    @property
    def post_id(self) -> str:
        """Return the original ID independently of row order or file path."""
        return self.metadata["post_id"]


def _column(fieldnames: Sequence[str], names: tuple[str, ...]) -> str | None:
    """Resolve canonical and legacy spellings while keeping values intact."""
    for name in names:
        for column in fieldnames:
            if column.strip().casefold() == name.casefold():
                return column
    return None


def _mask(text: str, alias: str) -> str:
    """Reuse the workspace masks and remove the explicit author alias from retained text."""
    alias = alias.removeprefix("u/").removeprefix("@")
    if alias:
        text = re.sub(
            r"(?<![\w-])(?:u/|@)?" + re.escape(alias) + r"(?![\w-])",
            "[geschwärzt]",
            text,
            flags=re.IGNORECASE,
        )
    return redact(text)


def read_original_posts(path: Path) -> dict[str, OriginalPost]:
    """Index the whole UTF-8 input before relating replies to their original posts."""
    result: dict[str, OriginalPost] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv_reader(stream.read())
        headers = reader.fieldnames or []
        fields = {key: _column(headers, (key, *aliases)) for key, aliases in METADATA.items()}
        text_column = _column(headers, ("original_text", "text", *RAW_FIELDS["text"]))
        author = _column(headers, ("user_alias", "username", *RAW_FIELDS["author"]))
        if not fields["post_id"] or not text_column or "snippet_id" in headers:
            raise ValueError("CSV 1 benötigt post_id und original_text oder Post ID und Content.")
        for number, row in enumerate(reader, 2):
            data = {field: (row.get(column) or "").strip() for field, column in fields.items()}
            text = row.get(text_column) or ""
            identity, root, parent = (
                data[key] for key in ("post_id", "root_post_id", "parent_post_id")
            )
            if (
                None in row
                or not text.strip()
                or not IDENTITY.fullmatch(identity)
                or any(value and not IDENTITY.fullmatch(value) for value in (root, parent))
                or identity in result
            ):
                raise ValueError(f"CSV 1, Datensatz {number}: Text oder Original-IDs ungültig.")
            if not root and not parent and data["post_type"].casefold() in {"post", "ausgangspost"}:
                data["root_post_id"] = identity
            alias = (row.get(author) or "").strip()
            for key in ("source_reference", "community", "thread_title", "post_type"):
                data[key] = _mask(data[key], alias)
            result[identity] = OriginalPost(data, _mask(text, alias))
    except (UnicodeError, csv.Error):
        raise ValueError("CSV 1 muss eine korrekt maskierte UTF-8-Datei sein.") from None
    if not result:
        raise ValueError("CSV 1 enthält keine Beiträge.")
    return result


def stage_statements(
    path: Path, rows: list[dict], *, fields: tuple[str, ...] = CSV2_FIELDS
) -> Path:
    """Write a complete sibling file so CSV 2 can be published atomically."""
    temporary_file = NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        dir=path.parent,
        delete=False,
    )
    temporary = Path(temporary_file.name)
    try:
        with temporary_file as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
            writer.writeheader()
            writer.writerows(map(_csv_file_values, rows))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def statement_context(post: OriginalPost, posts: dict[str, OriginalPost]) -> dict:
    """Resolve supplied references by ID even when the file lists replies first."""
    data = post.metadata
    parent = posts.get(data["parent_post_id"])
    root = posts.get(data["root_post_id"])
    # Keep exported IDs from CSV 1. Supply only consistent parent and root text as model context.
    if parent and (
        parent.post_id == post.post_id
        or (
            data["root_post_id"]
            and parent.metadata["root_post_id"]
            and data["root_post_id"] != parent.metadata["root_post_id"]
        )
    ):
        parent = None
    if root and (
        root.post_id == post.post_id
        or root.metadata["parent_post_id"]
        or root.metadata["root_post_id"] not in {"", root.post_id}
    ):
        root = None
    return {
        "original_text": post.text,
        "parent_post": parent.text if parent else "",
        "root_post": root.text if root else "",
        "thread_title": data["thread_title"] or (root.metadata["thread_title"] if root else ""),
        "parent_missing": bool(data["parent_post_id"] and not parent),
    }


def _csv_file_values(row: dict) -> dict[str, str]:
    """Render the validated row exactly as it must appear when CSV 2 is reopened."""
    return {
        key: spreadsheet_cell(value)
        if isinstance(value, str)
        else ""
        if value is None
        else str(value)
        for key, value in row.items()
    }


def _validate_csv_export(path: Path, posts: dict[str, OriginalPost], rows: list[dict]) -> None:
    """Verify the complete staged export against validated snippets and CSV 1 metadata."""
    post_ids = set()
    snippet_ids = set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=";", strict=True)
            if tuple(reader.fieldnames or ()) != CSV2_FIELDS:
                raise ValueError("Die Spalten in CSV 2 entsprechen nicht dem Ausgabeschema.")
            for expected, actual in zip_longest(rows, reader):
                if expected is None or actual is None:
                    raise ValueError(
                        "Die Zeilenzahl in CSV 2 weicht von den geprüften Ergebnissen ab."
                    )
                identity = expected["post_id"]
                post = posts.get(identity)
                if (
                    post is None
                    or actual != _csv_file_values(expected)
                    or actual["snippet_id"] in snippet_ids
                    or any(
                        actual[key] != value
                        for key, value in _csv_file_values(post.metadata).items()
                    )
                ):
                    raise ValueError(f"CSV 2 enthält eine ungültige Zeile für Beitrag {identity}.")
                post_ids.add(identity)
                snippet_ids.add(actual["snippet_id"])
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Die erzeugte CSV 2 ist ungültig.") from exc
    if post_ids != posts.keys():
        raise ValueError("CSV 2 deckt die Beiträge aus CSV 1 nicht vollständig ab.")


def publish_csv_export(path: Path, posts: dict[str, OriginalPost], rows: list[dict]) -> None:
    """Write and verify CSV 2 before publishing it atomically at the requested path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = stage_statements(path, rows, fields=CSV2_FIELDS)
    try:
        _validate_csv_export(temporary, posts, rows)
        # A sibling hard link publishes the checked file and fails if another run used the path.
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)
