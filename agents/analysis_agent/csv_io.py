"""Read the SocialLense CSV 1 handoff and publish the verified 21-column CSV 2."""

import csv
import io
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

# ---------------------------------------------------------------------------
# Pfade & Spaltenschemata (CSV 1 -> CSV 2, englische snake_case-Namen)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "csv1_raw.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "csv2.csv"
IDENTITY = re.compile(r"[\w-]{1,160}")

RAW_FIELDS = {
    "platform": ("Platform", "platform"),
    "community": ("Community", "community"),
    "post_id": ("Post ID", "post_id"),
    "topic": ("Topic", "topic", "Thread Title", "thread_title"),
    "post_type": ("Type", "post_type", "Art des Posts"),
    "original_post_id": ("Original Post", "Original Post ID", "original_post_id", "root_post_id"),
    "reply_to_id": ("Reply To", "Reply To ID", "reply_to_id", "parent_post_id"),
    "user": ("User", "user", "username", "user_alias"),
    "date": ("Date", "date", "published_date"),
    "time": ("Time", "time", "published_time"),
    "original_content": ("content", "Content", "original_content", "original_text", "text"),
}

METADATA = {
    "post_id": RAW_FIELDS["post_id"],
    "platform": RAW_FIELDS["platform"],
    "community": RAW_FIELDS["community"],
    "topic": RAW_FIELDS["topic"],
    "post_type": RAW_FIELDS["post_type"],
    "original_post_id": RAW_FIELDS["original_post_id"],
    "reply_to_id": RAW_FIELDS["reply_to_id"],
    "user": RAW_FIELDS["user"],
    "date": RAW_FIELDS["date"],
    "time": RAW_FIELDS["time"],
}

CSV2_FIELDS = (
    "snippet_id",
    "post_id",
    "platform",
    "community",
    "topic",
    "post_type",
    "original_post_id",
    "reply_to_id",
    "user",
    "date",
    "time",
    "is_relevant",
    "product",
    "feedback_context",
    "theme_cluster",
    "sentiment",
    "nuance",
    "intent",
    "snippet",
    "original_content",
    "analysis_model",
)

LEGACY_TITLE_TO_SNAKE = {
    "Snippet ID": "snippet_id",
    "Post ID": "post_id",
    "Platform": "platform",
    "Community": "community",
    "Topic": "topic",
    "Type": "post_type",
    "Original Post": "original_post_id",
    "Reply To": "reply_to_id",
    "User": "user",
    "Date": "date",
    "Time": "time",
    "Is Relevant": "is_relevant",
    "Product": "product",
    "Feedback Context": "feedback_context",
    "Theme Cluster": "theme_cluster",
    "Sentiment": "sentiment",
    "Nuance": "nuance",
    "Intent": "intent",
    "Snippet": "snippet",
    "Original Content": "original_content",
    "Analysis Model": "analysis_model",
}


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
    reader = csv.DictReader(io.StringIO(text), dialect=dialect, strict=True, doublequote=True)
    try:
        if len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
            raise ValueError("CSV enthält doppelte Spaltennamen.")
    except csv.Error:
        raise ValueError("CSV-Kopfzeile konnte nicht gelesen werden.") from None
    return reader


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


# ---------------------------------------------------------------------------
# CSV-1-Einleser & vollständige Antwortketten-Auflösung
# ---------------------------------------------------------------------------
def read_original_posts(path: Path) -> dict[str, OriginalPost]:
    """Index the whole UTF-8 CSV 1 input before relating replies to their original posts."""
    result: dict[str, OriginalPost] = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv_reader(stream.read())
        headers = reader.fieldnames or []
        fields = {key: _column(headers, aliases) for key, aliases in METADATA.items()}
        text_column = _column(headers, RAW_FIELDS["original_content"])
        if not fields["post_id"] or not text_column or "Snippet ID" in headers or "snippet_id" in headers:
            raise ValueError("CSV 1 benötigt 'Post ID' und 'Content'.")
        for number, row in enumerate(reader, 2):
            data = {
                field: (row.get(column) or "").strip() if column else ""
                for field, column in fields.items()
            }
            text = (row.get(text_column) or "").strip()
            identity = data["post_id"]
            root = data["original_post_id"]
            parent = data["reply_to_id"]
            if (
                None in row
                or not text
                or not IDENTITY.fullmatch(identity)
                or any(value and not IDENTITY.fullmatch(value) for value in (root, parent))
                or identity in result
            ):
                raise ValueError(f"CSV 1, Datensatz {number}: Text oder Original-IDs ungültig.")
            if not root and not parent and data["post_type"].casefold() in {"post", "ausgangspost"}:
                data["original_post_id"] = identity
            result[identity] = OriginalPost(data, text)
    except (UnicodeError, csv.Error):
        raise ValueError("CSV 1 muss eine gültige UTF-8-CSV-Datei sein.") from None
    if not result:
        raise ValueError("CSV 1 enthält keine Beiträge.")
    return result


def statement_context(post: OriginalPost, posts: dict[str, OriginalPost]) -> dict:
    """Resolve full chronological ancestor chain (Original Post -> intermediate replies -> direct Reply To)."""
    data = post.metadata
    parent = posts.get(data["reply_to_id"])
    root = posts.get(data["original_post_id"])
    if parent and (
        parent.post_id == post.post_id
        or (
            data["original_post_id"]
            and parent.metadata["original_post_id"]
            and data["original_post_id"] != parent.metadata["original_post_id"]
        )
    ):
        parent = None
    if root and (
        root.post_id == post.post_id
        or root.metadata["reply_to_id"]
        or root.metadata["original_post_id"] not in {"", root.post_id}
    ):
        root = None

    ancestors: list[OriginalPost] = []
    seen = {post.post_id}
    cursor = parent
    while cursor is not None and cursor.post_id not in seen and len(ancestors) < 6:
        seen.add(cursor.post_id)
        ancestors.append(cursor)
        next_parent_id = cursor.metadata["reply_to_id"]
        next_parent = posts.get(next_parent_id) if next_parent_id else None
        if next_parent is not None and next_parent.post_id not in seen:
            cursor = next_parent
        else:
            break

    ancestors.reverse()
    if root is not None and root.post_id not in seen:
        ancestors.insert(0, root)

    conversation_history = []
    for idx, item in enumerate(ancestors):
        if root is not None and item.post_id == root.post_id:
            role_label = "Ausgangspost (Original Post)"
        elif parent is not None and item.post_id == parent.post_id:
            role_label = "Direkte Vorantwort (Reply To)"
        else:
            role_label = f"Vorherige Antwort #{idx}"
        conversation_history.append(
            {
                "post_id": item.post_id,
                "role": role_label,
                "text": item.text,
            }
        )

    return {
        "topic": data["topic"] or (root.metadata["topic"] if root else ""),
        "type": data["post_type"],
        "root_post": root.text if root else "",
        "parent_post": parent.text if parent else "",
        "conversation_history": conversation_history,
    }


def _csv_file_values(row: dict) -> dict[str, str]:
    """Render a validated row in the exact CSV 2 column order."""
    formatted: dict[str, str] = {}
    for key in CSV2_FIELDS:
        value = row.get(key, "")
        if value is None:
            formatted[key] = ""
        elif isinstance(value, str):
            formatted[key] = spreadsheet_cell(value)
        else:
            formatted[key] = str(value)
    return formatted


# ---------------------------------------------------------------------------
# Atomares Schreiben, Validieren & inkrementelles Erweitern von CSV 2
# ---------------------------------------------------------------------------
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
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter=",")
            writer.writeheader()
            writer.writerows(map(_csv_file_values, rows))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _validate_csv_export(path: Path, posts: dict[str, OriginalPost], rows: list[dict]) -> None:
    """Verify the complete staged export against validated snippets and CSV 1 metadata."""
    post_ids = set()
    snippet_ids = set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=",", strict=True)
            if tuple(reader.fieldnames or ()) != CSV2_FIELDS:
                raise ValueError("Die Spalten in CSV 2 entsprechen nicht dem Ausgabeschema.")
            for expected, actual in zip_longest(rows, reader):
                if expected is None or actual is None:
                    raise ValueError(
                        "Die Zeilenzahl in CSV 2 weicht von den geprüften Ergebnissen ab."
                    )
                identity = expected["post_id"]
                post = posts.get(identity)
                expected_vals = _csv_file_values(expected)
                if (
                    post is None
                    or actual != expected_vals
                    or actual["snippet_id"] in snippet_ids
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
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def read_existing_csv2_rows(path: Path) -> list[dict[str, str]]:
    """Read already-published CSV 2 rows, auto-normalizing previous Title-Case headers if present."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw_text = stream.read()
    if not raw_text.strip():
        return []
    reader = csv_reader(raw_text)
    fieldnames = tuple(reader.fieldnames or ())
    if fieldnames == CSV2_FIELDS:
        return [{field: row.get(field, "") or "" for field in CSV2_FIELDS} for row in reader]

    # Nahtlose Übernahme, falls bestehende csv2.csv noch alte Title-Case-Header nutzt
    if "Snippet ID" in fieldnames and "Post ID" in fieldnames:
        migrated: list[dict[str, str]] = []
        for row in reader:
            normalized = {field: "" for field in CSV2_FIELDS}
            for old_col, val in row.items():
                target = LEGACY_TITLE_TO_SNAKE.get(old_col, old_col)
                if target in normalized:
                    normalized[target] = val or ""
            migrated.append(normalized)
        return migrated

    return []


def append_csv2_atomic(
    path: Path,
    existing_rows: list[dict[str, str]],
    new_rows: list[dict],
) -> list[dict[str, str]]:
    """Format only newly classified rows, merge with existing CSV 2 rows, and save atomically."""
    formatted_new = [_csv_file_values(row) for row in new_rows]
    combined = [*existing_rows, *formatted_new]
    path.parent.mkdir(parents=True, exist_ok=True)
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
            writer = csv.DictWriter(stream, fieldnames=CSV2_FIELDS, delimiter=",")
            writer.writeheader()
            writer.writerows(combined)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return combined


def delete_csv2_rows(path: Path, snippet_ids: list[str]) -> dict[str, int]:
    """Entfernt einzelne ausgewählte Snippets anhand ihrer `snippet_id` atomar aus CSV 2."""
    targets = {str(sid).strip() for sid in snippet_ids if str(sid).strip()}
    if not targets or not path.exists():
        return {"removed": 0, "remaining": 0}

    existing_rows = read_existing_csv2_rows(path)
    if not existing_rows:
        return {"removed": 0, "remaining": 0}

    remaining_rows = [row for row in existing_rows if (row.get("snippet_id") or "").strip() not in targets]
    removed = len(existing_rows) - len(remaining_rows)

    if removed > 0:
        path.parent.mkdir(parents=True, exist_ok=True)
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
                writer = csv.DictWriter(stream, fieldnames=CSV2_FIELDS, delimiter=",")
                writer.writeheader()
                writer.writerows(remaining_rows)
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    return {"removed": removed, "remaining": len(remaining_rows)}
