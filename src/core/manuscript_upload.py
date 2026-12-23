"""Read text manuscripts from browser uploads without extracting archives to disk.

A3 (Input formats): Supports .txt (UTF-8) and .docx (via python-docx, optional).
DOCX paragraphs are joined with double newlines to preserve passage boundaries.
"""
from io import BytesIO
from pathlib import PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

MAX_TEXT_BYTES = 200 * 1024 * 1024
MAX_MEMBERS = 10_000


def _docx_bytes(data):
    """Charge the inner document package against the same budget as a text upload."""
    try:
        with ZipFile(BytesIO(data)) as bundle:
            entries = bundle.infolist()
            size = sum(entry.file_size for entry in entries)
            if len(entries) > MAX_MEMBERS or max(size, len(data)) > MAX_TEXT_BYTES:
                raise ValueError("The expanded DOCX exceeds the document limits.")
            return max(size, len(data))
    except BadZipFile:
        raise ValueError("Choose a valid DOCX document.") from None


def _read_docx(data: bytes) -> str:
    """Extract plain text from a DOCX file (python-docx).

    Each non-empty paragraph is preserved as a separate line.  Consecutive
    paragraphs are separated by a blank line so the downstream parser treats them
    as distinct passages.  Raises ValueError when python-docx is unavailable or
    the data cannot be parsed.
    """
    try:
        from docx import Document
    except ImportError as exc:
        raise ValueError(
            "python-docx is required to read .docx files. "
            "Install it with: pip install python-docx"
        ) from exc
    _docx_bytes(data)
    try:
        doc = Document(BytesIO(data))
    except Exception:
        raise ValueError("Could not parse DOCX file. Check that it is a readable Word document.") from None
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    if not paragraphs:
        raise ValueError("The DOCX file contains no readable text paragraphs.")
    return "\n\n".join(paragraphs)


def episode_starts(text):
    return sorted({1, *(i for i, line in enumerate(text.splitlines(), 1)
                        if re.match(r"^\s*(?:episode|chapter|भाग|अध्याय)\s+[\d०-९]+\b", line, re.I))})


def split_episodes(text, starts):
    """Slice at editor-approved one-based line numbers without normalizing the source."""
    lines = text.splitlines(keepends=True)
    if not starts or starts[0] != 1 or starts != sorted(set(starts)) or starts[-1] > len(lines):
        raise ValueError("Start with line 1 and enter increasing, unique line numbers within the manuscript.")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    spans = []
    for number, (first, last) in enumerate(zip(starts, starts[1:] + [len(lines) + 1]), 1):
        start, end = offsets[first - 1], offsets[last - 1]
        if not text[start:end].strip():
            raise ValueError("Each episode must contain manuscript text.")
        spans.append(dict(part=f"Episode {number}", start=start, end=end, first_line=first))
    return spans


def read_uploads(files, zipped=False):
    parts = []
    total = 0

    def add(name, size, read):
        nonlocal total
        path = PurePosixPath(name.replace("\\", "/"))
        suffix = path.suffix.lower()
        if suffix not in (".txt", ".docx") or any(p.startswith(".") or p == "__MACOSX" for p in path.parts):
            return
        total += size
        if total > MAX_TEXT_BYTES:
            raise ValueError("The combined text exceeds 200 MB. Submit a smaller manuscript.")
        raw = read()
        if suffix == ".docx":
            total += _docx_bytes(raw) - size
            if total > MAX_TEXT_BYTES:
                raise ValueError("The combined expanded documents exceed 200 MB.")
            source = _read_docx(raw)
        else:
            try:
                source = raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Save {path.name} as UTF-8 text and upload it again.") from exc
        parts.append((path.with_suffix("").as_posix(), source))

    for f in files:
        if zipped:
            try:
                with ZipFile(BytesIO(f.getvalue())) as archive:
                    if len(archive.infolist()) > MAX_MEMBERS:
                        raise ValueError("Too many files in the ZIP. Submit a smaller archive.")
                    for member in archive.infolist():
                        if not member.is_dir():
                            add(member.filename, member.file_size, lambda: archive.read(member))
            except (BadZipFile, RuntimeError, NotImplementedError) as exc:
                raise ValueError("Upload a valid, unencrypted ZIP containing TXT or DOCX files.") from exc
        else:
            add(f.name, f.size, f.getvalue)
    if not parts:
        raise ValueError("Choose at least one .txt or .docx manuscript or episode file.")
    return parts
