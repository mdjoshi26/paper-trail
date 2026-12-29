from __future__ import annotations

import re
from dataclasses import dataclass, field


NUMBERED_HEADING = re.compile(
    r"^(?P<number>\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,4}\.)\s+(?P<title>[A-Z][A-Za-z0-9 ,:&\-/()']{2,80})$"
)
# Unnumbered headings are accepted only for names that rarely start a table row or sentence.
NAMED_HEADING = re.compile(
    r"^(?P<title>abstract|introduction|related work|background|conclusions?|"
    r"conclusions? and future work|limitations|references|bibliography|acknowledge?ments|"
    r"appendix(?: [a-z])?)$",
    re.IGNORECASE,
)
# PDF text extraction renders small-caps headings as "I NTRODUCTION"; rejoin the split letter.
SMALL_CAPS_SPLIT = re.compile(r"\b([A-Z]) (?=[A-Z]{2,})")
STOP_SECTIONS = ("references", "bibliography")

# Some PDFs embed fonts whose glyph codes are offset by 29 from Unicode, so pypdf returns
# "$FW\x03\x14" for "Act 1" (\x03 is the shifted space). Shifted text never contains
# lowercase letters (they map from uppercase codes), so a space-separated run of tokens
# drawn only from the shiftable range, holding at least one control character, is shifted
# back as a whole; this also recovers words that pypdf split with a real space.
SHIFTED_FONT_OFFSET = 29
_SHIFTABLE = r"[\x01-\x08\x0b\x0c\x0e-\x1f!-\x5d]"
SHIFTED_RUN = re.compile(rf"{_SHIFTABLE}+(?: +{_SHIFTABLE}+)*")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Glyph-mapped fonts with no recoverable encoding come out as runs of accented Latin and
# IPA letters (U+0100-U+02FF); a chunk dominated by them carries no usable text.
UNREADABLE_CHARS = re.compile(r"[\u0100-\u02ff]")
MAX_UNREADABLE_SHARE = 0.15

# Order matters: the first keyword found in a heading decides its section type. Keywords
# are word prefixes ("experiment" covers "Experiments"); "abstract" is matched separately
# because headings such as "Abstractive Question Answering" are not the abstract.
SECTION_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("introduction", "introduction"),
    ("related", "related_work"),
    ("background", "background"),
    ("preliminar", "background"),
    ("conclusion", "conclusion"),
    ("limitation", "conclusion"),
    ("future work", "conclusion"),
    ("ablation", "analysis"),
    ("analysis", "analysis"),
    ("discussion", "analysis"),
    ("experiment", "experiments"),
    ("evaluation", "experiments"),
    ("result", "experiments"),
    ("benchmark", "experiments"),
    ("setup", "experiments"),
    ("method", "method"),
    ("approach", "method"),
    ("framework", "method"),
    ("architecture", "method"),
    ("algorithm", "method"),
    ("model", "method"),
    ("appendix", "appendix"),
    ("acknowledg", "acknowledgements"),
)


@dataclass(slots=True)
class Section:
    heading: str
    section_type: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    text: str
    section: str
    section_type: str
    chunk_index: int


def classify_heading(heading: str) -> str | None:
    lowered = heading.lower().strip()
    if lowered == "abstract":
        return "abstract"
    for keyword, section_type in SECTION_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword)}", lowered):
            return section_type
    return None


def _match_heading(line: str) -> tuple[str, bool] | None:
    """Return (heading title, is_subsection) when a line looks like a paper section heading."""
    if len(line) > 90:
        return None
    numbered = NUMBERED_HEADING.match(line)
    if numbered:
        title = numbered.group("title").strip()
        if len(title.split()) > 10 or title.endswith((",", ";", ":")):
            return None
        return title, "." in numbered.group("number").rstrip(".")
    if NAMED_HEADING.match(line):
        return line, False
    return None


def split_sections(raw_text: str) -> list[Section]:
    """Split extracted paper text into sections; everything after References is dropped."""
    front = Section(heading="Front matter", section_type="front")
    sections = [front]
    current_top_type = "front"
    for raw_line in raw_text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        match = _match_heading(SMALL_CAPS_SPLIT.sub(r"\1", line))
        if match is None:
            sections[-1].lines.append(line)
            continue
        title, is_subsection = match
        if title.lower().startswith(STOP_SECTIONS):
            break
        section_type = classify_heading(title)
        if section_type is None:
            section_type = current_top_type if is_subsection else "body"
        if not is_subsection:
            current_top_type = section_type
        sections.append(Section(heading=title, section_type=section_type))

    if front.lines and "abstract" in front.text[:4_000].lower():
        front.section_type = "abstract"
    return [section for section in _split_acknowledgements(sections) if section.lines]


def _split_acknowledgements(sections: list[Section], limit: int = 3_000) -> list[Section]:
    """Drop acknowledgement text but keep appendix material that some papers place after it."""
    result: list[Section] = []
    for section in sections:
        if section.section_type != "acknowledgements":
            result.append(section)
            continue
        consumed = 0
        for index, line in enumerate(section.lines):
            consumed += len(line) + 1
            if consumed > limit:
                result.append(
                    Section(heading="Appendix", section_type="appendix", lines=section.lines[index:])
                )
                break
    return result


def chunk_text(text: str, size: int = 1_400, overlap: int = 220) -> list[str]:
    if size <= overlap:
        raise ValueError("Chunk size must be larger than overlap")
    normalized = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + size)
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(normalized[start:end].strip())
        if end == len(normalized):
            break
        start = end - overlap
    return [chunk for chunk in chunks if len(chunk) >= 80]


def _shift(token: str) -> str:
    return "".join(chr(ord(char) + SHIFTED_FONT_OFFSET) for char in token)


def _unshift_run(match: re.Match[str]) -> str:
    run = match.group(0)
    # \x03 is the shifted space; math fonts also emit control characters but never it.
    if "\x03" not in run or len(run) < 6:
        return run
    letters = [char for char in _shift(run.replace(" ", "")) if char.isalpha()]
    if not letters or sum(char.islower() for char in letters) / len(letters) < 0.6:
        return run
    # Keep real neighbours such as "1:" that the run swallowed: a token without a control
    # character is shifted only when that yields a word (it then contains lowercase).
    tokens = []
    for token in run.split(" "):
        moved = _shift(token)
        tokens.append(moved if CONTROL_CHARS.search(token) or any(c.islower() for c in moved) else token)
    return " ".join(tokens)


def repair_extracted_text(raw_text: str) -> str:
    """Undo the offset-font encoding where possible and drop leftover control characters."""
    return CONTROL_CHARS.sub(" ", SHIFTED_RUN.sub(_unshift_run, raw_text))


def is_unreadable(text: str) -> bool:
    letters = sum(char.isalpha() for char in text)
    return letters > 0 and len(UNREADABLE_CHARS.findall(text)) / letters > MAX_UNREADABLE_SHARE


def chunk_paper(paper_id: str, raw_text: str, *, size: int = 1_400, overlap: int = 220) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    for section in split_sections(repair_extracted_text(raw_text)):
        for chunk in chunk_text(section.text, size=size, overlap=overlap):
            if is_unreadable(chunk):
                continue
            index = len(records)
            records.append(
                ChunkRecord(
                    chunk_id=f"{paper_id}#c{index:03d}",
                    text=chunk,
                    section=section.heading,
                    section_type=section.section_type,
                    chunk_index=index,
                )
            )
    return records
