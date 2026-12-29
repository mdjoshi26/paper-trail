from app.chunking import chunk_paper, chunk_text, split_sections
from tests.conftest import PAPER_TEXT


def test_sections_are_typed_and_references_dropped() -> None:
    sections = split_sections(PAPER_TEXT)
    types = [section.section_type for section in sections]
    assert types[:2] == ["front", "abstract"]
    assert "introduction" in types and "experiments" in types
    assert not any("never be indexed" in section.text for section in sections)


def test_subsection_inherits_parent_type() -> None:
    sections = {section.heading: section.section_type for section in split_sections(PAPER_TEXT)}
    assert sections["Search Actions"] == sections["ReAct: Synergizing Reasoning and Acting"]


def test_sentence_starting_with_heading_word_is_not_a_heading() -> None:
    text = "1 Introduction\nResults are reported in Table 2 for every benchmark we tried.\nMore text follows here."
    assert [section.heading for section in split_sections(text)] == ["Introduction"]


def test_chunk_ids_are_ordered_per_paper() -> None:
    records = chunk_paper("2210.03629", PAPER_TEXT, size=200, overlap=40)
    assert records[0].chunk_id == "2210.03629#c000"
    assert [record.chunk_index for record in records] == list(range(len(records)))


def test_chunk_overlap() -> None:
    chunks = chunk_text("word " * 1_000, size=300, overlap=60)
    assert len(chunks) > 1 and all(len(chunk) <= 300 for chunk in chunks)


def test_small_caps_heading_and_appendix_after_acknowledgements() -> None:
    text = "1 I NTRODUCTION\nIntro text here.\nAcknowledgements\nWe thank our colleagues.\n" + "Table A1 appendix row\n" * 300
    sections = split_sections(text)
    assert sections[0].heading == "INTRODUCTION" and sections[0].section_type == "introduction"
    assert "We thank" not in " ".join(section.text for section in sections)
    assert sections[-1].section_type == "appendix"


def _shift(text: str) -> str:
    """Encode text the way the offset fonts in some arXiv PDFs come out of pypdf."""
    return "".join(chr(ord(char) - 29) for char in text)


def test_shifted_font_text_is_repaired() -> None:
    from app.chunking import repair_extracted_text

    garbled = f"Obs 1: {_shift('You open Drawer 1 and see a pepper shaker')} done."
    assert repair_extracted_text(garbled) == "Obs 1: You open Drawer 1 and see a pepper shaker done."


def test_math_control_characters_are_not_shifted() -> None:
    from app.chunking import repair_extracted_text

    # Math fonts emit control characters too, but never the shifted space (\x03).
    assert repair_extracted_text("loss \x1fL 4 QTKM") == "loss  L 4 QTKM"


def test_unreadable_glyph_chunks_are_dropped() -> None:
    from app.chunking import chunk_paper

    unreadable = "ˤĦòÊŗĮòíˤ ƚŗĵĭˤÊŝƜŗĵĮÊũŤŝʜˤđĮçĦũíđĮĈˤƛĎòˤŝĭòĦĦˤĵƙˤŝŔÊçòʛ " * 30
    readable = "We study retrieval-augmented generation over scientific papers. " * 8
    text = f"Abstract\n{readable}\n1 Introduction\n{unreadable}\n"
    chunks = chunk_paper("0000.00000", text)
    assert [chunk.section_type for chunk in chunks] == ["abstract"]


def test_abstractive_headings_are_not_the_abstract() -> None:
    from app.chunking import classify_heading

    assert classify_heading("Abstract") == "abstract"
    assert classify_heading("Abstractive Question Answering") != "abstract"
    assert classify_heading("Natural language signatures can abstract prompting") != "abstract"
    assert classify_heading("Experiments") == "experiments"
    assert classify_heading("Acknowledgements") == "acknowledgements"
