"""PDF loader: headings detected by font size, page numbers kept, sections not merged."""
import pymupdf

from forgemind.ingest.chunker import chunk_sections
from forgemind.ingest.loaders import load_pdf


def _make_pdf(path):
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 80), "Pump Cavitation", fontsize=18)
    p1.insert_text((72, 110), "Cavitation happens when NPSH available falls below NPSH required.", fontsize=10)
    p1.insert_text((72, 125), "Clean the suction strainer and raise the tank level.", fontsize=10)
    p2 = doc.new_page()
    p2.insert_text((72, 80), "Seal Leakage", fontsize=18)
    p2.insert_text((72, 110), "Never run the pump dry because it burns the seal faces.", fontsize=10)
    doc.save(path)


def test_pdf_sections_and_pages(tmp_path):
    pdf = tmp_path / "pump_manual.pdf"
    _make_pdf(pdf)
    sections = list(load_pdf(pdf))
    by_heading = {s.heading: s for s in sections}
    assert by_heading["Pump Cavitation"].page == 1 and "NPSH" in by_heading["Pump Cavitation"].text
    assert by_heading["Seal Leakage"].page == 2 and "dry" in by_heading["Seal Leakage"].text
    chunks = list(chunk_sections(sections, 100, 10))
    assert {c.page for c in chunks} == {1, 2}
    assert chunks[0].citation().startswith("pump manual, p.1")
