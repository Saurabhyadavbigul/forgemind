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


def _make_book(path, n_pages=4):
    """Pages with a running header, a footer with page number, and real content."""
    doc = pymupdf.open()
    for n in range(1, n_pages + 1):
        p = doc.new_page()                                       # 595 x 842
        p.insert_text((72, 30), "ACME PUMP SOURCEBOOK", fontsize=9)
        p.insert_text((72, 820), f"{n}  |  Acme Industrial Manual", fontsize=9)
        p.insert_text((290, 835), str(n), fontsize=9)
        p.insert_text((72, 100), f"Pump Topic {n}", fontsize=18)
        p.insert_text((72, 130), f"Body text for topic {n} explains the check in plain words.", fontsize=10)
        p.insert_text((72, 145), "Inspect the seal and the bearings before every start.", fontsize=10)
    p = doc[0]
    p.insert_text((72, 200), "Seal Leakage and", fontsize=18)        # two-line heading
    p.insert_text((72, 222), "Bearing Failures", fontsize=18)
    p.insert_text((72, 250), "Replace worn seals and check the shaft for scoring.", fontsize=10)
    tw = pymupdf.TextWriter(p.rect)                                     # run-in bold heading, one line
    tw.append((72, 280), "Dryers.", font=pymupdf.Font("hebo"), fontsize=10)
    tw.append(tw.last_point, " Drain the condensate daily to protect the line.", font=pymupdf.Font("helv"), fontsize=10)
    tw.write_text(p)
    doc.save(path)


def test_pdf_running_headers_footers_and_page_numbers_removed(tmp_path):
    pdf = tmp_path / "book.pdf"
    _make_book(pdf)
    sections = list(load_pdf(pdf))
    everything = " ".join(s.heading + " " + s.text for s in sections)
    assert "ACME PUMP SOURCEBOOK" not in everything and "Acme Industrial Manual" not in everything
    assert not any(s.text.strip().isdigit() or s.heading.strip().isdigit() for s in sections)
    headings = {s.heading for s in sections}
    assert {"Pump Topic 1", "Pump Topic 4"} <= headings
    assert "Seal Leakage and Bearing Failures" in headings                  # multi-line heading merged
    dryers = next(s for s in sections if s.heading == "Dryers")            # run-in heading split off
    assert dryers.text.startswith("Drain the condensate")
    assert all("Inspect the seal" in s.text for s in sections if s.heading.startswith("Pump Topic"))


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
