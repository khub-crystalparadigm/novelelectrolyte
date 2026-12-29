"""Verify the Word revision and add printed line references to the draft response."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
from tempfile import gettempdir

from docx import Document
import fitz

from audit_data import ROOT

OUT = ROOT / "findings/04_deliverables"
ANCHORS = {
    "R1.1": ["The archived test scores for Random Forest", "Table 3. Archived test scores", "Figure 6. Archived test F1"],
    "R1.2": ["Figure 7 ranks mode Mendeleev number", "The observed feature rankings"],
    "R1.3": ["The supplied model matrix contains", "The archived conventional-model study tuned"],
    "R1.4": ["The archived Table 4 values", "Table 4. Archived shortlist"],
    "R1.5": ["The reported CHGNet MD", "Six of the 15 fits met"],
    "R1.6": ["Established examples of lithium", "Python Materials Genomics", "A secondary feature set"],
    "R2.1": ["gave the highest conductivity predicted"],
    "R2.2": ["The 20–720 ps reference fit", "Figure 8. Reconstructed"],
    "R2.3": ["The archived Table 4 values", "For the six accepted MD fits"],
    "R2.4": ["CN112397779A reports"],
    "R2.5": ["Table 3. Archived test scores", "The archived screening retained"],
    "R2.6": ["The archived shortlist comprises 15 bromide", "Table 5. Archived 300 K"],
    "R2.7": ["We assessed a multistage screening workflow"],
    "R2.8": ["Figure 1. Structure counts", "Figure 5. Test confusion matrix", "Figure 6. Archived test F1", "Figure 8. Reconstructed"],
}


def anchor_lines(pdf_path):
    anchors = {}
    with fitz.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, 1):
            rows = page.get_text("words")
            numbers = [(w[1], int(w[4])) for w in rows if w[0] > page.rect.width - 29 and w[4].isdigit()]
            for phrases in ANCHORS.values():
                for phrase in phrases:
                    if phrase in anchors:
                        continue
                    matches = page.search_for(phrase)
                    if matches and numbers:
                        lines = sorted({min(numbers, key=lambda n: abs(n[0]-m.y0))[1] for m in matches})
                        anchors[phrase] = [page_num, lines]
    return anchors


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--render-dir", type=Path, default=Path(gettempdir()) / "electrolyte-word-review")
    args = parser.parse_args()
    draft = Document(OUT / "Manuscript_DRAFT_not_for_submission.docx")
    assert draft._element.xpath(".//w:lnNumType")
    assert not any("razorpay.com" in (n.text or "") for n in draft._element.xpath(".//w:instrText"))
    assert not any(rel.is_external and "razorpay.com" in rel.target_ref for rel in draft.part.rels.values())
    assert draft._element.xpath(".//m:num//m:t[text()='−']")
    assert len(draft.tables) == 7
    abstract = draft.paragraphs[9].text
    assert len(abstract.split()) <= 200
    pending_notes = [p.text for p in draft.paragraphs if "[PENDING:" in p.text]
    assert not pending_notes, pending_notes

    reference_order = []
    for p in draft.paragraphs:
        if p.style.name == "Bibliographic entry":
            break
        for group in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", p.text):
            for n in map(int, group.split(",")):
                if n not in reference_order:
                    reference_order.append(n)
    bibliography = [p for p in draft.paragraphs if p.style.name == "Bibliographic entry"]
    assert len(bibliography) == 34 and "CN112397779A" in bibliography[-1].text
    assert reference_order == list(range(1, len(bibliography) + 1)), reference_order

    original = Document(ROOT / "Response to Reviewer's comments.docx")
    response_path = OUT / "Response_to_Reviewers.docx"
    response = Document(response_path)
    response_text = [p.text for p in response.paragraphs]
    offset = 0
    for p in original.paragraphs:
        if p.text:
            offset = response_text.index(p.text, offset) + 1

    anchors = anchor_lines(args.render_dir / "Manuscript_DRAFT_not_for_submission.pdf")
    locators = {}
    for p in response.paragraphs:
        match = re.match(r"(?:Response:\s*)?(R[12]\.\d+)\s", p.text)
        if not match:
            continue
        review = match.group(1)
        refs = sorted({(page, n) for phrase in ANCHORS[review] if phrase in anchors
                       for page, numbers in [anchors[phrase]] for n in numbers})
        if not refs:
            raise ValueError(f"Could not verify a printed line locator for {review}")
        locators[review] = refs
        if "Draft line locator" not in p.text:
            number_text = ", ".join(str(n) for _, n in refs)
            p.add_run(f" Draft line locator{'s' if len(refs) > 1 else ''} {number_text}.")
    assert set(locators) == set(ANCHORS)
    response.save(response_path)
    report = {
        "abstract_words": len(abstract.split()), "original_reviewer_text_preserved": True,
        "complete_reviewer_responses": len(locators), "bibliography_first_use": reference_order,
        "draft_line_locators": locators, "unmatched_printed_phrases":
            [phrase for phrases in ANCHORS.values() for phrase in phrases if phrase not in anchors],
    }
    (ROOT / "findings/00_audit/Word_Verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
