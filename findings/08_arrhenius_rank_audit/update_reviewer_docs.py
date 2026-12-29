"""Update local R2.3 replies and append the raw-value correlation check."""
from pathlib import Path
from tempfile import gettempdir

import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"findings/04_deliverables"
FINAL = OUT/"Final_Revision"


def save(path, doc):
    temp = path.with_name(path.stem+".r23.tmp.docx")
    doc.save(temp)
    try:
        temp.replace(path)
        return path
    except PermissionError:
        alternate = path.with_name(path.stem+"_R2.3_Updated.docx")
        temp.replace(alternate)
        return alternate


def supplement():
    source=FINAL/"Supplementary_Information.docx"
    d=Document(source)
    if any(p.text.startswith("Table S8.") for p in d.paragraphs):
        return source
    s = pd.read_csv(HERE/"correlation_summary.csv").set_index(["comparison","method"])
    heading=d.add_heading("Table S8. Rank and linear correlations for the six accepted MD fits",2)
    heading.paragraph_format.page_break_before=True
    d.add_paragraph(
        "The original comparison pairs the archived conductivity column reconstructed in §3.3 "
        "with the archived MD conductivity. The follow-up pairs each 0.10 Å-grid BVlain barrier "
        "in Table S7 with the recovered conductivity at 300 K. Pearson coefficients use the raw "
        "paired values. Spearman coefficients use average ranks for ties. For both statistics, "
        "the two-sided p value is the fraction of the 720 possible MD assignments with an "
        "absolute coefficient at least as large as the observed coefficient."
    )
    rows = [["Comparison with MD","Spearman ρ","Exact p","Pearson r","Exact p"]]
    compare = [("Archived conductivity", "Original Table 4 conductivity against archived MD")]
    compare += [(dim+" barrier", f"Fine E_{dim} barrier against re-fitted MD") for dim in ("1D","2D","3D")]
    for label,key in compare:
        a=s.loc[key,"Spearman"]
        b=s.loc[key,"Pearson (raw MD)"]
        rows.append([label,f"{a.coefficient:.3f}",f"{a.exact_p:.3f}",f"{b.coefficient:.3f}",f"{b.exact_p:.3f}"])
    t=d.add_table(rows=1,cols=5)
    t.style="Table Grid"
    t.autofit=False
    widths=[2.2,1.05,.85,1.05,.85]
    for column,width in zip(t.columns,widths):
        column.width=Inches(width)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for j,items in enumerate(rows):
        cells=(t.rows[0] if j==0 else t.add_row()).cells
        for cell,width,text in zip(cells,widths,items):
            cell.width=Inches(width)
            run=cell.paragraphs[0].add_run(text)
            run.bold=j==0
            run.font.size=Pt(10)
    d.add_paragraph(
        "Changing a positive common Arrhenius prefactor scales the original conductivity values "
        "equally at 300 K. It preserves their order and both coefficients in the first row. "
        "Neither the rank nor the linear comparison provides clear evidence that the percolation "
        "barriers order MD conductivities in this six-material subset."
    )
    updated=save(source,d)
    assert len(Document(updated).tables)==8
    return updated


def response(path, final):
    d=Document(path)
    texts=[p.text for p in d.paragraphs]
    i=next(i for i,p in enumerate(d.paragraphs) if "Give the Arrhenius prefactor used in Equation 1" in p.text)+1
    p=d.paragraphs[i]
    assert p.text.startswith("Response. " if final else "Response: R2.3")
    p.clear()
    p.add_run("Response. " if final else "Response: ").bold=True
    if not final:
        p.add_run("R2.3  ")
    p.add_run(
        "A common assumed A of approximately 1.0 × 10⁴ S K cm⁻¹ reproduces the archived "
        "calculation (R1.4). At 300 K, changing this common positive A scales every value equally "
        "and preserves the ranks. We reproduced the original Spearman ρ = −0.43 "
        "(exact two-sided p = 0.419) for the archived and MD conductivity columns."
    )
    p.add_run().add_break()
    p.add_run(
        "We calculated 0.10 Å-grid BVlain barriers for the 15 shortlisted structures and compared "
        "them with the six accepted MD conductivities. The 1D, 2D and 3D Spearman coefficients "
        "were −0.30, −0.30 and −0.17 (p = 0.60, 0.60 and 0.75). Pearson’s r was "
        "−0.20, −0.24 and −0.14 (p = 0.67, 0.67 and 0.75). The exact two-sided tests "
        "used all 720 MD assignments (Table S8). We withdrew the ranking validation claim."
    )
    if final:
        d.paragraphs[i+1].clear()
        d.paragraphs[i+1].add_run("Location. ").bold=True
        d.paragraphs[i+1].add_run("§§3.3 and 5.4, Equation (1), Tables S4 and S6–S8.")
    else:
        p.add_run(" Draft line locators 203, 404.")
    updated=save(path,d)
    actual=[p.text for p in Document(updated).paragraphs]
    assert actual[:i]==texts[:i] and actual[i+(2 if final else 1):]==texts[i+(2 if final else 1):]
    assert "all 720" in actual[i] and "common positive A" in actual[i]
    return updated


if __name__ == "__main__":
    documents = [
        supplement(),
        response(FINAL/"Response_to_Reviewers_Final.docx",True),
        response(OUT/"Response_to_Reviewers_R1.4_Updated.docx",False),
    ]
    paths="\n".join(str(p.resolve()) for p in documents)
    (Path(gettempdir())/"electrolyte-r23-paths.txt").write_text(paths,encoding="utf8")
    print(paths)

