"""Make focused local reviewer edits, keeping scientific and editorial marks distinct."""
from copy import deepcopy
from pathlib import Path
from tempfile import gettempdir

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
F=HERE/"figures"
FINAL=ROOT/"findings/04_deliverables/Final_Revision"
MARKED=FINAL/"Manuscript_Highlighted.docx"
YELLOW=WD_COLOR_INDEX.YELLOW
BLUE=WD_COLOR_INDEX.TURQUOISE


def save(d,path):
    tmp=path.with_name(path.stem+".focused.tmp.docx")
    d.save(tmp)
    try:
        tmp.replace(path)
        return path
    except PermissionError:
        new=path.with_name(path.stem+"_Focused_Review.docx")
        tmp.replace(new)
        return new


def replace_paragraph(p,text,color=None):
    props=next((deepcopy(r._r.rPr) for r in p.runs if r.text.strip() and r._r.rPr is not None),None)
    assert not p._p.xpath(".//w:drawing|.//m:oMath|.//w:fldChar")
    p.clear()
    run=p.add_run(text)
    if props is not None:
        run._r.insert(0,props)
    run.font.highlight_color=color


def highlight_span(p,word,color):
    start=p.text.index(word)
    stop=start+len(word)
    offset=0
    for run in list(p.runs):
        end=offset+len(run.text)
        if offset<stop and end>start:
            assert not run._r.xpath(".//w:drawing|.//w:fldChar")
            text=run.text
            left=max(0,start-offset)
            right=min(len(text),stop-offset)
            parts=[(text[:left],run.font.highlight_color),(text[left:right],color),
                   (text[right:],run.font.highlight_color)]
            for content,mark in parts:
                if not content:
                    continue
                new=p.add_run(content)
                if run._r.rPr is not None:
                    new._r.insert(0,deepcopy(run._r.rPr))
                new.font.highlight_color=mark
                run._r.addprevious(new._r)
            run._r.getparent().remove(run._r)
        offset=end


def image_in_place(doc,para,filename):
    from PIL import Image

    shape=para._p.xpath(".//w:drawing")[0]
    blip=next(shape.iter(qn("a:blip")))
    rid,_=doc.part.get_or_add_image(str(filename))
    blip.set(qn("r:embed"),rid)
    size=next(shape.iter(qn("wp:extent")))
    width=int(size.get("cx"))
    with Image.open(filename) as im:
        height=round(width*im.height/im.width)
    size.set("cy",str(height))
    for internal in shape.iter(qn("a:ext")):
        if internal.getparent().tag==qn("a:xfrm"):
            internal.set("cx",str(width))
            internal.set("cy",str(height))


def new_manuscripts():
    d=Document(MARKED)
    p=d.paragraphs
    imp="In the archived XGBoost analysis, mode Mendeleev number and volume per atom ranked first and second for the distance-defined labels."
    assert "In a separate bond valence" in p[9].text
    old=p[9].text
    text=old.replace("In a separate bond valence",imp+" In a separate bond valence",1)
    replace_paragraph(p[9],text,YELLOW)
    p[149].add_run(" "+imp).font.highlight_color=YELLOW
    replace_paragraph(p[78],(
        "The prepared dataset uses 44 descriptors. We reproduced the exact descriptor list by excluding "
        "identifiers, the text crystal-system field and target-derived outputs, then removing 20 constant "
        "columns and applying the reported Pearson cutoff of |r| > 0.75 to the full input in column order. "
        "Applying the same rule to either reconstructed historical training partition retained 46 descriptors. "
        "The original selection script is unavailable, so training-only selection could not be established."
    ),YELLOW)
    replace_paragraph(p[103],(
        "Table 2. Validation and test results from the saved TabPFN baseline on its stratified 60/20/20 split."
    ),YELLOW)
    # Table 2 had no traceable training metrics. Show only documented partitions.
    table=d.tables[3]
    for row in table.rows:
        cell=row.cells[1]._tc
        cell.getparent().remove(cell)
    grid=table._tbl.tblGrid
    grid.remove(grid.gridCol_lst[1])
    # Table 3 compares the common four-model historical archive. TabPFN remains in Table 2.
    table3=d.tables[4]
    assert str(table3.cell(1,0).text).strip()=="TabPFN"
    table3._tbl.remove(table3.rows[1]._tr)
    assert all(c.text.strip() and c.text.strip() not in {"—","-"} for row in table3.rows for c in row.cells)
    replace_paragraph(p[110],(
        "Table 3. Archived test scores for the four conventional classifiers on the 70/15/15 split. "
        "The TabPFN baseline used a separate split and appears in Table 2."
    ),YELLOW)
    replace_paragraph(p[112],(
        "† Average precision corresponds to the displayed strategy. For the XGBoost tie, 0.9601 is for "
        "weighting plus threshold tuning and 0.9703 is for SMOTE-NC."
    ),YELLOW)
    replace_paragraph(p[115],(
        "The saved TabPFN baseline is reported separately. Its threshold-tuned and SMOTE-NC results "
        "could not be traced to verified predictions."
    ),YELLOW)
    replace_paragraph(p[123],(
        "The shortlist contains 15 bromide structures and 13 distinct compositions. LiCaPrBr₆ and LiCaSmBr₆ "
        "each appear as both P4₂nm and P6₃22 polymorphs. The four space groups are P4₂nm (6), P6₃22 (5), "
        "Pa−3 (3) and Cmmm (1). Compounds with different formulas remain chemically distinct even when "
        "they share a space group. We assigned symmetry from the supplied CIFs at 0.01 Å tolerance."
    ),YELLOW)
    replace_paragraph(p[145],(
        "For the six accepted MD fits, Table S7 pairs each conductivity with its fine-grid BVSE barriers. "
        "A lower barrier can favor faster lithium motion when other transport properties are comparable. "
        "The 3D barrier gives Spearman ρ = −0.17 (exact two-sided p = 0.75) and Pearson r = −0.14 "
        "(p = 0.75). Table S8 gives all dimensions. The earlier ρ = −0.43 describes the two archived "
        "conductivity columns, whose calculation is explained in §3.3. The six fits provide little "
        "evidence of rank agreement. The Nernst–Einstein estimates use lithium self-diffusion."
    ),YELLOW)

    for index,word in [(12,"Li₁₀GeP₂S₁₂"),(44,"[24]"),(77,"[28]"),(91,"[32]")]:
        highlight_span(p[index],word,BLUE)

    for idx,cidx,asset,caption in [
        (79,80,"Figure_3_descriptor_correlations.png",
         "Figure 3. Pearson correlations among the archived 44 descriptors. Axis indices are listed in Table S1."),
        (116,117,"Figure_6_SMOTE_sensitivity.png",
         "Figure 6. Archived test F1 for the four conventional models at three SMOTE-NC training shares."),
        (135,136,"Figure_8_LiCaTbBr6_two_MSD_fits.png",
         "Figure 8. Lithium MSD from the existing LiCaTbBr₆ trajectory at 300 K. Dashed lines show the "
         "alternative fits over (a) 20–500 ps and (b) 100–720 ps. Shading marks each fitted interval.")
    ]:
        image_in_place(d,p[idx],F/asset)
        replace_paragraph(p[cidx],caption,BLUE)

    word_count=len(p[9].text.split())
    marked=save(d,MARKED)
    for element in d._element.xpath(".//w:highlight"):
        element.getparent().remove(element)
    clean=save(d,FINAL/"Manuscript_Clean.docx")
    a=Document(marked)
    b=Document(clean)
    extract=lambda x:[e.text for e in x._element.xpath(".//w:t|.//m:t")]
    assert extract(a)==extract(b)
    names={str(e.attrib) for e in a._element.xpath(".//w:highlight")}
    assert any("cyan" in s for s in names) and any("yellow" in s for s in names)
    return marked,clean,word_count


def new_response(word_count):
    path=FINAL/"Response_to_Reviewers_Final.docx"
    d=Document(path)
    p=d.paragraphs
    replace_paragraph(p[3],(
        "Thank you for asking us to check the conductivity calculations and candidate ranking. "
        "Our audit showed that the archived screening field was a geometric quantity in Å⁻¹. "
        "We corrected the interpretation of the 572 selections and the historical classifier scores. "
        "The calculation is documented in §3.3. Separate BVlain calculations now provide explicit "
        "energy barriers for the follow-up comparison."
    ))
    replace_paragraph(p[4],(
        "The revised title is “Multistage Screening and Molecular Dynamics Assessment of Lithium Solid-State "
        "Electrolytes.” Yellow marks scientific or numerical changes. Blue marks formula and citation "
        "corrections and figure readability edits. The locations below distinguish manuscript edits from "
        "response summaries and identify the relevant supplementary evidence."
    ))
    changes={
      "R1.1":(
        "The detailed results confirm that class weighting (0.8495) exceeds SMOTE-NC (0.8478) for Random Forest. "
        "The corrected unweighted F1 of 0.8706 is higher than both. Logistic Regression gave 0.8372 unweighted "
        "and 0.8324 with SMOTE-NC. Gradient Boosting gave 0.8715 with SMOTE-NC and 0.8851 with weighting plus "
        "threshold tuning. Table 3 now presents the four conventional classifiers. Table 2 reports the "
        "separately split TabPFN baseline using the available validation and test values.",
        "Manuscript. Tables 2–3, §4.4, Figure 6 and Conclusions."
      ),
      "R1.2":(
        "We agree that the ranking in Figure 7 should be reflected in the text. The archived XGBoost panel "
        "ranks mode Mendeleev number and volume per atom first and second. We report those two descriptors "
        "in the abstract and conclusions and identify the panel as XGBoost.",
        "Manuscript. Abstract, §4.5, Figure 7 and Conclusions. Descriptor key in Table S1."
      ),
      "R1.3":(
        "Applying the reported Pearson cutoff to all 8,006 rows reproduced the 44 archived features. "
        "Applying the same rule to either reconstructed historical training partition retained 46. The "
        "original script is unavailable, so we cannot verify training-only feature selection. "
        "SMOTE-NC was applied only to training rows. The archived summary selected the ratio using test F1. "
        "The saved validation F1 independently favored 20% among the 20%, 30% and 40% shares for all four "
        "conventional classifiers.",
        "Manuscript. §§3.4–3.6 and 4.4. Feature list in Table S1 and ratio comparison in Figure 6."
      ),
      "R1.4":(
        "A single assumed A ≈ 1.0 × 10⁴ S K cm⁻¹ reproduces the archived Table 4 columns for all compounds. "
        "The 300 K column was obtained by evaluating Equation (1) at 300 K. We evaluated the same expression "
        "separately at 800 and 1200 K. The records provide no independent calibration for the common prefactor.",
        "Manuscript. §3.3, Equation (1) and Table 4."
      ),
      "R1.5":(
        "Figure S1 shows the MSD curves for all six accepted fits. Table S2 reports each original window, "
        "self-diffusion coefficient and R². Table S3 reports the three common windows. Only LiCaTbBr₆, "
        "LiCaHoBr₆ and P4₂nm LiCaSmBr₆ met the R² cutoff in all three. We redrew the two LiCaTbBr₆ "
        "alternative fits in separate panels in Figure 8, directly from the recovered trajectory's "
        "time-origin-averaged MSD. The fits quantify within-trajectory sensitivity. The available runs "
        "do not give between-run uncertainty.",
        "Manuscript. §§3.8 and 4.7 and Figure 8. Supporting evidence in Figure S1 and Tables S2–S3."
      ),
      "R1.6":(
        "We corrected LGPS to Li₁₀GeP₂S₁₂ and aligned the pymatgen, Matminer and CHGNet citations to "
        "[24], [28] and [32]. The in-text references first appear in sequence from [1] to [34]. These "
        "formula and citation corrections are marked blue.",
        "Manuscript. Introduction, §§3.1, 3.4 and 3.8, and reference list."
      ),
      "R2.1":(
        "We agree that the phrase “strongest validated candidate” overstated the result. LiCaTbBr₆ "
        "gave the largest predicted conductivity among the accepted fits. Its 13.2 mS/cm at 300 K "
        "comes from a single CHGNet trajectory and identifies a candidate for further validation.",
        "Manuscript. Introduction, Abstract and Conclusions. Supporting estimate in Table S2."
      ),
      "R2.2":(
        "The 20–720 ps reference fit gave 13.1668 mS/cm (R² = 0.99957). Refitting the existing trajectory "
        "over 20–500 ps gave 13.1686 mS/cm (R² = 0.99951), a 0.014% increase. Refitting over 100–720 ps gave "
        "13.2070 mS/cm (R² = 0.99948), a 0.305% increase. These are three fits from one trajectory.",
        "Response summary. §4.7 and Table S3 retain the refit values. Figure 8 displays both alternative fits."
      ),
      "R2.3":(
        "As noted in R1.4, a common assumed A ≈ 1.0 × 10⁴ S K cm⁻¹ reproduces the archived calculation. "
        "A common prefactor scales all values equally at 300 K and preserves their ranks. We reproduced the "
        "reported Spearman ρ = −0.43 (exact two-sided p = 0.419). For the separate 3D BVlain comparison with "
        "the six accepted MD conductivities, Spearman ρ was −0.17 (p = 0.75) and Pearson r was −0.14 "
        "(p = 0.75). The six fits provide little evidence of ranking agreement, so we withdrew the "
        "validation claim.",
        "Manuscript. §§3.3 and 5.4. All three barrier dimensions and exact tests in Tables S4 and S7–S8."
      ),
      "R2.4":(
        "The predicted conductivity for Cmmm Li₂CaBr₄ is 6.59 mS/cm at 300 K. The reported room-temperature "
        "measurement is 0.30 mS/cm (3.0 × 10⁻⁴ S/cm), so the prediction is about 22 times higher. "
        "Example 17 of CN112397779A [34] gives the composition but no phase assignment. We can compare "
        "the values at the composition level. Phase equivalence remains unresolved.",
        "Manuscript. §5.4 and reference [34]. Fit information in Tables S2–S3."
      ),
      "R2.5":(
        "We corrected Table 3 and the Conclusions. The detailed metrics give Random Forest F1 of 0.8706 "
        "unweighted, 0.8495 with weighting and 0.8478 with SMOTE-NC. Logistic Regression was highest "
        "unweighted at 0.8372. The Gradient Boosting SMOTE-NC value of 0.8715 now agrees with Figure 6. "
        "Its weighted and threshold-tuned F1 was 0.8851.",
        "Manuscript. §4.4, Table 3, Figure 6 and Conclusions. See R1.1."
      ),
      "R2.6":(
        "The 15 entries represent 13 distinct formulas and four space groups. LiCaPrBr₆ (mv-24017948 and "
        "mv-24114771) and LiCaSmBr₆ (mv-24017957 and mv-24114780) each occur as P4₂nm and P6₃22 polymorphs. "
        "A shared space group can also occur in different compositions, such as LiCaDyBr₆ and LiCaHoBr₆. "
        "Relative to Guo et al., the added result is a structure-specific CHGNet assessment. Only the "
        "P4₂nm Sm polymorph met the adopted fit criterion, so the data do not establish a quantitative "
        "conductivity difference between the two polymorphs.",
        "Manuscript. §§4.6 and 5.4, Tables 4–5 and reference [14]."
      ),
      "R2.7":(
        f"We shortened the abstract from 239 to {word_count} words. It states how candidates were selected, "
        "gives the result of the separate BVSE comparison and identifies the leading MD estimate as a "
        "single-trajectory prediction.",
        "Manuscript. Abstract."
      ),
      "R2.8":(
        "We increased label sizes and reduced tick density in Figure 3, simplified the axes and legend "
        "in Figure 6 and used separate panels for the two fits in Figure 8. The figures were regenerated "
        "from the project descriptors, archived model scores and recovered MSD, respectively. Blue "
        "captions identify the changed layouts. Figure S1 shows all six recovered curves.",
        "Manuscript. Figures 3, 6 and 8. Supporting MSD curves in Figure S1."
      )
    }
    prompts={}
    for i,line in enumerate(p):
        if line.text not in changes:
            continue
        prompts[i+1]=p[i+1].text
        answer,where=changes[line.text]
        assert p[i+2].text.startswith("Response.") and p[i+3].text.startswith("Location.")
        p[i+2].clear()
        p[i+2].add_run("Response. ").bold=True
        p[i+2].add_run(answer)
        p[i+3].clear()
        prefix,body=where.split(". ",1)
        p[i+3].add_run(prefix+". ").bold=True
        p[i+3].add_run(body)
    assert len(prompts)==14
    result=save(d,path)
    reloaded=Document(result)
    assert all(reloaded.paragraphs[i].text==value for i,value in prompts.items())
    return result


if __name__=="__main__":
    marked,clean,n=new_manuscripts()
    response=new_response(n)
    updated="\n".join(str(x.resolve()) for x in (marked,clean,response))
    (Path(gettempdir())/"electrolyte-focused-review-paths.txt").write_text(updated,encoding="utf8")
    print(updated)

