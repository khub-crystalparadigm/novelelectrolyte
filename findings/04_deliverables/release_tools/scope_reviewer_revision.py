"""Build the focused revision from the original submission and verified figures."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import re
from shutil import copy2

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from build_delivery_assets import ROOT, FINAL


YELLOW = WD_COLOR_INDEX.YELLOW
BLUE = WD_COLOR_INDEX.TURQUOISE
ASSETS = FINAL / 'Figures_and_Tables'
REFITS = ROOT / 'findings/02_results/drive_md_refits'
ARCHIVED_FIGURES = ROOT / 'findings/02_results/figures'
TITLE = 'Multistage BVSE–Machine Learning Screening and Molecular Dynamics Validation for Solid-State Electrolyte Discovery'
ABSTRACT = (
    'We combined screening, machine-learning classification and targeted molecular dynamics (MD) to assess '
    'lithium solid-state electrolytes. Of 896,068 Matterverse entries, 8,006 structures passed stability, '
    'mechanical and electronic filters. The original screening criterion selected 572 structures, and subsequent '
    'chemical and electrochemical filters retained 346. We evaluated five classifiers on the archived screening '
    'labels. XGBoost feature importance ranked mode Mendeleev number and volume per '
    'atom first and second. We simulated 15 shortlisted bromide structures with CHGNet at 300 K. Six lithium '
    'mean-squared displacement fits met the linearity criterion. Calculated BVSE barriers showed little rank '
    'agreement with the six MD conductivities. LiCaTbBr₆ had the highest predicted '
    'conductivity among those six, at 13.2 mS/cm from one trajectory, and warrants independent validation.'
)


def replace_paragraph(paragraph, text, color):
    assert not paragraph._p.xpath('.//w:drawing'), paragraph.text
    template = next((deepcopy(run._r.rPr) for run in paragraph.runs if run.text.strip() and run._r.rPr is not None), None)
    paragraph.clear()
    run = paragraph.add_run(text)
    if template is not None:
        run._r.insert(0, template)
    run.font.highlight_color = color


def replace_inline(paragraph, old, new, color):
    matches = [run for run in paragraph.runs if old in run.text]
    assert len(matches) == 1, (old, paragraph.text)
    run = matches[0]
    before, after = run.text.split(old, 1)
    original = deepcopy(run._r)
    run.text = before
    marked = paragraph.add_run(new)
    if original.rPr is not None:
        marked._r.insert(0, deepcopy(original.rPr))
    marked.font.highlight_color = color
    run._r.addnext(marked._r)
    if after:
        tail = paragraph.add_run(after)
        if original.rPr is not None:
            tail._r.insert(0, deepcopy(original.rPr))
        marked._r.addnext(tail._r)


def picture(paragraph, path, width):
    paragraph.clear()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(width))


def screening_figures(directory):
    """Keep the established figure data and use the submission's screening labels."""
    directory.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.1, 4.5), layout='constrained')
    ax.set_axis_off()
    stages = ('Stability, mechanics and band gap\n8,006 structures', 'Original screening criterion\n572 structures',
              'Elemental screening\n522 structures', 'Metallic probability\n507 structures',
              'Electrochemical screening\n346 structures')
    for i, stage in enumerate(stages):
        y = .92 - i * .205
        ax.text(.5, y, stage, ha='center', va='center', transform=ax.transAxes,
                bbox={'boxstyle': 'round,pad=.45', 'facecolor': '#eaf2f8', 'edgecolor': '#6487a0'})
        if i < len(stages) - 1:
            ax.annotate('', xy=(.5, y - .135), xytext=(.5, y - .07), xycoords='axes fraction',
                        arrowprops={'arrowstyle': '->', 'color': '#427398'})
    fig.savefig(directory / 'figure1.png', dpi=300)
    plt.close(fig)

    stage3 = pd.read_csv(ROOT / 'datasets/STAGE-3(8006).csv', usecols=['estimated_barrier'])
    fig, ax = plt.subplots(figsize=(5.9, 3.4), layout='constrained')
    ax.hist(stage3.estimated_barrier, bins=44, color='#3a6689', edgecolor='white')
    ax.axvline(.4, color='#bb5128', ls='--', label='Archived selection threshold')
    ax.set(xlabel='Archived screening score', ylabel='Structure count')
    ax.legend(frameon=False)
    fig.savefig(directory / 'figure4.png', dpi=300)
    plt.close(fig)

    # The four values come from the archived TabPFN baseline notebook.
    cells = [[1476, 11], [10, 105]]
    fig, ax = plt.subplots(figsize=(4.3, 3.6), layout='constrained')
    ax.imshow(cells, cmap='Blues')
    labels = ['Other', 'Selected']
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
           xlabel='Predicted label', ylabel='Recorded label')
    for i, row in enumerate(cells):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha='center', va='center', color='white' if count > 1000 else '#132c40')
    fig.savefig(directory / 'figure5.png', dpi=300)
    plt.close(fig)


def manuscript(output):
    original = Document(ROOT / 'materials-4789655-revision (1).docx')
    for node in original._element.xpath('.//w:highlight'):
        node.getparent().remove(node)
    verified = Document(FINAL / 'Manuscript_Highlighted.docx')
    p = original.paragraphs
    assert p[1].text == TITLE
    figures = output / 'screening_figures'
    screening_figures(figures)
    required = {
        9: ABSTRACT,
        15: p[15].text.split('Feature interpretation')[0] + (
            'Feature interpretation can also identify associations between descriptors and the screening labels.'),
        16: ('This study develops a hierarchical framework integrating materials screening, machine-learning '
             'classification and targeted MD simulations. Stability, mechanical and electronic filters retained '
             '8,006 lithium-containing structures from Matterverse [15]. The screening criterion selected '
             '572 structures. Chemical and electrochemical filters reduced that set to 346. We compared classifiers '
             'on those screening labels and assessed lithium transport by MD at 300 K in 15 shortlisted '
             'structures. Previous studies have combined bond-valence methods, machine learning and MD for '
             'solid-state electrolyte screening [12,14].'),
        18: 'A hierarchical screening framework in which stability, electronic, chemical and electrochemical criteria reduce the initial pool of candidates.',
        19: 'We evaluated class weighting, decision-threshold tuning and SMOTE-NC oversampling for the conventional classifiers. The TabPFN baseline was evaluated separately.',
        20: 'The archived XGBoost permutation-importance analysis identifies descriptors associated with the screening classes.',
        21: 'CHGNet-based MD at 300 K assesses Li⁺ transport for the 15 shortlisted candidates. The MSD fit criterion is reported for each candidate.',
        22: 'LiCaTbBr₆ (mv-24017966) had the highest predicted conductivity among the six accepted fits. The estimate from one CHGNet trajectory warrants independent validation.',
        30: 'Building upon these approaches, the present study evaluates class-imbalance handling for the original classification and applies CHGNet molecular dynamics to shortlisted candidates.',
        36: p[36].text.split('), and feature importance')[0] + ').\n2.4 MD Assessment of Screened Candidates',
        40: p[40].text.replace('BVSE based classification of materials into fast and slow ionic conductors',
                               'classification of materials using the original screening labels'),
        47: p[47].text.replace('BVSE analysis and machine learning based classification', 'screening and machine-learning classification'),
        54: 'Screening criterion: The archived cutoff of 0.40 supplied the binary labels. The score definition and assigned labels are provided in the linked data repository.',
        58: 'The archived filters retained 346 candidates.',
        60: ('BVSE estimates the migration barrier of an ion by constructing an energy landscape from its local '
             'bond-valence interactions [19]. We calculated BVSE barriers for the 15 shortlisted structures '
             'and compared them with the six MD conductivities for which fits met the adopted criterion. '
             'The archived screening scores used for classification and the historical Arrhenius calculations '
             'are separate from these BVSE barriers.'),
        69: 'Table 4 lists the archived outputs of Equation (1) evaluated at 300, 800 and 1200 K.',
        85: ('TabPFN was used to classify the original screening labels. The input contains 8,006 rows and 44 '
             'compositional and structural descriptors, excluding the screening quantity. The baseline used the '
             'cloud-based API and a stratified 60:20:20 training, validation and test split with seed 42 [21]. '
             'Its validation and test results are reported in Table 2 and Figure 5.'),
        86: 'The permutation-importance results available for Figure 7 are from the archived XGBoost analysis.',
        88: 'We shortlisted the 15 structures with the lowest archived screening scores from the 346 candidates that passed the screening filters.',
        97: ('Across the 8,006 materials, 572 (7.14%) passed the screening cutoff of 0.40. '
             'Figure 4 shows the distribution of the archived screening scores.'),
        99: 'Figure 4. Distribution of screening scores for 8,006 candidates. The cutoff retained 572 structures.',
        101: 'The saved TabPFN baseline achieved a test F1 of 90.91% and a test ROC-AUC of 99.74% on the original screening classes (Table 2, Figure 5).',
        102: 'Table 2. TabPFN baseline on the original stratified 60:20:20 split.',
        106: ('With 7.14% of structures in the minority class, overall accuracy can be misleading. Precision, '
              'recall, F1 and PR-AUC are reported where available to assess minority-class performance (Tables 2 and 3).'),
        108: ('Table 3 compares class weighting, threshold tuning and SMOTE-NC for the four conventional classifiers. '
              'Random Forest and Logistic Regression had their highest archived test F1 without weighting, at '
              '0.8706 and 0.8372, respectively. Gradient Boosting scored 0.8715 with 20% SMOTE-NC and 0.8851 '
              'with weighting and threshold tuning. XGBoost reached 0.8889 with either approach.'),
        109: 'Table 3. Test F1 scores for the four conventional classifiers under each class-imbalance strategy. The TabPFN baseline is reported in Table 2.',
        112: 'Figure 6 shows the archived test F1 scores at the three SMOTE-NC shares tested (20%, 30% and 40%). The 20% share gave the highest F1 of the three for each conventional classifier.',
        113: 'The TabPFN results in Table 2 use a separate split. The archived TabPFN tuning and oversampling scores lack verified model predictions.',
        118: ('The archived XGBoost permutation-importance analysis (Figure 7) ranks mode Mendeleev number and '
              'volume per atom first and second. These descriptors characterize composition and framework '
              'openness and are associated with the original screening classes.'),
        120: 'Figure 7. Top 15 descriptors in the archived XGBoost permutation-importance analysis.',
        122: ('From the 346 materials that passed all screening filters, we selected the 15 with the lowest '
              'screening scores (Table 4). All 15 selected structures are bromides.'),
        123: 'Table 4. The 15 shortlisted solid-state electrolyte candidates ranked by the original screening score.',
        126: ('Note: σ* denotes the archived outputs from Equation (1) at the temperatures shown, using the '
              'screening quantity. These outputs are not physical conductivity estimates. ΔE_hull is the signed '
              'M3GNet energy relative to the Materials Project hull.'),
        127: ('All 15 candidates are bromides. The large anion size, high polarizability and flexibility of '
              'halide frameworks can favor Li⁺ transport. Their presence in this shortlist reflects the selection '
              'criteria.\n4.7 Molecular Dynamics Assessment'),
        128: p[128].text.replace('MD stimulations were performed on 15 materials with the lowest migration barrier.', 'MD simulations were performed on the 15 shortlisted materials.'),
        129: p[129].text.replace('The remaining nine did not reach a clean linear regime within the 1.2 ns window.',
                                 'The other nine did not meet the adopted fit criterion.'),
        130: 'Table 5. Archived 300 K Arrhenius outputs (σ*) and MD-derived Li⁺ conductivity estimates for the 15 screened candidates.',
        132: ('Figure 8 shows time-origin-averaged Li⁺ mean-squared displacement over the 1.2 ns trajectory of '
              'LiCaTbBr₆. The original 20–720 ps fit gives R² = 0.99957, D = 6.171 × 10⁻⁷ cm²/s and a predicted '
              'conductivity of 13.2 mS/cm at 300 K. This estimate is based on one CHGNet trajectory.'),
        137: ('Compared with recent ML-IAP-based screening workflows [14], the present approach emphasizes early '
              'stage efficiency and physically interpretable filtering. BVSE can map Li⁺ pathways and estimate '
              'migration barriers directly from crystal structures [33]. Here, stability, electronic and chemical '
              'filters and the original screening score narrowed the candidate set to 346 structures, of which '
              '15 were selected for MD.'),
        141: ('The XGBoost feature-importance analysis identifies structural and compositional descriptors associated '
              'with the original screening classes. These statistical associations do not establish the mechanisms '
              'governing experimental ionic conductivity.'),
        143: ('The six accepted MD fits do not support the ranking from the archived conductivity column '
              '(Spearman ρ = −0.43). The separate comparison with the calculated BVSE barriers also showed '
              'little evidence of rank agreement. The MD results are computational predictions based on lithium self-diffusion. '
              'LiCaTbBr₆ gave the highest predicted conductivity among these fits and is a candidate for independent validation.'),
        145: ('Screening 896,068 Matterverse entries yielded 346 candidate structures. Of the 8,006 lithium-containing '
              'structures retained by the initial filters, 572 (7.14%) met the screening cutoff. Random Forest '
              'and Logistic Regression achieved their highest archived test F1 unweighted. Gradient Boosting '
              'performed best with weighting and threshold tuning. Mode Mendeleev number and volume per atom '
              'were the two highest-ranked descriptors in the archived XGBoost analysis.'),
        146: ('For six of the 15 structures simulated at 300 K, the lithium mean-squared displacement met the linear-fit '
              'criterion. LiCaTbBr₆ warrants further validation, with a predicted conductivity of 13.2 mS/cm from '
              'one CHGNet trajectory. Independently initialized trajectories, first-principles MD and conductivity '
              'measurements would test the result.'),
    }
    for i, text in required.items():
        if text != p[i].text:
            replace_paragraph(p[i], text, YELLOW)

    # Formula and citation corrections retain the original text around the change.
    math = p[12]._p.xpath('./m:oMath')[0]
    formula = p[12].add_run('Li₁₀GeP₂S₁₂')
    formula.font.highlight_color = BLUE
    math.addprevious(formula._r)
    p[12]._p.remove(math)
    replace_inline(p[35], 'linear regression', 'logistic regression', BLUE)
    replace_inline(p[37], 'SPSE database use BVSE only as a quick first pass filter, and the pool of candidates are then evaluated using dynamic calculations [22]',
                   'SPSE database use hierarchical ion-transport calculations [18]', BLUE)
    replace_inline(p[37], 'inorganic solid electrolytes [23]', 'inorganic solid electrolytes [22]', BLUE)
    replace_inline(p[38], 'Haven ratio [24]', 'Haven ratio [23]', BLUE)
    replace_inline(p[43], '[25]', '[24]', BLUE)
    replace_inline(p[43], 'and BVSE based lithium ion migration barriers', 'for screening and classification', YELLOW)
    replace_inline(p[42], '895,068 Li containing compounds', '896,068 entries', YELLOW)
    replace_inline(p[52], '[26]', '[25]', BLUE)
    replace_inline(p[52], '[27]', '[26]', BLUE)
    replace_inline(p[72], '[28]', '[27]', BLUE)
    replace_inline(p[76], '[29]', '[28]', BLUE)
    replace_inline(p[76], '169 descriptors', '169 columns', YELLOW)
    replace_inline(p[77], 'BVSE derived migration barrier features', 'the screening-score fields', YELLOW)
    replace_inline(p[81], 'fast ionic', 'selected', YELLOW)
    replace_inline(p[82], ' conductors in a set', ' structures in a set', YELLOW)
    replace_inline(p[82], 'checking it out with the fast ionic conductors', 'identifying the minority class', YELLOW)
    replace_inline(p[82], 'weightage of fast ionic conductors', 'weight of the minority class', YELLOW)
    replace_inline(p[82], 'evaluated across all the models', 'evaluated for the four conventional models', YELLOW)
    replace_inline(p[82], '[30]', '[29]', BLUE)
    replace_inline(p[83], '[31]', '[30]', BLUE)
    replace_inline(p[83], 'This is applied on all 5 models including ', 'This comparison is reported for the four conventional models. The saved baseline is reported separately for ', YELLOW)
    replace_inline(p[83], '[32]', '[31]', BLUE)
    replace_inline(p[83], 'fast ionic conductors share', 'minority-class share', YELLOW)
    replace_inline(p[83], 'Recal', 'Recall', BLUE)
    replace_inline(p[90], '[33]', '[32]', BLUE)
    replace_inline(p[90], 'To validate the top 15 materials identified by the screening pipeline, classical MD stimulation were performed',
                   'To assess the top 15 materials identified by the screening pipeline, classical MD simulations were performed', YELLOW)
    replace_inline(p[90], 'so that the confidence of each MD derived value is explicit rather than implied',
                   'as a description of fit linearity', YELLOW)
    link = p[152].hyperlinks[0]
    url = 'https://github.com/khub-crystalparadigm/novelelectrolyte/tree/revision'
    link._element.set(qn('r:id'), p[152].part.relate_to(url,
                          'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True))
    for j, run in enumerate(link.runs):
        run.text = url if j == 0 else ''
        run.font.highlight_color = BLUE
    for index, label in [(89, '3.8. Molecular dynamics assessment'),
                         (96, '4.2. Screening Results'), (140, '5.3. Contribution of classifier features'),
                         (142, '5.4. MD assessment of the screening framework')]:
        replace_paragraph(p[index], label, YELLOW)
    replace_inline(p[107], 'Handing', 'Handling', BLUE)

    # Keep existing publication table positions and MD values. Correct misleading headers.
    for i in (3, 4):
        old = original.tables[i]._tbl
        old.addprevious(deepcopy(verified.tables[i]._tbl))
        old.getparent().remove(old)
    replace_paragraph(p[111], '† Average precision corresponds to the displayed strategy. For the XGBoost tie, '
                      'average precision was 0.9601 with weighting and threshold tuning and 0.9703 with SMOTE-NC.', YELLOW)
    table = original.tables[2]
    for r, c, value in [(1, 2, '896,068'), (2, 3, '888,062'), (3, 0, 'Screening cutoff'),
                        (3, 1, 'Screening score < 0.40'), (4, 1, 'Chemical exclusions, Pmetal < 0.10 and ESW'),
                        (5, 0, 'Shortlist for MD'), (5, 1, 'Lowest screening scores'), (5, 2, '15'), (5, 3, '331')]:
        replace_paragraph(table.cell(r, c).paragraphs[0], value, YELLOW)
    for index, changes in [(5, {2: 'Screening\nscore', 3: 'σ*₃₀₀K', 4: 'σ*₈₀₀K', 5: 'σ*₁₂₀₀K'}),
                           (6, {2: 'σ* (300 K)', 5: 'log₁₀(σ*/σMD)'})]:
        table = original.tables[index]
        for column, value in changes.items():
            cell = table.cell(0, column)
            replace_paragraph(cell.paragraphs[0], value, YELLOW)
            for extra in cell.paragraphs[1:]:
                extra._p.getparent().remove(extra._p)
        for row in table.rows[1:]:
            for id_paragraph in row.cells[0].paragraphs:
                for run in id_paragraph.runs:
                    run.font.size = Pt(7.5)
    label = original.tables[5].cell(1, 0).paragraphs[0]
    if 'mv- 31101918' in label.text:
        replace_paragraph(label, 'mv-31101918', BLUE)

    picture(p[44], figures / 'figure1.png', 4.05)
    for i in range(6):
        cell = original.tables[1].cell((i // 3) * 2, i % 3)
        picture(cell.paragraphs[0], ARCHIVED_FIGURES / f'figure2a_{i + 1}.png', 1.5)
    picture(p[73], ARCHIVED_FIGURES / 'figure2b_gap.png', 4.9)
    picture(p[78], ASSETS / 'Figure_3_descriptor_correlations.png', 4.8)
    picture(p[98], figures / 'figure4.png', 4.7)
    picture(p[104], figures / 'figure5.png', 4.55)
    picture(p[115], ASSETS / 'Figure_6_SMOTE_sensitivity.png', 4.9)
    picture(p[133], ASSETS / 'Figure_8_Original_MSD_Fit.png', 4.95)
    for i, text, color in [
        (45, 'Figure 1. Multistage screening pipeline for solid-state electrolyte candidates.', BLUE),
        (71, 'Figure 2a. Shear and bulk moduli by anion family. Orange points meet the original screening cutoff.', BLUE),
        (74, 'Figure 2b. Band gaps by anion family. Orange points meet the original screening cutoff. The dashed line marks the band-gap threshold.', BLUE),
        (79, 'Figure 3. Pearson correlation matrix for the 44 retained descriptors. Axis indices follow the order in the released training file.', BLUE),
        (105, 'Figure 5. Test confusion matrix from the saved TabPFN baseline.', YELLOW),
        (116, 'Figure 6. Archived test F1 for the four conventional classifiers at three SMOTE-NC training shares.', BLUE),
        (134, 'Figure 8. Time-origin-averaged Li⁺ MSD for mv-24017966. Shading marks the original 20–720 ps fit.', BLUE),
    ]:
        replace_paragraph(p[i], text, color)
    for index in (95, 102, 109, 123, 130):
        p[index].paragraph_format.keep_with_next = True
    for table in original.tables[2:]:
        properties = table.rows[0]._tr.get_or_add_trPr()
        if properties.find(qn('w:tblHeader')) is None:
            properties.append(OxmlElement('w:tblHeader'))
    original.save(output / 'Manuscript_Highlighted.docx')
    for node in original._element.xpath('.//w:highlight'):
        node.getparent().remove(node)
    original.save(output / 'Manuscript_Clean.docx')


def response(output):
    doc = Document(FINAL / 'Response_to_Reviewers_Final.docx')
    fits = pd.read_csv(REFITS / 'manuscript_fit_comparison.csv').query("source == 'trajectory_all_origins'")
    md = '; '.join(f'{r.mv_id} ({r.start_ps}–{r.end_ps} ps, R² = {r.R2:.5f}, D = {r.D_cm2_s:.3g} cm²/s)'
                   for r in fits.itertuples(index=False))
    edits = {
        'R1.1': (None, 'Manuscript and response. §4.4, Table 3 and Figure 6.'),
        'R1.2': ('Figure 7 ranks mode Mendeleev number and volume per atom first and second. We now name these two descriptors in the abstract and conclusions and identify the panel as archived XGBoost output.', 'Manuscript and response. Abstract, §4.5, Figure 7 and Conclusions.'),
        'R1.3': (None, 'Response only. Supporting evidence is in the feature-selection and SMOTE-NC audit.'),
        'R1.4': (None, 'Response only. The supporting prefactor reconstruction is in the research kit.'),
        'R1.5': ('Figure S1 shows the recovered MSD curves. The original fits were ' + md + '. The common-window checks found that only LiCaTbBr₆, LiCaHoBr₆ and the P4₂nm LiCaSmBr₆ structure met R² ≥ 0.98 in all three windows. These checks quantify fit-window sensitivity within each trajectory. Between-run uncertainty remains unavailable.', 'Response and figure attachment only. Figure S1 and the archived MSD refit CSVs.'),
        'R1.6': ('We corrected the LGPS formula to Li₁₀GeP₂S₁₂ and checked the citations against the reference list, including pymatgen [24], Matminer [28] and CHGNet [32]. The marked manuscript shows these corrections in blue.', 'Manuscript and response. Introduction, Methods and citation corrections marked blue.'),
        'R2.1': (None, 'Manuscript and response. Abstract, Introduction, MD results and Conclusions.'),
        'R2.2': (None, 'Response and figure attachment only. Figure S2 shows the alternative fits. The manuscript Figure 8 retains the original fit.'),
        'R2.3': ('The common assumed prefactor was 1.0 × 10⁴ S K cm⁻¹, as described in R1.4. We reproduced the archived Spearman ρ = −0.43 (exact two-sided p = 0.419). A common prefactor preserves the archived order at 300 K. We withdrew the claim that MD supports that ranking. As a separate check, we paired the calculated 3D BVSE barriers with the same six accepted MD values. Spearman ρ was −0.17 and Pearson r was −0.14, with exact p ≈ 0.75 for both. The supporting files contain the paired values and all 720 permutations.', 'Manuscript and response. §5.4 qualifies the original ranking claim. The separate BVSE comparison is documented in the response and kit.'),
        'R2.4': ('The 300 K MD prediction for Cmmm Li₂CaBr₄ was 6.59 mS/cm. The room-temperature value in CN112397779A, Table 2, Example 17, was 0.30 mS/cm (3.0 × 10⁻⁴ S/cm), about 22 times lower. The report identifies the composition but gives no crystal phase for that example, so we cannot establish phase equivalence.', 'Response only. CN112397779A, Table 2, Example 17, is included with the supporting sources.'),
        'R2.5': (None, 'Manuscript and response. §4.4, Table 3, Figure 6 and Conclusions.'),
        'R2.6': (None, 'Response only. The structure IDs can be checked against the original shortlist.'),
        'R2.7': (f'We shortened the abstract to {len(ABSTRACT.split())} words and retained the screening outcome, descriptor ranking and prediction from one CHGNet trajectory.', 'Manuscript and response. Abstract.'),
        'R2.8': ('We enlarged labels and simplified the axes and legends in Figures 2, 3, 6 and 8. Figure 8 retains the original fitting window. Blue captions identify the changed layouts. The alternative windows are shown separately in Figure S2.', 'Manuscript and response. Figures 2, 3, 6 and 8, with editorial changes marked blue.'),
    }
    lines = doc.paragraphs
    intro = next(p for p in lines if p.text.startswith('Thank you'))
    intro.clear()
    intro.add_run('Thank you for reviewing the manuscript. We corrected the affected model scores, the descriptor ranking and the wording of the MD conclusions. We provide the requested methodological clarifications and trajectory refits below, with the MSD curves in a separate figure attachment.')
    overview = lines[lines.index(intro) + 1]
    assert overview.text.startswith(('The revised title is', 'Yellow marks'))
    overview.clear()
    overview.add_run('Yellow marks substantive changes. Blue marks formula and citation corrections and edits to improve figure readability. Each reply states where the comment was addressed.')
    for code, (content, location) in edits.items():
        i = next(i for i, p in enumerate(lines) if p.text == code)
        if content is not None:
            lines[i + 2].clear()
            lines[i + 2].add_run('Response. ').bold = True
            lines[i + 2].add_run(content.replace('; ', '. '))
        loc = lines[i + 3]
        loc.clear()
        label, text = location.split('. ', 1)
        loc.add_run(label + '. ').bold = True
        loc.add_run(text)
    doc.save(output / 'Response_to_Reviewers_Final.docx')
    with (output / 'Reviewer_Comment_Map.md').open('w', encoding='utf-8') as stream:
        stream.write('# Reviewer comment map\n\n')
        stream.write('| Comment | Where addressed |\n| --- | --- |\n')
        for code, (_, location) in edits.items():
            stream.write(f'| {code} | {location} |\n')


def verify(output):
    marked = Document(output / 'Manuscript_Highlighted.docx')
    clean = Document(output / 'Manuscript_Clean.docx')
    text = lambda doc: [n.text for n in doc._element.xpath('.//w:t|.//m:t')]
    assert text(marked) == text(clean) and not clean._element.xpath('.//w:highlight')
    colors = {n.get(qn('w:val')) for n in marked._element.xpath('.//w:highlight')}
    assert colors == {'yellow', 'cyan'}
    assert len(marked.tables) == 7 and len(Document(output / 'Supplementary_Information.docx').tables) == 0
    assert not any(key in '\n'.join(p.text for p in clean.paragraphs) for key in ('7,211', 'Table S', '1.0 × 10⁴', '20–500 ps', '100–720 ps', '0.9143'))
    source = Document(ROOT / 'materials-4789655-revision (1).docx')
    assert clean.paragraphs[1].text == source.paragraphs[1].text == TITLE
    for table_index in (5, 6):
        for original, current in zip(source.tables[table_index].rows[1:], clean.tables[table_index].rows[1:], strict=True):
            assert [cell.text for cell in original.cells[1:]] == [cell.text for cell in current.cells[1:]]
    comments = Document(ROOT / "Response to Reviewer's comments.docx")
    replies = [p.text for p in Document(output / 'Response_to_Reviewers_Final.docx').paragraphs]
    publication_text = '\n'.join([part for part in text(clean) if part] + replies)
    assert not re.search(r'minimum[ -]distance|reciprocal[ -]distance|Å⁻¹|ångström|angstrom', publication_text, re.IGNORECASE)
    for i in [4, 6, 7, 8, 9, 10, *range(14, 22)]:
        assert replies[replies.index(comments.paragraphs[i].text) + 1].startswith('Response. ')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manuscript(args.output)
    copy2(FINAL / 'Supplementary_Information.docx', args.output / 'Supplementary_Information.docx')
    response(args.output)
    verify(args.output)
