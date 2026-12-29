"""Finalize the marked Word files and export manuscript tables and rank figures."""

import argparse
import csv
from pathlib import Path
from textwrap import fill

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / 'findings/04_deliverables/Final_Revision'
RANK = ROOT / 'findings/08_arrhenius_rank_audit'


def change_run(paragraph, old, new, color):
    matches = [run for run in paragraph.runs if old in run.text]
    if not matches:
        assert new in paragraph.text, paragraph.text
        return
    assert len(matches) == 1, paragraph.text
    matches[0].text = matches[0].text.replace(old, new, 1)
    matches[0].font.highlight_color = color


def edit_documents(final):
    marked_path = final / 'Manuscript_Highlighted.docx'
    manuscript = Document(marked_path)
    availability = next(p for p in manuscript.paragraphs if p.text.startswith('Data and Code Availability.'))
    change_run(
        availability,
        'The review branch at https://github.com/khub-crystalparadigm/novelelectrolyte/tree/review',
        'The revision branch at https://github.com/khub-crystalparadigm/novelelectrolyte/tree/revision',
        WD_COLOR_INDEX.YELLOW,
    )
    change_run(manuscript.tables[4].cell(0, 2).paragraphs[0],
               'Class- weighted F1 score (Test)', 'Class-weighted F1 (test)', WD_COLOR_INDEX.TURQUOISE)
    change_run(manuscript.tables[5].cell(1, 0).paragraphs[0],
               'mv- 31101918', 'mv-31101918', WD_COLOR_INDEX.TURQUOISE)
    change_run(manuscript.tables[6].cell(0, 4).paragraphs[0],
               '(300K)', '(300 K)', WD_COLOR_INDEX.TURQUOISE)
    manuscript.save(marked_path)
    for highlight in manuscript._element.xpath('.//w:highlight'):
        highlight.getparent().remove(highlight)
    manuscript.save(final / 'Manuscript_Clean.docx')

    path = final / 'Response_to_Reviewers_Final.docx'
    response = Document(path)
    edits = {
        'R1.1': (
            'We corrected Table 3 after checking the detailed test results. Random Forest achieved its highest '
            'archived F1 without weighting (0.8706), followed by class weighting (0.8495) and SMOTE-NC (0.8478). '
            'Logistic Regression also performed best unweighted (0.8372 versus 0.8324 with SMOTE-NC). '
            'Gradient Boosting scored 0.8715 with SMOTE-NC, which agrees with Figure 6, and 0.8851 '
            'with weighting and a validation-selected threshold. Table 2 reports the separate TabPFN baseline.',
        ),
        'R2.3': (
            'We reproduced the Spearman coefficient you reported for the two archived conductivity columns '
            '(ρ = −0.43, exact two-sided p = 0.419). A common assumed prefactor of 1.0 × 10⁴ S K cm⁻¹ '
            'reproduces the archived calculation. At 300 K, changing that prefactor scales all values equally '
            'and preserves their ranks. We then paired the calculated 3D BVSE barriers with the same six '
            'accepted MD conductivities. The coefficients were Spearman ρ = −0.17 and Pearson r = −0.14 '
            '(both exact p ≈ 0.75, rounded). Tables S7–S8 give the paired values and the tests across all '
            '720 permutations. We withdrew the claim that MD validates the ranking.',
        ),
    }
    for ref, (text,) in edits.items():
        heading = next(i for i, p in enumerate(response.paragraphs) if p.text == ref)
        reply = response.paragraphs[heading + 2]
        assert reply.text.startswith('Response. '), reply.text
        initial = reply.runs[0]
        assert initial.text == 'Response. '
        for run in reply.runs[1:]:
            run._r.getparent().remove(run._r)
        reply.add_run(text)
    response.save(path)


def export_table(doc, directory, number, table_index, widths, note):
    table = doc.tables[table_index]
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
    caption = next(p.text for p in doc.paragraphs if p.text.startswith(f'Table {number}. '))
    assert len(rows) == 16 and len(rows[0]) == len(widths)
    name = directory / f'Table_{number}'
    with name.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        csv.writer(stream).writerows(rows)

    fig = plt.figure(figsize=(12.1 if number == 4 else 10.2, 8.2), facecolor='white')
    ax = fig.add_axes([0.035, 0.105, 0.93, 0.78])
    ax.axis('off')
    title = fig.text(.035, .96, fill(caption, width=85 if number == 5 else 100),
                     fontsize=12, weight='bold', va='top')
    fig.text(.035, .075, fill(note, width=122), fontsize=9, color='#334155', va='top')
    grid = ax.table(cellText=rows[1:], colLabels=rows[0], colWidths=widths,
                    cellLoc='center', bbox=[0, 0, 1, 1])
    grid.auto_set_font_size(False)
    grid.set_fontsize(9.4)
    for (row, col), cell in grid.get_celld().items():
        cell.set_edgecolor('#d7dee4')
        cell.set_linewidth(.45)
        if row == 0:
            cell.set_facecolor('#dce7ef')
            cell.set_text_props(weight='bold')
        else:
            cell.set_facecolor('#f5f8fa' if row % 2 == 0 else 'white')
            if col < 2:
                cell.set_text_props(ha='left')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert title.get_window_extent(renderer).x1 < fig.bbox.x1 - 12, f'Table {number} title exceeds the page'
    for position, cell in grid.get_celld().items():
        label = cell.get_text().get_window_extent(renderer)
        bounds = cell.get_window_extent(renderer)
        if label.width > bounds.width or label.height > bounds.height:
            raise ValueError(f'Table {number} cell {position} has insufficient space')
    fig.savefig(name.with_suffix('.pdf'))
    fig.savefig(name.with_suffix('.png'), dpi=320)
    plt.close(fig)


def export_rank_figure(directory):
    pairs = pd.read_csv(RANK / 'six_paired_inputs.csv')
    keys = ['paper_sigma_300K_S_cm', 'E_3D']
    ranks = pairs[keys + ['MD_refit_mS_cm']].rank(method='average')
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.5), layout='constrained', sharey=True)
    labels = ['Archived Table 4 conductivity rank', 'Calculated 3D BVSE barrier rank']
    titles = ['Archived comparison', 'Fine-grid BVSE comparison']
    colors = ['#456d8b', '#916038']
    for ax, key, label, title, color, expected, p_exact in zip(
        axes, keys, labels, titles, colors, [-.42857143, -.17393131], [.41944444, .75],
    ):
        rho = spearmanr(ranks[key], ranks['MD_refit_mS_cm']).statistic
        assert abs(rho - expected) < 1e-8 and len(pairs) == 6
        ax.scatter(ranks[key], ranks['MD_refit_mS_cm'], s=50, color=color, zorder=2)
        for x, y, material in zip(ranks[key], ranks['MD_refit_mS_cm'], pairs['formula']):
            offset = (-7, 7) if x >= 5 else (7, 7)
            ax.annotate(material, (x, y), xytext=offset, textcoords='offset points',
                        ha='right' if x >= 5 else 'left', fontsize=9)
        ax.set(title=title, xlabel=label, xlim=(.6, 6.45), ylim=(.65, 6.55),
               xticks=range(1, 7), yticks=range(1, 7))
        ax.grid(alpha=.2)
        ax.text(.03, .04, f'Spearman ρ = {rho:.2f}    Exact p = {p_exact:.3f}',
                transform=ax.transAxes, fontsize=9,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 3}, zorder=3)
    axes[0].set_ylabel('MD conductivity rank')
    fig.suptitle('Rank comparisons for the six accepted MD fits', weight='bold')
    fig.savefig(directory / 'Spearman_Rank_Comparison.pdf')
    fig.savefig(directory / 'Spearman_Rank_Comparison.png', dpi=320)
    plt.close(fig)


def check_documents(final):
    marked = Document(final / 'Manuscript_Highlighted.docx')
    clean = Document(final / 'Manuscript_Clean.docx')
    marked_text = [n.text for n in marked._element.xpath('.//w:t|.//m:t')]
    assert marked_text == [n.text for n in clean._element.xpath('.//w:t|.//m:t')]
    assert not clean._element.xpath('.//w:highlight')
    colors = {n.get(qn('w:val')) for n in marked._element.xpath('.//w:highlight')}
    assert {'yellow', 'cyan'} <= colors
    class_rows = {row.cells[0].text: [c.text.strip() for c in row.cells[1:5]] for row in marked.tables[4].rows[1:]}
    for model in ('Random Forest', 'Logistic Regression'):
        values = list(map(float, class_rows[model]))
        assert values[0] == max(values), (model, values)
    response = Document(final / 'Response_to_Reviewers_Final.docx')
    assert sum(p.text.startswith('Response. ') for p in response.paragraphs) == 14
    assert not any('[PENDING' in text for text in marked_text if text)
    assert len(Document(final / 'Supplementary_Information.docx').tables) == 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edit-documents', action='store_true', help='Apply the revision-branch Word edits.')
    args = parser.parse_args()
    if args.edit_documents:
        edit_documents(FINAL)
    check_documents(FINAL)
    out = FINAL / 'Figures_and_Tables'
    out.mkdir(exist_ok=True)
    doc = Document(FINAL / 'Manuscript_Clean.docx')
    export_table(doc, out, 4, 5, [.122, .158, .071, .075, .075, .075, .055, .092, .069, .069, .069, .070],
                 'σ* denotes the archived Arrhenius arithmetic from the original screening quantity. '
                 'See §3.3 for assumptions and Table S4 for the calculated BVSE barriers.')
    export_table(doc, out, 5, 6, [.146, .212, .126, .126, .128, .122, .14],
                 'σ* is the archived 300 K calculation. σ_MD is the CHGNet self-diffusion estimate. '
                 'Table S2 gives the six accepted MD fits and their intervals.')
    export_rank_figure(out)
    print('Verified Word edits and exported Tables 4–5 and the six-material rank figure.')


if __name__ == '__main__':
    main()
