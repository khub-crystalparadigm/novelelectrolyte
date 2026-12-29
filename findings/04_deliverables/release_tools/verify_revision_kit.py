"""Verify the delivered Word package, source data, frame counts and result tables."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from ase.io import Trajectory
from docx import Document
import fitz
import pandas as pd
from PIL import Image

from build_delivery_assets import ROOT, FINAL, check_documents


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def verify():
    check_documents(FINAL)
    original = Document(ROOT / "Response to Reviewer's comments.docx")
    revised = Document(FINAL / 'Response_to_Reviewers_Final.docx')
    replies = [p.text for p in revised.paragraphs]
    source_comments = [original.paragraphs[i].text for i in [4, 6, 7, 8, 9, 10, *range(14, 22)]]
    for comment in source_comments:
        assert replies[replies.index(comment) + 1].startswith('Response. ')

    raw = ROOT / 'additional data/drive_md_source'
    manifest = json.loads((raw / 'manifest.json').read_text(encoding='utf-8'))
    for item in manifest:
        artifact = raw / item['file']
        assert artifact.stat().st_size == item['bytes'] and digest(artifact) == item['sha256'], artifact
    fit_path = ROOT / 'findings/02_results/drive_md_refits/manuscript_fit_comparison.csv'
    fits = pd.read_csv(fit_path).query("source == 'trajectory_all_origins'").set_index('mv_id', verify_integrity=True)
    cases = {}
    for material in fits.index:
        state = json.loads((raw / material / 'md_state.json').read_text(encoding='utf-8'))
        assert state['completed_steps'] == 600000 and state['temperature_K'] == 300
        expected_frames = state['completed_steps'] // state['trajectory_interval'] + 1
        trajectories = {}
        for path in sorted((raw / material).glob('*.traj')):
            with Trajectory(str(path)) as traj:
                trajectories[path.name] = len(traj)
        assert expected_frames == 6001 and expected_frames in trajectories.values(), (material, trajectories)
        assert bool(fits.loc[material, 'matches_reported_fit'])
        cases[material] = {'trajectory_frames_by_file': trajectories, 'temperature_K': state['temperature_K'],
                           'frame_spacing_ps': state['timestep_fs'] * state['trajectory_interval'] / 1000,
                           'reproduced_conductivity_mS_cm': float(fits.loc[material, 'sigma_mS_cm'])}
    assert len(cases) == 6

    stage3 = pd.read_csv(ROOT / 'datasets/STAGE-3(8006).csv')
    training = pd.read_csv(ROOT / 'tabpfn/training_dataset.csv')
    table = stage3.merge(training[['mv_id', 'label']], on='mv_id', validate='one_to_one')
    assert len(table) == len(stage3) == len(training) == 8006
    assert table['label'].eq((1 / table['min_distance'] < .40).astype(int)).all()
    assert int(table['label'].sum()) == 572
    cif_ids = {p.stem for p in (ROOT / 'additional data/drive_stage3_cifs').rglob('*.cif')}
    assert cif_ids == set(table['mv_id'])
    barriers = pd.read_csv(ROOT / 'findings/03_supplementary/BVSE_stage3_020A.csv')
    assert set(barriers.mv_id) == cif_ids and len(barriers) == 8006
    assert barriers.status.value_counts().to_dict() == {'computed': 7211, 'failed': 795}
    fine = pd.read_csv(ROOT / 'findings/02_results/bvlain_shortlist_fine.csv')
    assert len(fine) == 15 and fine.status.eq('computed').all()
    perms = pd.read_csv(ROOT / 'findings/08_arrhenius_rank_audit/all_720_permutations.csv')
    assert len(perms) == 720

    assets = FINAL / 'Figures_and_Tables'
    images = {'Figure_3_descriptor_correlations', 'Figure_6_SMOTE_sensitivity',
              'Figure_8_Original_MSD_Fit', 'Figure_8_LiCaTbBr6_two_MSD_fits', 'Figure_S1_Six_MSD_Curves',
              'Table_4', 'Table_5', 'Spearman_Rank_Comparison'}
    for name in images:
        with Image.open(assets / f'{name}.png') as png:
            assert png.width >= 900 and png.height >= 600, name
            png.verify()
    for number in (4, 5):
        data = pd.read_csv(assets / f'Table_{number}.csv')
        assert len(data) == 15
        with fitz.open(assets / f'Table_{number}.pdf') as pdf:
            assert len(pdf) == 1 and f'Table {number}.' in pdf[0].get_text()

    docs = ('Manuscript_Highlighted', 'Manuscript_Clean', 'Response_to_Reviewers_Final', 'Supplementary_Information')
    pages = {}
    for name in docs:
        path = FINAL / 'Word_PDF_Previews' / f'{name}.pdf'
        with fitz.open(path) as pdf:
            pages[name] = len(pdf)
            assert len(pdf) > 1 and all(page.get_text().strip() for page in pdf)
            joined = '\n'.join(page.get_text() for page in pdf)
            if name.startswith('Manuscript'):
                assert 'tree/revision' in joined and 'Table 4.' in joined and 'Table 5.' in joined
            if name == 'Response_to_Reviewers_Final':
                assert '720 permutations' in joined
    tracked_artifacts = [FINAL / f'{name}.docx' for name in docs]
    tracked_artifacts.extend(assets / f'{name}.png' for name in sorted(images))
    tracked_artifacts.extend(sorted((ROOT / 'findings/05_internal_bvse_benchmark').glob('*.ckpt')))
    return {
        'reviewer_comments_preserved': len(source_comments),
        'drafting_tags_in_manuscript': 0,
        'initial_stage_3_rows': len(stage3),
        'stage_3_cifs_by_id': len(cif_ids),
        'stage_3_bvse_computed': 7211,
        'stage_3_bvse_failed': 795,
        'shortlist_bvse_computed': len(fine),
        'historical_screening_label_matches': len(table),
        'archived_md_source_files_checked_against_manifest': len(manifest),
        'md_cases': cases,
        'permutation_assignments': len(perms),
        'word_pdf_pages': pages,
        'sha256': {path.relative_to(ROOT).as_posix(): digest(path) for path in tracked_artifacts},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Update the kit verification record.')
    args = parser.parse_args()
    summary = verify()
    if args.write:
        output = ROOT / 'findings/00_audit/Revision_Kit_Verification.json'
        output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('Verified 14 reviewer comments, 8,006 CIFs, six original MD cases, four Word previews and the figure exports.')
