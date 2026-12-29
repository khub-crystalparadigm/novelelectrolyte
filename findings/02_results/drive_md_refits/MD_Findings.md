# MD files recovered from Drive

The shared folder contains production trajectories and checkpoint metadata for all six candidates retained by the manuscript’s fit criterion. Five also have numerical MSD CSVs. Three of those CSVs cover 0–1200 ps, while the files for mv-24017957 and mv-24017951 cover 0.2–600 ps. The full trajectories allow all six curves to be regenerated, including mv-31101918, whose results folder contains the trajectory and log. The [source manifest](../../../additional%20data/drive_md_source/manifest.json) records Drive file IDs and SHA-256 checksums. [Shared Drive folder](https://drive.google.com/drive/folders/1FumNiQvmsdRfCRRxrVasiJHl6duP5coW?usp=drive_link)

The six checkpoint files confirm 300 K, 600,000 completed steps, a 2 fs timestep, and one saved frame per 100 steps. Each 6,001-frame trajectory spans 1,200 ps at 0.2 ps spacing. The recovered full trajectory for every material reproduces the manuscript’s reported conductivity and R² when analyzed in the original fit window, using periodic minimum-image unwrapping and all available time origins.

## LiCaTbBr₆ (mv-24017966)

| Fit interval (ps) | D (cm²/s) | Conductivity at 300 K (mS/cm) | R² | Change from 20–720 ps |
| --- | ---: | ---: | ---: | ---: |
| 20–720 | 6.170645 × 10⁻⁷ | 13.166791 | 0.999574 | — |
| 20–500 | 6.171488 × 10⁻⁷ | 13.168590 | 0.999505 | +0.014% |
| 100–720 | 6.189487 × 10⁻⁷ | 13.206995 | 0.999477 | +0.305% |

The recovered MSD CSV and the trajectory-based calculation independently reproduce these values. The other Drive conductivity summaries contain different analyses. The 24.71 and 27.33 mS/cm entries do not reproduce the paper’s 20–720 ps fit. The calculation above uses the trajectory and the manuscript’s window to identify the reported value.

## Scope of the result

Across the same three windows, LiCaDyBr₆ (mv-24017969) has R² values of 0.0004, 0.1992, and 0.0366. Its 100–720 ps slope is negative. The previously reported R² of 0.9895 is specific to the 200–440 ps interval. This is evidence of window sensitivity, and the negative slope does not support a conductivity estimate in that interval.

Two non-overlapping half-trajectory blocks were fitted over 20–500 ps as a descriptive check. For LiCaTbBr₆ they yield 10.70 and 11.61 mS/cm. These values compare temporal segments of one trajectory. Additional independent trajectories are needed to quantify between-run uncertainty.

- [Archived-window verification](manuscript_fit_comparison.csv)
- [All fixed-window fits](fixed_window_fits.csv)
- [Two-block diagnostics](two_block_diagnostics.csv)
- [Regenerated six-candidate MSD figure](six_recovered_MSD_curves.png)
- [Regenerated lead-candidate MSD figure](mv-24017966_MSD_regenerated.png)

The shared folder supplies the original MD data for these analyses. The original feature matrix is archived under `additional data/uploads/`. Genuine full-dataset BVSE results remain pending.
