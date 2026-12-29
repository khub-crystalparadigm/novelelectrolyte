# Figures and tables for the revision

| Asset | Files |
| --- | --- |
| Table 4, archived shortlist | [PNG](Table_4.png), [PDF](Table_4.pdf), [CSV](Table_4.csv) |
| Table 5, archived and MD conductivity | [PNG](Table_5.png), [PDF](Table_5.pdf), [CSV](Table_5.csv) |
| Six-material Spearman comparison | [PNG](Spearman_Rank_Comparison.png), [PDF](Spearman_Rank_Comparison.pdf), [paired inputs](../../../08_arrhenius_rank_audit/six_paired_inputs.csv) |
| Figure 3, descriptor correlations | [PNG](Figure_3_descriptor_correlations.png), [PDF](Figure_3_descriptor_correlations.pdf) |
| Figure 6, SMOTE-NC sensitivity | [PNG](Figure_6_SMOTE_sensitivity.png), [PDF](Figure_6_SMOTE_sensitivity.pdf) |
| Figure 8, original LiCaTbBr₆ fit window | [PNG](Figure_8_Original_MSD_Fit.png), [PDF](Figure_8_Original_MSD_Fit.pdf) |
| Figure S1, six MSD curves | [PNG](Figure_S1_Six_MSD_Curves.png) |
| Figure S2, two alternative LiCaTbBr₆ fits | [PNG](Figure_8_LiCaTbBr6_two_MSD_fits.png), [PDF](Figure_8_LiCaTbBr6_two_MSD_fits.pdf) |

The Word manuscript keeps Tables 4 and 5 editable. The PNG and PDF exports reproduce their cells on single pages. The CSV retains the text in the Word tables. The PNGs were generated directly by the [Python asset builder](../../release_tools/build_delivery_assets.py). To regenerate a PNG from the corresponding vector PDF with ImageMagick and its PDF delegate, run the following from this directory.

```powershell
magick -density 320 Table_4.pdf -background white -alpha remove Table_4.png
magick -density 320 Table_5.pdf -background white -alpha remove Table_5.png
```

The span of six materials, exact test results and fit windows are documented in [Supporting evidence](../Supporting_Evidence/README.md).
