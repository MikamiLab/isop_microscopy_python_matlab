# Publication reference map

This map follows the revised manuscript and Supplementary Information
(revision 1, December 2026). References are mapped by figure content; the
changes are not a single global number offset. Historical filenames and source
worksheet names are kept where needed to preserve provenance.

## References previously used in the repository index

| Previous reference | Current reference | Content |
| --- | --- | --- |
| Extended Data Fig. 3a–c | Supplementary Fig. 3a–c | Worms 2–4: volumetric projections, cell detection, and activity/behavior traces |
| No corresponding correlation panel in the old index | Supplementary Fig. 3d | Worms 2–4: neuronal and behavioral correlation maps |
| Supplementary Fig. 2 | Supplementary Fig. 5 | Worm head trajectories and speed distributions |
| Extended Data Fig. 4a,b | Supplementary Fig. 6a,b | Worm 1: correlations and activity during coiling |
| Supplementary Fig. 3a–d | Supplementary Fig. 7a–d | Worm head posture and behavioral motifs |
| Extended Data Fig. 5 | Supplementary Fig. 8 | Spinning-disk confocal comparison |
| Extended Data Fig. 6 | Supplementary Fig. 9 | Tardigrade locomotion trajectory and speed |
| Additional tardigrade data, previously prepared as Supplementary Fig. 11d–f | Supplementary Fig. 10d–f | Muscle length, mean fluorescence, and ratio traces for six fibers from three animals |
| Extended Data Fig. 7; Supplementary Fig. 10 in the preceding revision sequence | Supplementary Fig. 11 | Swimming *C. reinhardtii* cell orientations |
| Extended Data Fig. 8; Supplementary Fig. 11 in the preceding revision sequence | Supplementary Fig. 12 | Computationally efficient cell tracking evaluated offline |

The activity and correlation data were also placed in worksheets named
`Supplementary Fig. 3b` and `Supplementary Fig. 3c`, respectively, in an
earlier supplementary-data workbook. Their current figure panels are **3c**
and **3d**. The current Supplementary Fig. 3b is the cell-detection panel.
See the [Worms 2–4 README](Other_Codes/SuppFig3c_3d_Worm2to4_README.md).

The tardigrade manifest retains the original source worksheet name
`Supplementary Fig. 11d-f` for provenance, while `panel` identifies the
current Supplementary Fig. 10d–f. The reused Tardigrade 1 L-4 trace retains
its Fig. 3c source reference.

## Supplementary Movies

| Previous number or working designation | Current number | Content |
| --- | --- | --- |
| 1–5 | 1–5 | Existing principle, worm, comparison, and Tardigrade 1 movies |
| X | 6 | Additional Tardigrade 2 recording |
| Y | 7 | Additional Tardigrade 3 recording |
| 6 | 8 | Swimming *C. reinhardtii* cells |
| 7 | 9 | Flowing *C. reinhardtii* cells |
| 8 | 10 | Computationally efficient neuronal tracking evaluated offline |

The script [`Video/movie8.ipynb`](Video/movie8.ipynb) retains its historical
filename and now corresponds to Supplementary Movie 10. The movie
synchronization/export tool for the additional tardigrade recordings is
documented in [`Video/SyncStudio/README.md`](Video/SyncStudio/README.md).

## Tardigrade fiber identifiers

The canonical CSV keys are stable machine identifiers. Manuscript labels use
`L-4`, `R-4`, and `R-3 (inner/outer)`; both forms are recorded in the
[tardigrade manifest and identifier history](tardigrade_supplementary/README.md).

| Canonical CSV key | Current manuscript label | Current panel |
| --- | --- | --- |
| `T1_Leg4-L_seg1` | Tardigrade 1, L-4, segment 1 | Supplementary Fig. 10d, left; also Fig. 3c |
| `T1_Leg4-R_seg2` | Tardigrade 1, R-4, segment 2 | Supplementary Fig. 10d, right |
| `T2_Leg4-L_seg1` | Tardigrade 2, L-4, segment 1 | Supplementary Fig. 10e, left |
| `T2_Leg4-R_seg1` | Tardigrade 2, R-4, segment 1 | Supplementary Fig. 10e, right |
| `T3_Leg3-R_inner_seg1` | Tardigrade 3, R-3 (inner), segment 1 | Supplementary Fig. 10f, left |
| `T3_Leg3-R_outer_seg1` | Tardigrade 3, R-3 (outer), segment 1 | Supplementary Fig. 10f, right |

For Tardigrade 3 only, the fiber formerly called `Leg2-R` is now designated
`R-3 (outer)`, and the fiber formerly called `Leg3-R` is designated
`R-3 (inner)`. Both are **putatively** assigned to the third right leg;
inner/outer describe their relative spatial positions. This label correction
does not change the stored measurements or imply that the two fibers are
independent animals.
