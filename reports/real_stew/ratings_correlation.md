# ratings.txt vs filename-label correlation

`ratings.txt` is not used for training or labeling anywhere in this codebase (see `condition_from_path` in `hmb_kuramoto_ode/data/stew.py`); this report only checks after the fact whether subjects' self-reported 1-9 workload ratings move consistently with the filename-derived binary label (0 = `sub{ID}_lo.txt`, 1 = `sub{ID}_hi.txt`).

Matched subjects (present in both `ratings.txt` and `dataset/`): `['01', '02', '03', '04', '06', '07', '08', '09', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23', '25', '26', '27', '28', '29', '30', '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41', '43', '44', '45', '46', '47', '48']` (n=45).

Subjects with recordings but no `ratings.txt` line, excluded from this analysis: `['05', '24', '42']`.

- Mean low-condition rating: `1.800`
- Mean high-condition rating: `6.578`
- Point-biserial correlation (label 0/1 vs. pooled rating): `r=0.890`, `p=7.807e-32`
- Spearman rank correlation: `rho=0.868`, `p=1.805e-28`
- Paired t-test, high vs low rating per subject: `t=22.437`, `p=1.018e-25`
- Wilcoxon signed-rank test, high vs low: `W=0.000`, `p=4.297e-09`
- Paired Cohen's d: `3.345`

A positive, significant correlation and a positive paired difference mean subjects rated the SIMKAP (`hi`) session as more mentally demanding than the rest (`lo`) session, i.e. the subjective self-report agrees with the filename-derived binary label used everywhere else in this repository. This is a sanity check on the dataset, not a model result.

![Per-subject ratings vs filename label](ratings_correlation.svg)
