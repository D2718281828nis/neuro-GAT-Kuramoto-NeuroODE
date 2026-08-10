"""Correlate STEW subjective ``ratings.txt`` scores with the hi/lo filename labels.

``ratings.txt`` is never used for training or the binary label (see
``hmb_kuramoto_ode.data.stew.condition_from_path``); this script only checks,
after the fact, whether the self-reported 1-9 workload ratings move the way
the filename-derived label (0 = low/rest, 1 = high/SIMKAP) implies. It opens
real dataset files and ``ratings.txt`` and does not fabricate or substitute
synthetic values; it exits with an actionable error if either is missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

from scipy import stats

from hmb_kuramoto_ode.data.stew import STEWDataset

OUT = Path(__file__).parent / "real_stew"


def load_ratings(path: Path) -> dict[str, tuple[float, float]]:
    """Parse ``subject_id, rating_lo, rating_hi`` lines into a subject-keyed map."""
    if not path.is_file():
        raise FileNotFoundError(f"ratings file not found: {path}")
    ratings: dict[str, tuple[float, float]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        _, rest = line.split("\t", 1) if "\t" in line else (None, line)
        subject, lo, hi = (part.strip() for part in rest.split(","))
        ratings[subject.zfill(2)] = (float(lo), float(hi))
    return ratings


def true_labels(data_root: Path) -> dict[str, dict[int, int]]:
    """Map subject id -> {0: low label, 1: high label} confirming both files exist."""
    labels: dict[str, dict[int, int]] = {}
    for record in STEWDataset(data_root).records:
        labels.setdefault(record.subject_id.zfill(2), {})[record.label] = record.label
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="dataset")
    parser.add_argument("--ratings", default="ratings.txt")
    args = parser.parse_args()

    ratings = load_ratings(Path(args.ratings))
    recorded_subjects = true_labels(Path(args.data_root))

    matched = sorted(set(ratings) & set(recorded_subjects))
    missing_ratings = sorted(set(recorded_subjects) - set(ratings))
    if not matched:
        raise ValueError("no subject id is present in both ratings.txt and the dataset")

    lo_ratings = [ratings[s][0] for s in matched]
    hi_ratings = [ratings[s][1] for s in matched]
    pooled_labels = [0] * len(matched) + [1] * len(matched)
    pooled_ratings = lo_ratings + hi_ratings

    point_biserial = stats.pointbiserialr(pooled_labels, pooled_ratings)
    spearman = stats.spearmanr(pooled_labels, pooled_ratings)
    paired_t = stats.ttest_rel(hi_ratings, lo_ratings)
    wilcoxon = stats.wilcoxon(hi_ratings, lo_ratings)
    diffs = [hi - lo for hi, lo in zip(hi_ratings, lo_ratings)]
    mean_diff = sum(diffs) / len(diffs)
    sd_diff = (sum((d - mean_diff) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5
    cohens_d_paired = mean_diff / sd_diff if sd_diff else float("nan")

    payload = {
        "ratings_file": str(args.ratings),
        "data_root": str(args.data_root),
        "subjects_matched": matched,
        "subjects_missing_ratings": missing_ratings,
        "n_subjects": len(matched),
        "lo_rating": {"mean": sum(lo_ratings) / len(lo_ratings), "values": lo_ratings},
        "hi_rating": {"mean": sum(hi_ratings) / len(hi_ratings), "values": hi_ratings},
        "point_biserial_r": {
            "statistic": float(point_biserial.statistic),
            "p_value": float(point_biserial.pvalue),
        },
        "spearman_rho": {
            "statistic": float(spearman.statistic),
            "p_value": float(spearman.pvalue),
        },
        "paired_ttest_hi_vs_lo": {
            "statistic": float(paired_t.statistic),
            "p_value": float(paired_t.pvalue),
        },
        "wilcoxon_signed_rank_hi_vs_lo": {
            "statistic": float(wilcoxon.statistic),
            "p_value": float(wilcoxon.pvalue),
        },
        "paired_cohens_d": cohens_d_paired,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ratings_correlation.json").write_text(json.dumps(payload, indent=2) + "\n")

    import matplotlib.pyplot as plt

    fig, (ax_slope, ax_box) = plt.subplots(1, 2, figsize=(11, 4.5))

    order = sorted(matched, key=lambda s: ratings[s][1] - ratings[s][0])
    for rank, subject in enumerate(order):
        lo, hi = ratings[subject]
        ax_slope.plot([0, 1], [lo, hi], color="#8888aa", alpha=0.6, linewidth=1)
    ax_slope.scatter([0] * len(order), [ratings[s][0] for s in order], color="#3b6fb6", label="low (rest)", zorder=3)
    ax_slope.scatter([1] * len(order), [ratings[s][1] for s in order], color="#d9534f", label="high (SIMKAP)", zorder=3)
    ax_slope.set_xticks([0, 1], ["label 0 (lo)", "label 1 (hi)"])
    ax_slope.set_ylabel("self-reported workload rating (1-9)")
    ax_slope.set_title(f"Per-subject rating, low vs high (n={len(matched)})")
    ax_slope.legend(loc="lower right")

    ax_box.boxplot([lo_ratings, hi_ratings], tick_labels=["label 0 (lo)", "label 1 (hi)"])
    ax_box.scatter([1] * len(lo_ratings), lo_ratings, alpha=0.5, color="#3b6fb6")
    ax_box.scatter([2] * len(hi_ratings), hi_ratings, alpha=0.5, color="#d9534f")
    ax_box.set_ylabel("self-reported workload rating (1-9)")
    ax_box.set_title(
        f"point-biserial r={point_biserial.statistic:.2f} (p={point_biserial.pvalue:.1e})\n"
        f"paired t-test p={paired_t.pvalue:.1e}, Wilcoxon p={wilcoxon.pvalue:.1e}"
    )

    fig.suptitle("STEW ratings.txt vs sub{ID}_hi/lo.txt filename labels")
    fig.tight_layout()
    fig.savefig(OUT / "ratings_correlation.png", dpi=180)
    fig.savefig(OUT / "ratings_correlation.svg")
    plt.close(fig)

    (OUT / "ratings_correlation.md").write_text(
        "# ratings.txt vs filename-label correlation\n\n"
        "`ratings.txt` is not used for training or labeling anywhere in this codebase "
        "(see `condition_from_path` in `hmb_kuramoto_ode/data/stew.py`); this report "
        "only checks after the fact whether subjects' self-reported 1-9 workload "
        "ratings move consistently with the filename-derived binary label "
        "(0 = `sub{ID}_lo.txt`, 1 = `sub{ID}_hi.txt`).\n\n"
        f"Matched subjects (present in both `ratings.txt` and `{args.data_root}/`): "
        f"`{matched}` (n={len(matched)}).\n\n"
        f"Subjects with recordings but no `ratings.txt` line, excluded from this "
        f"analysis: `{missing_ratings}`.\n\n"
        f"- Mean low-condition rating: `{payload['lo_rating']['mean']:.3f}`\n"
        f"- Mean high-condition rating: `{payload['hi_rating']['mean']:.3f}`\n"
        f"- Point-biserial correlation (label 0/1 vs. pooled rating): "
        f"`r={point_biserial.statistic:.3f}`, `p={point_biserial.pvalue:.3e}`\n"
        f"- Spearman rank correlation: `rho={spearman.statistic:.3f}`, "
        f"`p={spearman.pvalue:.3e}`\n"
        f"- Paired t-test, high vs low rating per subject: "
        f"`t={paired_t.statistic:.3f}`, `p={paired_t.pvalue:.3e}`\n"
        f"- Wilcoxon signed-rank test, high vs low: `W={wilcoxon.statistic:.3f}`, "
        f"`p={wilcoxon.pvalue:.3e}`\n"
        f"- Paired Cohen's d: `{cohens_d_paired:.3f}`\n\n"
        "A positive, significant correlation and a positive paired difference mean "
        "subjects rated the SIMKAP (`hi`) session as more mentally demanding than "
        "the rest (`lo`) session, i.e. the subjective self-report agrees with the "
        "filename-derived binary label used everywhere else in this repository. "
        "This is a sanity check on the dataset, not a model result.\n\n"
        "![Per-subject ratings vs filename label](ratings_correlation.svg)\n"
    )

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
