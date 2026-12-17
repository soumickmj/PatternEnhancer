"""`patternenhancer evaluate`: per-subject metrics, subgroup summaries and paired tests ACROSS SUBJECTS (never slices)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from patternenhancer.Bridge.cli import command

MIN_SUBJECTS = 6  # below this the smallest two-sided Wilcoxon p exceeds 0.05


def subject_name(path):
    return Path(path).name.removesuffix(".gz").removesuffix(".nii")


def collect(spec):
    """{subject: path} from a file or a folder of files."""
    path = Path(spec)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file() and not p.name.endswith((".json", "_std.nii.gz")))
    if not files:
        raise SystemExit(f"no files in {spec}")
    return {subject_name(f): f for f in files}


def subject_metrics(pred, gt, data_range, mask=None, mode=None):
    """One row of metrics for a volume; complex data also gets magnitude and phase metrics."""
    from patternenhancer.Engineering import metrics as M

    row = {}
    mode = mode or ("3d" if min(M._np(gt).shape) >= 11 else "slice")
    if np.iscomplexobj(M._np(gt)):
        pm = M._np(gt)
        phase_mask = M._np(mask).astype(bool) if mask is not None else np.abs(pm) > 0.1 * np.abs(pm).max()
        row.update(M.magnitude_metrics(pred, gt, data_range, mode))
        row.update(M.phase_metrics(pred, gt, phase_mask, mode))
        return row
    keep = None if mask is None else M._np(mask).astype(bool)
    row["ssim"] = M.ssim(pred, gt, data_range, mode, keep)
    row.update(psnr=M.psnr(pred, gt, data_range, keep), rmse=M.rmse(pred, gt, keep), nrmse=M.nrmse(pred, gt, data_range, keep))
    return row


def evaluate_folder(pred, gt, data_range=None, mask=None, other=None):
    """DataFrame, one row per subject present in both `pred` and `gt` (paths: file or folder). `other`: the predictions these
    will be compared with; both sets then get the same definition of SSIM."""
    from patternenhancer.Engineering.datasets import io

    preds, gts = collect(pred), collect(gt)
    masks = collect(mask) if mask else {}
    if Path(pred).is_file() and Path(gt).is_file():  # two single files with different names
        preds, gts = {"subject": next(iter(preds.values()))}, {"subject": next(iter(gts.values()))}
    missing = sorted(set(preds) - set(gts))
    if missing:
        raise SystemExit(f"no ground truth for: {', '.join(missing)}")
    if mask and set(preds) - set(masks):
        raise SystemExit(f"no mask for: {', '.join(sorted(set(preds) - set(masks)))}")
    rows = []  # one definition of SSIM for the whole cohort
    subjects = set(preds) | (set(collect(other)) & set(gts) if other else set())
    mode = "3d" if all(min(io.read(gts[name]).data.shape) >= 11 for name in subjects) else "slice"
    for name, path in preds.items():
        p, g = io.read(path).data, io.read(gts[name]).data
        p = p.abs() if p.is_complex() and not g.is_complex() else p
        m = io.read(masks[name]).data if mask else None
        span = float(g.abs().max()) if data_range is None else data_range
        rows.append({"subject": name, **subject_metrics(p, g, span, m, mode)})
    frame = pd.DataFrame(rows)
    frame.attrs["ssim_mode"] = mode
    return frame


def attach_meta(frame, meta_csv):
    meta = pd.read_csv(meta_csv, dtype={"subject": str})
    if missing := sorted(set(frame["subject"]) - set(meta["subject"])):
        raise SystemExit(f"subjects without a row in the meta csv: {', '.join(missing)}")
    return frame.merge(meta, on="subject", how="left")


def summarise(frame, metric_names, by=()):
    """n subjects, mean, SD, median and IQR (q25, q75) of every metric, overall and per subgroup."""
    groups = [("all", "all", frame)]
    for column in by:
        groups += [(column, str(value), part) for value, part in frame.groupby(column)]
    rows = []
    for column, value, part in groups:
        for metric in metric_names:
            x = part[metric].dropna()
            rows.append({"by": column, "group": value, "metric": metric, "n_subjects": len(x), "mean": x.mean(),
                         "sd": x.std(ddof=1) if len(x) > 1 else np.nan, "median": x.median(),
                         "q25": x.quantile(.25), "q75": x.quantile(.75)})
    return pd.DataFrame(rows)


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def compare(first, second, metric_names):
    """Paired Wilcoxon signed-rank test per metric across the subjects both frames share; Holm over the metrics."""
    from scipy.stats import wilcoxon

    a, b = first.set_index("subject"), second.set_index("subject")
    shared = a.index.intersection(b.index)
    if len(shared) < MIN_SUBJECTS:
        raise SystemExit(f"only {len(shared)} subjects in common: at least {MIN_SUBJECTS} are needed for a paired "
                         "Wilcoxon test, and it is across subjects, never slices")
    rows = []
    for metric in metric_names:
        d = a.loc[shared, metric] - b.loc[shared, metric]
        test = wilcoxon(d) if (d != 0).any() else None
        rows.append({"metric": metric, "n_subjects": len(shared), "median_difference": d.median(),
                     "statistic": test.statistic if test else np.nan, "p": test.pvalue if test else 1.0})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"])
    return table


def definitions(metric_names, data_range):
    from patternenhancer.Engineering.metrics import DEFINITIONS

    return {"data_range": "maximum of the ground truth" if data_range is None else data_range, "metrics": {m: DEFINITIONS.get(m, "") for m in metric_names},
            "test": f"paired Wilcoxon signed-rank across subjects (n >= {MIN_SUBJECTS}), two-sided, Holm over the metrics",
            "summary": "n subjects, mean, SD (ddof 1), median, q25 and q75"}


def panel(inp, out, gt, path, index=None):
    """Input / output / ground truth / |difference| of one slice (2D arrays or the middle slice of volumes)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from patternenhancer.Engineering.metrics import _np

    images = [np.abs(_np(x)) for x in (inp, out, gt)]
    if images[0].ndim == 3:
        images = [x[images[0].shape[0] // 2 if index is None else index] for x in images]
    low, high = images[2].min(), images[2].max()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, image, title in zip(axes, [*images, np.abs(images[1] - images[2])], ("input", "output", "ground truth", "|difference|")):
        shown = ax.imshow(image, cmap="gray", **({"vmin": low, "vmax": high} if title != "|difference|" else {"vmin": 0}))
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(shown, ax=axes[-1], fraction=0.046)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def boxplot(frame, metric, by, path):
    """One box per subgroup of `by` (all subjects when `by` is None), the subjects overlaid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("all", frame)] if by is None else [(str(k), v) for k, v in frame.groupby(by)]
    fig, ax = plt.subplots(figsize=(1.2 * len(groups) + 2, 3.5))
    ax.boxplot([g[metric].dropna() for _, g in groups], tick_labels=[f"{k}\n(n={len(g)})" for k, g in groups], showfliers=False)
    for i, (_, g) in enumerate(groups, 1):
        ax.plot(np.full(len(g), i) + np.linspace(-.15, .15, len(g)), g[metric], "k.", alpha=.5)
    ax.set_ylabel(metric)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@command("evaluate", "metrics, subgroup summaries and paired tests for predictions against ground truth")
def evaluate(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frame = evaluate_folder(args.pred, args.gt, args.data_range, args.mask, args.compare)
    names, mode = list(frame.columns.drop("subject")), frame.attrs["ssim_mode"]
    by = [c for c in (args.by or "").split(",") if c]
    if by and not args.meta:
        raise SystemExit("--by needs --meta")
    if args.meta:
        frame = attach_meta(frame, args.meta)
    if unknown := [c for c in by if c not in frame.columns]:
        raise SystemExit(f"--by columns not in the meta csv: {', '.join(unknown)}")
    frame.to_csv(out / "per_subject.csv", index=False)
    summarise(frame, names, by).to_csv(out / "summary.csv", index=False)
    for metric in names:
        for column in by or [None]:
            boxplot(frame, metric, column, out / f"box_{metric}{'_' + column if column else ''}.png")
    info = definitions(names, args.data_range) | {"ssim_mode": mode}
    if args.compare:
        other = evaluate_folder(args.compare, args.gt, args.data_range, args.mask, args.pred)
        table = compare(frame, other, names)
        table.to_csv(out / "comparison.csv", index=False)
        info["comparison"] = {"first": str(args.pred), "second": str(args.compare)}
        print(table.to_string(index=False))
    (out / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    print(summarise(frame, names).to_string(index=False))


def _arguments(p):
    p.add_argument("--pred", required=True, help="file or folder of predictions")
    p.add_argument("--gt", required=True, help="file or folder of ground truth, paired by file name")
    p.add_argument("--mask", help="file or folder of masks (the ROI of the metrics; the phase mask of complex data)")
    p.add_argument("--meta", help="csv with a `subject` column and subgroup columns (scanner, contrast, anatomy, ...)")
    p.add_argument("--by", help="comma-separated meta columns to summarise by, for example scanner,contrast")
    p.add_argument("--compare", help="a second folder of predictions: paired Wilcoxon test across subjects")
    p.add_argument("--data-range", type=float,
                   help="for SSIM, PSNR and NRMSE; default: the maximum of each subject's ground truth. CT: give the HU span")
    p.add_argument("--output", required=True, help="folder for the csv, json and figures")


evaluate.arguments = _arguments
