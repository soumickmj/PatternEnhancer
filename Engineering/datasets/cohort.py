"""`patternenhancer cohort`: what is in a DICOM tree (`audit`), and patient-level splits for training and testing (`split`)."""
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from patternenhancer.Bridge.cli import command

SPLITS = ("train", "val", "test")
NO_ID = "no PatientID: write the `patient` of this series by hand, one value per person"


def split_cohort(table, by=("scanner", "contrast", "anatomy", "stent"), holdout=None, fractions=(0.7, 0.15, 0.15), seed=0):
    """`table` has one row per series with the columns `patient`, `series` (its file or folder name), `scanner` and those in
    `by`. Returns it with a column `split`: train, val, test, heldout or unused.

    All series of a patient go to the same split. Patients are drawn from each combination of the `by` values in proportion.
    `holdout`: scanner never seen in training. Every patient with a series on it is held out; what these patients have on
    other scanners is `unused`, because the same body in the training set would spoil the test.
    """
    table = table.reset_index(drop=True)
    by = list(by)
    if missing := [c for c in ("patient", "series", "scanner", *by) if c not in table]:
        raise ValueError(f"the table has no column {', '.join(missing)}")
    if table["patient"].isna().any() or (table["patient"].astype(str).str.strip() == "").any():
        raise ValueError("series without a patient (no PatientID in the headers?): fill in the `patient` column by hand, one "
                         "value per person; `unknown` would put different people into one patient")
    if empty := [c for c in {"patient", "series", "scanner", *by} if table[c].isna().any()]:
        raise ValueError(f"empty cells in {', '.join(sorted(empty))}: write `unknown` if it is not known")
    if len(fractions) != 3 or min(fractions) < 0 or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError(f"fractions={fractions} must be three numbers >= 0 (train, val, test) that add up to 1")
    if holdout is not None and holdout not in set(table["scanner"]):
        raise ValueError(f"no series from scanner {holdout!r}; there are: {', '.join(sorted(set(table['scanner'])))}")
    held = set(table.loc[table["scanner"] == holdout, "patient"])

    # one stratum per patient; sorted, so that the order of the rows does not matter
    strata = defaultdict(list)
    for patient, rows in table[~table["patient"].isin(held)].groupby("patient"):
        strata[tuple("+".join(sorted(set(rows[c].astype(str)))) for c in by)].append(patient)
    rng, queue = np.random.default_rng(seed), []
    for key in rng.permutation(len(strata)):
        stratum = strata[sorted(strata)[key]]
        queue += [stratum[i] for i in rng.permutation(len(stratum))]
    # walking along the strata, each patient goes to the split that lags furthest behind its share: every stratum
    # and the whole cohort keep the fractions to about one patient
    split, counts = {}, np.zeros(3)
    for i, patient in enumerate(queue, 1):
        k = int(np.argmax(np.array(fractions) * i - counts))
        counts[k] += 1
        split[patient] = SPLITS[k]
    table["split"] = [split.get(p) or ("heldout" if s == holdout else "unused")
                      for p, s in zip(table["patient"], table["scanner"])]
    return table


def write_split(table, output, by=(), **settings):
    """`splits.csv` for `split_csv`, `assignment.csv`, and `summary.json` with the patients per split and subgroup."""
    # `split_csv` matches by substring of the file name: "ct_1" would also select "ct_10"
    names = list(table["series"].astype(str))
    if len(set(names)) < len(names) or any(a in b for a in names for b in names if a is not b):
        clash = next((a, b) for i, a in enumerate(names) for j, b in enumerate(names) if i != j and a in b)
        raise ValueError(f"series name {clash[0]!r} is part of {clash[1]!r}: a split file could not tell them apart. Rename "
                         "the folders, for example with leading zeros")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    columns = {s: sorted(table.loc[table["split"] == s, "series"].astype(str)) for s in (*SPLITS, "heldout")}
    pd.DataFrame({s: pd.Series(v, dtype=str) for s, v in columns.items()}).to_csv(output / "splits.csv", index=False)
    table.to_csv(output / "assignment.csv", index=False)
    patients = {c: {f"{value} / {split}": int(n) for (value, split), n in
                    table.astype({c: str}).groupby([c, "split"])["patient"].nunique().items()} for c in by}
    summary = {**settings, "patients": {k: int(v) for k, v in table.groupby("split")["patient"].nunique().items()},
               "series": {k: int(v) for k, v in table["split"].value_counts().items()}, "patients_by": patients}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def audit(root):
    """One dict per series under `root`, from the DICOM headers alone. No names, dates, descriptions or original identifiers:
    patients and series are pseudonyms. Also returns {series: its files}, kept apart because paths often hold names."""
    import pydicom
    from pydicom.misc import is_dicom

    from .io.dicom import _pseudonym, _series_pseudonym

    series, paths = {}, defaultdict(list)
    for folder, _, files in os.walk(root):
        for path in (Path(folder) / f for f in sorted(files)):
            if path.name == "DICOMDIR" or not is_dicom(path):
                continue
            ds = pydicom.dcmread(path, stop_before_pixels=True)
            uid = str(ds.get("SeriesInstanceUID", ""))
            series.setdefault(uid, []).append(ds)
            paths[uid].append(path.resolve())
    rows, files = [], {}
    for uid, slices in series.items():
        ds = slices[0]
        name = _series_pseudonym(uid)
        files[name] = sorted(paths[uid])
        row = {"patient": _pseudonym(ds.PatientID, ds.get("StudyInstanceUID", "")) if ds.get("PatientID") else "", "series": name, "modality": ds.get("Modality", ""),
               "manufacturer": ds.get("Manufacturer", ""), "scanner": ds.get("ManufacturerModelName", ""),
               "device": hashlib.sha256(str(ds.DeviceSerialNumber).encode()).hexdigest()[:8] if ds.get("DeviceSerialNumber") else "",
               "kernel": ds.get("ConvolutionKernel", ""), "body_part": ds.get("BodyPartExamined", ""),
               "contrast": "yes" if ds.get("ContrastBolusAgent") else "no", "kvp": ds.get("KVP", ""),
               "image_type": ds.get("ImageType", ""), "thickness_mm": ds.get("SliceThickness", "")}
        row = {k: "/".join(map(str, v)) if isinstance(v, pydicom.multival.MultiValue) else str(v) for k, v in row.items()}
        for k in ("manufacturer", "scanner", "kernel", "body_part", "image_type"):  # a spreadsheet would run `=...`
            row[k] = "'" + row[k] if re.match(r"[=+\-@]", row[k]) else row[k]
        row |= _geometry(slices)
        if not row["patient"]:
            row["problem"] = "; ".join(p for p in (NO_ID, row["problem"]) if p)
        rows.append(row)
    return sorted(rows, key=lambda r: (r["patient"], r["series"])), files


def _geometry(slices):
    """Matrix, spacing from the positions, and what would keep `io.read` from reading the series."""
    ds = slices[0]
    out = {"slices": len(slices), "rows": ds.get("Rows", ""), "columns": ds.get("Columns", ""), "increment_mm": "",
           "pixel_mm": "", "problem": ""}
    if "NumberOfFrames" in ds:
        return out | {"slices": int(ds.NumberOfFrames), "problem": "multi-frame: geometry not audited"}
    if any(k not in s for s in slices for k in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing")):
        return out | {"problem": "no geometry (scout, report or secondary capture)"}
    out["pixel_mm"] = "/".join(f"{float(v):.4f}" for v in ds.PixelSpacing)
    frames = {(s.Rows, s.Columns, *np.round([*map(float, s.ImageOrientationPatient), *map(float, s.PixelSpacing)], 3))
              for s in slices}
    if len(frames) > 1:
        return out | {"problem": "slices differ in orientation, pixel size or matrix"}
    if len(slices) == 1:
        return out | {"problem": "one slice"}
    along = np.array(ds.ImageOrientationPatient, float)
    along = np.cross(along[:3], along[3:])
    steps = np.diff(np.sort([np.array(s.ImagePositionPatient, float) @ along for s in slices]))
    step = float(np.median(steps))
    out["increment_mm"] = round(step, 4)
    if steps.min() < 0.5 * step or step == 0:
        out["problem"] = "repeated slice positions (several phases or reconstructions?)"
    elif steps.max() > 1.5 * step:
        out["problem"] = "missing slices"
    elif np.abs(steps - step).max() > 0.02 * step:
        out["problem"] = "uneven slice spacing"
    return out


@command("cohort", "audit a DICOM tree, or split a cohort by patient with one scanner held out")
def cohort(args):
    output = Path(args.output)
    if args.action == "audit":
        rows, files = audit(args.root)
        if not rows:
            raise SystemExit(f"no DICOM files under {args.root}")
        if args.links and (output / "series").exists():
            raise SystemExit(f"{output / 'series'} exists: give a new --output, the links of two audits must not be mixed")
        output.mkdir(parents=True, exist_ok=True)
        output.chmod(0o700)
        pd.DataFrame(rows).to_csv(output / "audit.csv", index=False)
        with open(os.open(output / "folders-CONFIDENTIAL.csv", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("series", "folder"))
            writer.writerows((name, folder) for name, where in files.items() for folder in sorted({p.parent for p in where}))
        for row in rows if args.links else ():
            if row["problem"] in ("", NO_ID):
                folder = output / "series" / row["series"]
                folder.mkdir(parents=True)
                for i, path in enumerate(files[row["series"]]):
                    (folder / f"{i:05d}").symlink_to(path)
        patients, problems = len({r["patient"] for r in rows} - {""}), sum(bool(r["problem"]) for r in rows)
        if "PATTERNENHANCER_PSEUDONYM_KEY" not in os.environ:
            print("hint: without PATTERNENHANCER_PSEUDONYM_KEY the pseudonyms are plain hashes of the patient IDs and can be recomputed "
                  "from a list of IDs; set it to a secret kept with the study")
        print(f"{len(rows)} series of {patients} patients, {problems} with a problem: {output / 'audit.csv'}")
        return
    by = [c for c in args.by.split(",") if c]
    try:
        table = split_cohort(pd.read_csv(args.csv, dtype=str, keep_default_na=False, na_values=[""]), by, args.holdout_scanner,
                             args.fractions, args.seed)
        summary = write_split(table, output, dict.fromkeys(["scanner", *by]), seed=args.seed, fractions=args.fractions,
                              holdout_scanner=args.holdout_scanner)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    print(json.dumps(summary, indent=2))


def _arguments(p):
    actions = p.add_subparsers(dest="action", required=True)
    a = actions.add_parser("audit", help="one row per series from the DICOM headers; pseudonyms, no names")
    a.add_argument("--root", required=True, help="folder with the DICOM files, searched at any depth")
    a.add_argument("--output", required=True, help="folder for audit.csv and folders-CONFIDENTIAL.csv (pseudonym -> folder)")
    a.add_argument("--links", action="store_true", help="also make <output>/series/<pseudonym>/ with links to the files of every "
                   "series without a problem: folder names without patient data, and one series per folder")
    s = actions.add_parser("split", help="stratified patient-level splits")
    s.add_argument("--csv", required=True, help="one row per series: patient, series (file or folder name), scanner, ...")
    s.add_argument("--by", default="scanner,contrast,anatomy,stent", help="columns to stratify by")
    s.add_argument("--holdout-scanner", help="value of `scanner` kept out of training for the generalisation test")
    s.add_argument("--fractions", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"),
                   help="shares of the patients")
    s.add_argument("--seed", type=int, default=0, help="seed of the random assignment")
    s.add_argument("--output", required=True, help="folder for splits.csv (for `split_csv`), assignment.csv and summary.json")


cohort.arguments = _arguments
