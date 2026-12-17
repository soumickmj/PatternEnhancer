"""The reproduction table (Cargo/reproduction.yaml): every row starts "not run" and is filled from evaluation CSVs."""
from pathlib import Path

import pandas as pd
import yaml

TABLE = Path(__file__).parents[1] / "Cargo" / "reproduction.yaml"


def load(path=TABLE):
    return yaml.safe_load(Path(path).read_text())


def judge(row, observed):
    """'met' when |observed - target| is within the row's tolerance, else 'not met'."""
    tolerance = row["tolerance"]
    if "abs" in tolerance:
        allowed = tolerance["abs"]
    elif tolerance.get("sd") is not None:
        allowed = tolerance["sd"]
    else:
        raise ValueError(f"{row['id']}: fill in the reported standard deviation (tolerance.sd) from the paper first")
    return "met" if abs(observed - row["target"]) <= allowed else "not met"


def fill(rows, results):
    """New rows. `results` maps a row id to the `per_subject.csv` of `patternenhancer evaluate`; the observed number is the mean
    over subjects of the row's metric. Rows without a result stay "not run"."""
    unknown = set(results) - {r["id"] for r in rows}
    if unknown:
        raise KeyError(f"no such row: {', '.join(sorted(unknown))}")
    out = []
    for row in rows:
        row = dict(row)
        if row["id"] in results:
            row["observed"] = float(pd.read_csv(results[row["id"]])[row["metric"]].mean())
            row["status"] = judge(row, row["observed"])
        out.append(row)
    return out


def save(rows, path):
    Path(path).write_text(yaml.safe_dump(rows, sort_keys=False, width=120))
