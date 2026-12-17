# DICOM cohorts: `patternenhancer cohort`

A folder of DICOM from a hospital system is a pile of series with patient names in the paths. `patternenhancer cohort` does two jobs
before any training. `audit` reads only the DICOM headers and writes a table with one row per series, with pseudonyms instead of names and
a note on every series that the reader cannot load. `split` takes such a table, plus the columns you add, and divides the **patients**
(never the series of one patient) into train, validation and test sets, optionally keeping one scanner out of training for a
generalisation test. The output feeds [`patternenhancer pcct`](pcct.md) and the data options of `train`. Research use only. Not a
medical device. Read the [patient data note](../patient-data.md) first if the series belong to real people.

The examples on this page use **synthetic DICOM**: phantoms written as CT series with made-up patient IDs, as in the tests of the
code. No real patient data were used.

## A minimal example

The tree `pacs/` holds 13 made-up patients with a PatientID, one thin CT series each, on three scanners (`ScannerA`, `ScannerB`, `ScannerC`),
and one more series that has no PatientID. One of the patients also has a second series on scanner C, and one series has a missing slice. The
[script at the end of this page](#the-synthetic-data) writes it.

```bash
patternenhancer cohort audit --root pacs --output audit --links
```

```text
hint: without PATTERNENHANCER_PSEUDONYM_KEY the pseudonyms are plain hashes of the patient IDs and can be recomputed from a list of IDs; set it to a secret kept with the study
15 series of 13 patients, 2 with a problem: audit/audit.csv
```

The hint says what [Pseudonyms](#pseudonyms) explains: for real data, set the key first. Then write the table for `split`: one row per
series with the columns `patient`, `series`, `scanner` and the columns to stratify by. The audit knows the scanner and contrast
from the headers, but not the anatomy you care about, nor whether there is a stent. Add those yourself, and give a
`patient` to every series that has none:

```python
import pandas as pd

t = pd.read_csv("audit/audit.csv", dtype=str, keep_default_na=False)
t = t[t.problem != "missing slices"]                       # leave out series that cannot be read
t.loc[t.patient == "", "patient"] = "sub-manual-0001"      # one value per person, written by you
t = t.rename(columns={"body_part": "anatomy"})
t["stent"] = "no"                                          # from your own records
t[["patient", "series", "scanner", "contrast", "anatomy", "stent"]].to_csv("cohort.csv", index=False)
```

```bash
patternenhancer cohort split --csv cohort.csv --holdout-scanner ScannerC --seed 1 --output split
```

```text
{
  "seed": 1,
  "fractions": [0.7, 0.15, 0.15],
  "holdout_scanner": "ScannerC",
  "patients": {"heldout": 5, "test": 1, "train": 6, "unused": 1, "val": 1},
  "series": {"train": 6, "heldout": 5, "unused": 1, "test": 1, "val": 1},
  "patients_by": {
    "scanner": {"ScannerA / test": 1, "ScannerA / train": 1, "ScannerA / unused": 1, ...},
    ...
  }
}
```

(The real output has one number per line; it is shortened here. The `patients` entry counts patients, the `series` entry counts series.)

The folder `split/` now has `splits.csv`, `assignment.csv` and `summary.json`. With only 13 patients, the validation and test sets have
one patient each. Use more patients in a real study.

## `audit`

```text
patternenhancer cohort audit --root DIR --output DIR [--links]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--root DIR` | required | A folder searched recursively for DICOM files. Files that are not DICOM and `DICOMDIR` files are skipped. |
| `--output DIR` | required | Folder for the results. Created with mode `0700` (only you can open it). |
| `--links` | off | Also make `<output>/series/<pseudonym>/`, a folder of symbolic links to the files of every usable series. |

Series are found by their `SeriesInstanceUID`, not by folder, so a folder that holds two series gives two rows, and a series spread
over two folders gives one row. Only headers are read, never pixel data, so an audit of a large tree is fast.

### `audit.csv`

One row per series, sorted by patient and series. No names, birth dates, study dates or free-text descriptions are copied.

| Column | From (DICOM header) | Notes |
| --- | --- | --- |
| `patient` | `PatientID` | A pseudonym `sub-<12 hex>`. Empty if the series has no PatientID, see below. |
| `series` | `SeriesInstanceUID` | A pseudonym `ser-<12 hex>`. This is also the name of the folder made by `--links`. |
| `modality` | `Modality` | |
| `manufacturer`, `scanner` | `Manufacturer`, `ManufacturerModelName` | `scanner` is the model name, the column `split` uses to hold a scanner out. |
| `device` | `DeviceSerialNumber` | The first 8 characters of its SHA-256, or empty. It tells two machines of one model apart without giving the serial number. |
| `kernel` | `ConvolutionKernel` | Reconstruction kernel. |
| `body_part` | `BodyPartExamined` | |
| `contrast` | `ContrastBolusAgent` | `yes` if the field is present, otherwise `no`. |
| `kvp`, `image_type`, `thickness_mm` | `KVP`, `ImageType`, `SliceThickness` | `thickness_mm` is what the header says; the spacing that the reader uses comes from the slice positions (`increment_mm`). |
| `slices`, `rows`, `columns` | number of files, `Rows`, `Columns` | For a multi-frame file, `slices` is `NumberOfFrames`. |
| `increment_mm` | positions | Median distance between slice positions along the slice normal. |
| `pixel_mm` | `PixelSpacing` | Row/column, for example `0.4000/0.4000`. |
| `problem` | checks | Empty if the series is fine. Otherwise the first reason it would not load, see the table below. |

Values that start with `=`, `+`, `-` or `@` get a `'` in front in the text columns, so that a spreadsheet does not run them as a formula.

The rows of the example (shortened; the patient with two series is on scanners A and C):

```text
patient           series            scanner   kernel  body_part  contrast  slices  increment_mm  problem
                  ser-51320535bb40  ScannerB                                 24    0.4           no PatientID: write the `patient` ...
sub-18ecf3353031  ser-07255746fd92  ScannerA  Br64    CHEST      yes         24    0.4
sub-18ecf3353031  ser-57bb8f792dd9  ScannerC  Br64    CHEST      yes         24    0.4
...
sub-577f420f3cb9  ser-9d906219fcb5  ScannerA          CHEST      no          23    0.4           missing slices
```

### What `problem` means

| `problem` | Meaning | In `--links`? |
| --- | --- | --- |
| (empty) | The series can be read by the reader (`io.read`). | yes |
| `no PatientID: write the patient ...` | No PatientID in the headers. The series is fine, but `split` refuses it until you write the `patient`. | yes |
| `multi-frame: geometry not audited` | An enhanced multi-frame file. Its geometry is not checked. | no |
| `no geometry (scout, report or secondary capture)` | Position, orientation or pixel spacing missing. | no |
| `slices differ in orientation, pixel size or matrix` | Mixed slices in one series. | no |
| `one slice` | Cannot give a spacing. | no |
| `repeated slice positions (several phases or reconstructions?)` | Two slices at one position, for example several phases in one series. | no |
| `missing slices` | A gap larger than 1.5 times the median step. | no |
| `uneven slice spacing` | Steps differ by more than 2 % from the median. | no |

A series without PatientID keeps `patient` empty in `audit.csv`: you must write the patient yourself. (The reader `io.read` names the
subject of such a series after its study, which is not the same thing as a person.)

### The other files

| File | Content | Mode |
| --- | --- | --- |
| `folders-CONFIDENTIAL.csv` | Columns `series`, `folder`: from the pseudonym back to the folder that holds the files. The key to the table. | `0600` |
| `series/<pseudonym>/00000, 00001, ...` | Links to the DICOM files, in sorted order. One series per folder, with no patient data in the name. Made only with `--links`, and only for series that are fine or lack a PatientID. | links |

Keep `folders-CONFIDENTIAL.csv` apart from the results that you share. Give the training and evaluation commands the glob
`audit/series/*`, not the original tree: the reader takes each folder as one series, and a link folder cannot hold a second
series, which a hospital folder often does.

!!! warning
    Run `--links` into a **new** output folder. A second run into the same `--output` is refused, so that the links of two
    audits are not mixed.

### Pseudonyms

A pseudonym is the first 12 hexadecimal characters of a hash. Without a key it is the plain SHA-256 of the PatientID, so that anyone with a
list of possible IDs can compute the same pseudonym and match it. With the environment variable `PATTERNENHANCER_PSEUDONYM_KEY` set, it is
an HMAC-SHA-256 under that key: nobody without the key can recompute it. The same applies to series pseudonyms. Without the variable,
`audit` prints:

```text
hint: without PATTERNENHANCER_PSEUDONYM_KEY the pseudonyms are plain hashes of the patient IDs and can be recomputed from a list of IDs; set it to a secret kept with the study
```

Both kinds of pseudonym change with the key. In the example, the series without PatientID was `ser-51320535bb40` without a key and
`ser-d83466418663` with the key `secret123`.

- Use **one key for the whole study**, and keep it apart from the results. A different key later gives different pseudonyms.
- The reader (`io.read`, `infer`) uses the same function to name the `subject` of a volume, so the key must be the same there.
  See also [configuration](../configuration.md#environment-variables).
- A pseudonym is not anonymous. Treat everything that contains it as personal data ([patient data](../patient-data.md#pseudonyms)).

## `split`

```text
patternenhancer cohort split --csv FILE --output DIR [--by COLUMNS] [--holdout-scanner NAME]
                             [--fractions TRAIN VAL TEST] [--seed N]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--csv FILE` | required | One row per series. Must have `patient`, `series`, `scanner` and every column named in `--by`. Read as text. |
| `--by COLUMNS` | `scanner,contrast,anatomy,stent` | Comma-separated columns to stratify by. Use the columns of your table, for example `scanner,body_part`. |
| `--holdout-scanner NAME` | none | A value of the column `scanner` that is never used for training. It must occur in the table, written exactly as there. |
| `--fractions T V S` | `0.7 0.15 0.15` | Share of patients for train, validation and test. Three numbers, each at least 0, adding up to 1. |
| `--seed N` | `0` | Seed of the random choice. The same table and seed give the same split, whatever the order of the rows. |
| `--output DIR` | required | Folder for the three result files. |

### How the split is made

1. Every patient gets a **stratum**: the values of the `--by` columns over all of the patient's series (if a patient has two values in
   one column, both are used, sorted and joined with `+`). Patients with the same stratum are alike in what you want to balance.
2. If `--holdout-scanner` is given, every patient with at least one series on that scanner is **held out**. They are taken out
   before step 3. What these patients have on other scanners is marked `unused`, because their body in the training set would
   spoil the test.
3. The other patients are put into a random order (strata in random order, patients in random order inside each), and walking along
   that list each patient goes to the split that lags furthest behind its share. This keeps the fractions to about one patient in
   every stratum and in the whole cohort.
4. All series of a patient get the same split, so no patient is in two sets.

`split` values: `train`, `val`, `test`, `heldout` (patients with a series on the held-out scanner) and `unused` (other series of
those patients).

### Result files

| File | Content |
| --- | --- |
| `splits.csv` | Columns `train,val,test,heldout`; the series names of each split, one per row. The file that data options take (`split_csv`). `unused` series appear nowhere. |
| `assignment.csv` | Your table with one extra column `split`. Used by `pcct test` and, as `--meta`, by `evaluate`. |
| `summary.json` | The settings, the number of patients and series per split, and `patients_by`: patients per value of each column and split. Look here for an unbalanced subgroup. |

`splits.csv` (from the example, series names shortened):

```text
train,val,test,heldout
ser-1eadb51e92db,ser-95436b63da49,ser-9bb10c3f6122,ser-57bb8f792dd9
ser-20770c4da36b,,,ser-979a9d16c39c
...
```

The series names must be **parts of the folder or file names** of the data: this is how the data options find the files. With
`audit --links` they are the folder names, so it works without more care. If you use your own names, a name must not be a part of another
(`ct_1` and `ct_10`), and `split` refuses such a table (see [Errors](#errors)); use leading zeros.

### Using the split

In a recipe, give the dataset the glob of the series and `splits.csv`, and the name of the column to use (see
[training](train.md) and [data formats](data-formats.md)):

```yaml
data:
  train: {type: patches, root: "audit/series/*", split_csv: split/splits.csv, split: train, units: hu, patch_size: [64, 64, 64]}
  val: {type: patches, root: "audit/series/*", split_csv: split/splits.csv, split: val, units: hu, patch_size: [64, 64, 64]}
```

[`patternenhancer pcct`](pcct.md) builds these options for you from `--data` and `--cohort`. To report results by scanner,
contrast or anatomy with [`evaluate`](evaluate.md), give it `assignment.csv` as `--meta` after renaming the column `series` to `subject`
(its subject names are the file or folder names of your predictions). `pcct test` does this merge itself.

## Errors

| Message | Cause and fix |
| --- | --- |
| `no DICOM files under <root>` | The folder has no DICOM, or the path is wrong. |
| `the table has no column anatomy, stent` | `--by` names columns that your CSV lacks. Add them, or change `--by`. |
| `series without a patient (no PatientID in the headers?): fill in the patient column by hand ...` | At least one empty `patient`. Write one value per person; `unknown` would put different people into one patient. |
| `empty cells in scanner: write unknown if it is not known` | An empty cell in a column that is used. |
| `fractions=[0.5, 0.5, 0.5] must be three numbers >= 0 (train, val, test) that add up to 1` | Check the numbers. |
| `no series from scanner 'C'; there are: ScannerA, ScannerB, ScannerC` | `--holdout-scanner` must equal a value of `scanner`. |
| `series name 'ct_1' is part of 'ct_10': a split file could not tell them apart. Rename ...` | Rename the series with leading zeros. |

## Limits

- The counts in the last line of `audit` include the empty patient of series without PatientID as one patient.
- `split` only balances the columns you list. With few patients per stratum the fractions are only approximate.
- The audit finds what the headers say. A series that is fine by its headers can still hold a wrong image. Look at some.
- `audit` does not remove anything from the DICOM files and does not make them anonymous. To write de-identified output, see
  `--deidentify` in the [patient data note](../patient-data.md).
- Free-text columns copied from the headers (`manufacturer`, `scanner`, `kernel`, `body_part`, `image_type`) can in rare cases contain
  names. Look at `audit.csv` before you share it.

## The synthetic data

The tree `pacs/` of this page and of the [pcct page](pcct.md) was made with the script below, saved as `gen.py` and run as
`python gen.py pacs`. It is built like the helper `write_series` of `tests/test_pcct.py`: each phantom of the code base is written as a CT series, one file per
slice, with made-up patient IDs. Nothing in it is real.

```python
import sys
from pathlib import Path
import numpy as np, pydicom
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from patternenhancer.Engineering.datasets.phantom import Phantom

NORMAL = np.array([0, 0, 1.0]); COLUMN = np.array([0, 1.0, 0])

def write_series(folder, hu, step, pixel=0.4, patient="P", skip=(), uid=None, noid=False, **tags):
    folder.mkdir(parents=True, exist_ok=True)
    uid, frame, study = uid or generate_uid(), generate_uid(), generate_uid()
    for k, image in enumerate(np.asarray(hu)):
        if k in skip: continue
        ds = pydicom.Dataset()
        ds.SOPClassUID, ds.SOPInstanceUID = "1.2.840.10008.5.1.4.1.1.2", generate_uid()
        ds.PatientName, ds.Modality = f"Test^{patient}", "CT"
        if not noid: ds.PatientID = f"ID-{patient}"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, uid, frame
        ds.ImagePositionPatient = [round(float(v), 6) for v in np.array([-30.0, -20, 100]) + NORMAL * k * step]
        ds.ImageOrientationPatient = [1, 0, 0, *COLUMN]
        ds.PixelSpacing, ds.SliceThickness = [pixel, pixel], step
        ds.Rows, ds.Columns = image.shape
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16; ds.HighBit, ds.PixelRepresentation = 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
        ds.PixelData = np.round(image + 1024).clip(0).astype(np.uint16).tobytes()
        for key, value in tags.items(): setattr(ds, key, value)
        ds.file_meta = FileMetaDataset(); ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        pydicom.dcmwrite(folder / f"{uid[-6:]}-{k:03d}.dcm", ds, enforce_file_format=True)
    return uid

root = Path(sys.argv[1])
def phantom(seed): return Phantom((24, 24, 24), length=1, seed=seed, n_ellipses=20, window=(-1000, 1000))[0]["x"][0].numpy()
for i in range(12):
    scanner = "ABC"[i % 3]; part = ("CHEST", "ABDOMEN")[i % 2]
    write_series(root / f"case{i:02d}" / "thin", phantom(i), 0.4, patient=f"P{i:02d}", ManufacturerModelName=f"Scanner{scanner}",
                 BodyPartExamined=part, ConvolutionKernel="Br64", KVP=120, Manufacturer="MakerX",
                 **({"ContrastBolusAgent": "agent"} if part == "CHEST" else {}))
# patient P00 also scanned on scanner C
write_series(root / "case00" / "other", phantom(100), 0.4, patient="P00", ManufacturerModelName="ScannerC", BodyPartExamined="CHEST", ConvolutionKernel="Br64", KVP=120, Manufacturer="MakerX", ContrastBolusAgent="agent")
# a series with a missing slice, and one without PatientID
write_series(root / "case99" / "gap", phantom(101), 0.4, patient="P99", skip=(5,), ManufacturerModelName="ScannerA", BodyPartExamined="CHEST", Manufacturer="MakerX")
write_series(root / "case98" / "noid", phantom(102), 0.4, patient="P98", noid=True, ManufacturerModelName="ScannerB", BodyPartExamined="CHEST", Manufacturer="MakerX")
```

See also [`pcct`](pcct.md), [configuration](../configuration.md), [troubleshooting](../troubleshooting.md), [every option](../cli-reference.md).
