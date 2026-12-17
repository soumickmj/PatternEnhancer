# Intended use

**Research use only. Not a medical device.**

## Statement

This software is for research on image reconstruction and super-resolution in MRI and CT. It is for people who develop and compare
methods, and for groups that want to test a method on their own research data.

It has no regulatory clearance of any kind (no CE mark, no FDA clearance). Its outputs must not be used for diagnosis, treatment
planning, screening or any other clinical decision. Do not use it on a scanner console or in a clinical workflow.

Every command prints or records this restriction: `patternenhancer --help` starts with it, and `infer` writes `"use": "research use
only"` next to each output.

## What this means in practice

- A reconstruction or super-resolved image can contain structure that was not in the patient. A network fills gaps with what
  looked plausible in its training data. Small lesions, stents, implants and other rare features are at risk. Read
  [known limitations](limitations.md).
- A good SSIM on a test set is not evidence of clinical safety. SSIM and PSNR do not measure whether a reader reaches the same
  conclusion. A reader study on the task is needed for that, and it is outside this project.
- Weights were trained on simulated degradations of public research data (see the [data cards](data/index.md)). Real undersampled
  scans differ from the simulation.
- You are responsible for the terms of the data you use and of the data that a weight was trained on.
- Patient data: process them only where you are allowed to. The software has no telemetry and makes no network call except to
  fetch weights, which `HF_HUB_OFFLINE=1` switches off. See also the
  [patient data note](patient-data.md).

## If clinical use is ever intended

It would need, at least, a defined intended purpose, a quality management system, a clinical evaluation, a risk analysis and
the approval route of the country concerned. None of that exists here. The [patient data note](patient-data.md) is a
technical description, not a technical file.
