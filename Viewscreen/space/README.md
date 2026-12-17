---
title: PatternEnhancer 2D demo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
license: apache-2.0
pinned: false
short_description: Undersampled MRI reconstruction on a phantom (research use only)
---

# PatternEnhancer 2D demo

A small demonstration of undersampled 2D MRI reconstruction on a synthetic phantom: choose how many k-space lines are
kept and how noisy they are, and compare the zero-filled image with a classical total-variation baseline.

Research use only. Not a medical device. The demo has no upload field, keeps nothing and handles no patient data. It runs
no trained network; the full framework (models, weights, CT and MRI, 3D, simulation, a local GUI) is PatternEnhancer.
