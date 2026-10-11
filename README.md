# Post-treatment Glioma Segmentation

Code and frozen evaluation configuration for the cross-cohort evaluation of
post-treatment glioma MRI segmentation and regional failure detection.

## Scope

This repository contains code for:

- segmentation inference using the three-run nnU-Net ensemble;
- regional confidence scoring;
- validation-frozen failure detection;
- patient-level statistical analysis;
- generation of tables and figures.

## Data

This project uses the BraTS post-treatment glioma resources and the
MU-Glioma Post collection. The original MRI data and reference annotations are
not redistributed in this repository. Users must obtain the data directly from
the official data providers and comply with their access and reuse terms.

## Reproducibility

The repository will contain the analysis configuration, cohort manifests,
software information, and scripts required to reproduce the reported
evaluation, subject to access to the original datasets and model checkpoints.

## License

The source code is released under the MIT License. Dataset rights remain with
the original data providers.
