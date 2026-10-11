# Post-treatment glioma segmentation

Selected, data-free analysis utilities for the retrospective evaluation of
post-treatment glioma MRI segmentation and regional failure detection.

## Included

- `research_pipeline/confidence.py`: region-level confidence and failure-score utilities.
- `research_pipeline/metrics.py`: reference-relative segmentation metrics.
- `research_pipeline/reliability.py`: patient-weighted ranking and risk-coverage summaries.
- `research_pipeline/test_core.py`: synthetic-data unit tests for core functions.
- `research_pipeline/requirements-analysis.txt`: analysis dependencies.

The current release is intentionally limited to reusable analysis code. It
does not include MRI data, masks, predictions, patient manifests, model
checkpoints, training or inference scripts, server paths, logs, credentials,
or private configuration files.

## Use and data

The functions require locally obtained data and are not a turnkey reproduction
package. Obtain any datasets directly from their official providers and follow
their access and reuse terms. No patient-level data are redistributed here.

Run the synthetic tests with:

```bash
python -m unittest discover -s research_pipeline -p 'test_*.py'
```

The MIT license in this repository applies to the code. Dataset rights remain
with the original providers.
