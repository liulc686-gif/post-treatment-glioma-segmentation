# Analysis utilities for post-treatment glioma MRI

These Python utilities cover regional confidence scoring, reference-based segmentation metrics, validation-rule selection, weighted ranking, and risk-coverage calculations.

`confidence.py` contains confidence-score and operational-failure functions. `metrics.py` contains segmentation metrics. `reliability.py` contains validation and weighted-summary functions. Validation rule selection uses the `patient_id` values supplied in the validation rows. `test_core.py` checks selected functions with synthetic inputs. Dependencies are listed in `research_pipeline/requirements-analysis.txt`.

Install dependencies with `python -m pip install -r research_pipeline/requirements-analysis.txt`. Run the synthetic checks with `python -m unittest discover -s research_pipeline -p "test_*.py"`.

The functions operate on inputs supplied by the caller. MRI data and annotations remain with their providers. Model checkpoints are distributed as separate release assets.