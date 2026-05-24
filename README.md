# ReFAR / DARMiXer Time-Series Code

Code-only repository for ReFAR and DARMiXer time-series forecasting experiments.

This repository intentionally excludes paper drafts, submission packages, raw datasets, logs, model checkpoints, generated outputs, figures, virtual environments, and local shell launchers with machine-specific paths.

## Contents

- `scripts/run_darmixer_experiment.py` - DARMiXer experiment implementation.
- `scripts/run_refar_same_backbone_experiment.py` - ReFAR same-backbone experiment implementation.
- `scripts/run_pems08_component_ablation.py` and `scripts/run_pems08_table3_ablation.py` - ablation runners.
- `scripts/run_refar_foundation_chronos.py` and `scripts/run_refar_foundation_lagllama.py` - foundation-model runners.
- `scripts/regenerate_refar_*.py` - output and figure regeneration utilities.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Notes

Datasets are not bundled. Put datasets under `data/` or adapt script arguments to your local dataset location.

No license is provided yet.
