# cii-gru-pfdp-cdp-optimization: GRU Model

This folder contains the GRU policy model that learns from PFDP targets.

## Current Setup

Training data defaults to:

```text
..\outputs\results_direct_utility_M1_100_8000train_2000test.pkl
```

Optional CDP comparison data defaults to:

```text
..\outputs\results_practical_direct_utility_M1_100_8000train_2000test.pkl
```

Fresh GRU outputs are saved to:

```text
..\outputs\gru_pfdp_cdp_direct_utility_M1_100_8000train_2000test\
```

## Notes

- The model trains on PFDP targets.
- The code can derive `rho_path` from returns if a PFDP pickle is missing it.
- The current 500/150 PFDP pickle in `outputs` has been updated to include
  `rho_path` and `used_return_path`.
- Utility evaluation uses direct utility formulas, not the old capped lookup
  table with `y_max = 500000`.
- Training uses the original weighted MSE baseline for `rho,b,c`.
- Old bundled `out/` artifacts and old bundled data were removed from this copy.

## Run Later

Do not run until you are ready to train:

```powershell
cd "C:\Users\Rachi\Downloads\New Project Code\cii-gru-pfdp-cdp-optimization\GRU Model"
python .\run_train.py
python .\plot_metrics.py
```
