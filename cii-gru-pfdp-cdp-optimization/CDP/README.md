# cii-gru-pfdp-cdp-optimization: CDP

This project generates a corrected CDP pickle from the same train/test
scenarios used by the PFDP pickle.

The PFDP pickle is used only as a scenario container:

- train/test split sizes
- return paths for evaluation
- initial wealth values
- weights, if available
- model/header parameters, if available

PFDP controls, strategy paths, and value-table decisions are not used as
CDP decisions.

## Folder Layout

```text
practical_dp_project/
  data/
    scenario_dp_results.pkl
  outputs/
    scenario_practical_dp_results.pkl
  plots/
  src/
    generate_cdp.py
    cdp_solver.py
    utility.py
    validation.py
  README.md
```

## Input

Place the PFDP pickle here:

```text
data/scenario_dp_results.pkl
```

Expected scenario shapes are:

- train returns: `(8000, 20)`
- test returns: `(2000, 20)`

## Information Rule

At decision time `t`, CDP receives only:

- current wealth `X_t`
- model state/history available through `t-1`

It does not use:

- `returns[t]`
- `returns[t+1:]`
- future model states
- PFDP controls

After solving the flat-future subproblem at time `t`, CDP stores only
the first decision `(rho_t, b_t, c_t)`. The realized `returns[t]` is applied only
after that decision is chosen, to update wealth to `X_{t+1}`.

## Model State

The DP implementation available in this project accepts a return path as its
exogenous model path. No separate `S_t` or `Z_t` transition/return converter is
present in the codebase, so the operative state is `returns`.

If the source pickle contains `S_path`, `S`, `Z_path`, or `Z`, generation stops
with an explicit error rather than silently using last return as a substitute.
Add the original model transition from that state to returns before generating
CDP.

## Run

```bash
python src/generate_cdp.py
```

This writes:

```text
outputs/scenario_practical_dp_results.pkl
```

If your original evaluation intentionally starts from `X_path[:, 1]`, run:

```bash
python src/generate_cdp.py --start-index 1
```

The default is `--start-index 0`, which matches the current project code and the
standard model convention.

## Output Schema

The output pickle keeps the same top-level train/test schema:

```python
{
    "header": {...},
    "train": {
        "returns": ...,
        "X_path": ...,
        "rho_path": ...,
        "b_path": ...,
        "c_path": ...,
        "weights": ...,
        "utility": ...,
    },
    "test": {
        "returns": ...,
        "X_path": ...,
        "rho_path": ...,
        "b_path": ...,
        "c_path": ...,
        "weights": ...,
        "utility": ...,
    },
}
```

Extra diagnostic fields such as `forecast_state_path`, `utility_path`,
`used_return_path`, and `no_future_information_used` are included to make audits
easier.

## Validation And Diagnostics

Generation prints:

- train/test return shapes
- CDP `X_path` shapes
- max return differences between PFDP and CDP
- max starting wealth differences
- whether future returns were used during decision-making
- PFDP vs CDP utility summary on the test split

Diagnostic plots are written to `plots/`:

- `test_utility_scatter.png`
- `test_utility_gap_hist.png`
- `test_utility_ratio_hist.png`
- average strategy paths for `rho`, `b`, and `c`

PFDP is the full-information benchmark. CDP has less information, so
if CDP beats PFDP in most scenarios the validation code prints a
warning and reports which check failed.
