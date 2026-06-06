# cii-gru-pfdp-cdp-optimization: PFDP vs CDP Comparison

This project compares the updated PFDP and CDP outputs with one
shared realized-path evaluator.

The comparison is designed for the current 8000/2000 experiment:

```text
outputs/results_direct_utility_M1_100_8000train_2000test.pkl
outputs/results_practical_direct_utility_M1_100_8000train_2000test.pkl
```

## What It Checks

The script verifies that:

1. PFDP and CDP use the same return paths.
2. PFDP and CDP use the same starting wealth values.
3. Both policies are replayed with the same wealth transition.
4. Both policies are scored with the same direct utility evaluator.
5. CDP does not beat PFDP on the same scenarios.

The script does not compare raw stored utility fields directly. Instead, it
replays both saved policies and scores them with the same evaluator. This keeps
the comparison fair because PFDP's stored utility comes from its DP value table,
while CDP's stored utility comes from realized-path replay.

## Run

From the main project folder:

```powershell
python ".\PFDP vs CDP Comparison\compare_pfdp_vs_cdp.py" --split test
python ".\PFDP vs CDP Comparison\compare_pfdp_vs_cdp.py" --split train
```

You can also pass explicit files:

```powershell
python ".\PFDP vs CDP Comparison\compare_pfdp_vs_cdp.py" `
  --pfdp .\outputs\results_direct_utility_M1_100_8000train_2000test.pkl `
  --cdp .\outputs\results_practical_direct_utility_M1_100_8000train_2000test.pkl `
  --split test
```

## Expected Result

The important line is:

```text
Violations where CDP > PFDP beyond tolerance 1e-08: 0
```

The script also prints stored-vs-recomputed utility checks. CDP should
match almost exactly. PFDP may differ because the stored PFDP utility is the DP
value-table utility, while the comparison uses replayed policy utility.
