from __future__ import annotations

from pathlib import Path

import numpy as np

from utility import realized_path_utility


def _source_starting_wealth(split: dict, *, start_index: int):
    if start_index == 0 and "X0" in split:
        x0 = np.asarray(split["X0"], dtype=float).ravel()
        if x0.shape[0] == np.asarray(split["returns"]).shape[0]:
            return x0
    return np.asarray(split["X_path"], dtype=float)[:, start_index]


def validate_cdp_pickle(pfdp: dict, cdp: dict, *, start_index: int = 0):
    for split_name in ("train", "test"):
        if split_name not in pfdp or split_name not in cdp:
            continue
        g = pfdp[split_name]
        p = cdp[split_name]
        g_returns = np.asarray(g["returns"], dtype=float)
        p_returns = np.asarray(p["returns"], dtype=float)
        g_x0 = _source_starting_wealth(g, start_index=start_index)
        p_x0 = np.asarray(p["X_path"], dtype=float)[:, 0]

        print(f"{split_name} returns shape:", tuple(p_returns.shape))
        print(f"CDP {split_name} X_path shape:", tuple(np.asarray(p["X_path"]).shape))
        print(
            f"max abs {split_name} returns diff:",
            float(np.nanmax(np.abs(g_returns - p_returns))),
        )
        print(
            f"max abs {split_name} starting wealth diff:",
            float(np.nanmax(np.abs(g_x0 - p_x0))),
        )
        print(
            f"{split_name} CDP used future returns during decision-making:",
            not bool(p.get("no_future_information_used", False)),
        )

    same_train = "train" in pfdp and "train" in cdp and np.allclose(pfdp["train"]["returns"], cdp["train"]["returns"])
    same_test = "test" in pfdp and "test" in cdp and np.allclose(pfdp["test"]["returns"], cdp["test"]["returns"])
    same_x0 = True
    for split_name in ("train", "test"):
        if split_name in pfdp and split_name in cdp:
            same_x0 = same_x0 and np.allclose(
                _source_starting_wealth(pfdp[split_name], start_index=start_index),
                np.asarray(cdp[split_name]["X_path"], dtype=float)[:, 0],
            )

    print("same returns:", bool(same_train and same_test))
    print("same starting wealth:", bool(same_x0))


def _realized_utility_from_controls(split: dict, params: dict, *, start_index: int):
    required = ("returns", "rho_path", "b_path", "c_path")
    if not all(key in split for key in required):
        return None

    returns = np.asarray(split["returns"], dtype=float)
    rho = np.asarray(split["rho_path"], dtype=float)
    b = np.asarray(split["b_path"], dtype=float)
    c = np.asarray(split["c_path"], dtype=float)
    x0 = _source_starting_wealth(split, start_index=start_index)

    if not (returns.shape == rho.shape == b.shape == c.shape):
        return None

    utilities = np.full(returns.shape[0], np.nan, dtype=float)
    for i in range(returns.shape[0]):
        utilities[i] = realized_path_utility(returns[i], x0[i], rho[i], b[i], c[i], params)["utility"]
    return utilities


def compare_pfdp_cdp(
    pfdp: dict,
    cdp: dict,
    *,
    split: str = "test",
    plots_dir: Path | str = "plots",
    start_index: int = 0,
):
    if split not in pfdp or split not in cdp:
        print(f"Skipping diagnostic comparison; split not found: {split}")
        return
    g = pfdp[split]
    p = cdp[split]
    if "utility" not in p:
        print("Skipping diagnostic comparison; CDP utility missing.")
        return

    params = {}
    for key in ("dp_params_base", "dp_params", "params"):
        if isinstance(pfdp.get("header", {}).get(key), dict):
            params.update(pfdp["header"][key])

    recomputed_gold_u = _realized_utility_from_controls(g, params, start_index=start_index)
    if recomputed_gold_u is not None:
        gold_u = recomputed_gold_u
        print("PFDP utility source: recomputed realized-path utility")
    else:
        if "utility" not in g:
            print("Skipping diagnostic comparison; PFDP utility and controls missing.")
            return
        gold_u = np.asarray(g["utility"], dtype=float).ravel()
        print("PFDP utility source: stored utility field")

    practical_u = np.asarray(p["utility"], dtype=float).ravel()
    mask = np.isfinite(gold_u) & np.isfinite(practical_u)
    if not np.any(mask):
        print("Skipping diagnostic comparison; no finite utility pairs.")
        return

    gold_u = gold_u[mask]
    practical_u = practical_u[mask]
    gap = gold_u - practical_u
    ratio = practical_u / np.where(gold_u == 0.0, np.nan, gold_u)
    above = practical_u > gold_u

    print("mean PFDP utility:", float(np.nanmean(gold_u)))
    print("mean CDP utility:", float(np.nanmean(practical_u)))
    print("CDP above PFDP count:", int(np.sum(above)))
    print("CDP above PFDP pct:", float(100.0 * np.mean(above)))
    print("mean gap PFDP minus CDP:", float(np.nanmean(gap)))
    print("median gap PFDP minus CDP:", float(np.nanmedian(gap)))

    if np.mean(above) > 0.5:
        failed = []
        if not np.allclose(g["returns"], p["returns"]):
            failed.append("returns mismatch")
        if not bool(p.get("no_future_information_used", False)):
            failed.append("future-information audit")
        if not failed:
            failed.append("no validation failure identified; inspect utility comparability")
        print("WARNING: CDP beats PFDP in most scenarios:", ", ".join(failed))

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"Skipping plots; matplotlib unavailable: {e!r}")
        return

    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    lo = float(np.nanmin([np.nanmin(gold_u), np.nanmin(practical_u)]))
    hi = float(np.nanmax([np.nanmax(gold_u), np.nanmax(practical_u)]))

    plt.figure(figsize=(6, 6))
    plt.scatter(gold_u, practical_u, s=8, alpha=0.35)
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("PFDP utility")
    plt.ylabel("CDP utility")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{split}_utility_scatter.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(gap, bins=60)
    plt.xlabel("PFDP utility minus CDP utility")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{split}_utility_gap_hist.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(ratio[np.isfinite(ratio)], bins=60)
    plt.xlabel("CDP utility / PFDP utility")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{split}_utility_ratio_hist.png", dpi=160)
    plt.close()

    for field in ("rho_path", "b_path", "c_path"):
        if field not in g or field not in p:
            continue
        gold_avg = np.nanmean(np.asarray(g[field], dtype=float), axis=0)
        practical_avg = np.nanmean(np.asarray(p[field], dtype=float), axis=0)
        plt.figure(figsize=(7, 4))
        plt.plot(gold_avg, label="PFDP")
        plt.plot(practical_avg, label="CDP")
        plt.xlabel("t")
        plt.ylabel(field)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / f"{split}_average_{field}.png", dpi=160)
        plt.close()
