"""
Configuration constants and defaults for Task 4 pipeline.
"""
SEED = 42
T = 20
S0 = 1.0
Z0 = 0.04
sigma_S = 0.03
sigma_Z = 0.01

N_train = 8000
N_test = 2000

target_ess_ratio = 0.10
candidate_factors = (1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09, 1.10, 1.12, 1.15)

DP_PARAMS = {"plot": False, "verbose": False, "M1": 100}
progress_every = 2

# ============================================================
# NEW: X0 randomization config
# ============================================================
# If True, each scenario samples its own initial wealth X0
randomize_X0 = True

# Distribution choice required by your spec
X0_dist = "loguniform"

# Range in dollars
X0_min = 50_000
X0_max = 800_000
