from dataclasses import dataclass


@dataclass
class EvalParams:
    r: float = 0.02
    delta: float = 0.5
    epsilon: float = 0.9
    gamma: float = 0.02
    v: float = 0.005
    K_base_legacy: float = 40_000
    risk_multiplier: float = 2.0
    A: float = 0.001
    B: float = 0.09
    y_min: float = 1e-12
    violation_tol: float = 1e-8
