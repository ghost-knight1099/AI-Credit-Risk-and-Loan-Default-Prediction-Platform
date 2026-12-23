import math


def risk_band(pd: float, low: float = 0.10, high: float = 0.25) -> str:
    if not math.isfinite(pd) or not 0 <= pd <= 1:
        raise ValueError("Probability must be in [0, 1]")
    if not 0 <= low < high <= 1:
        raise ValueError("Risk thresholds must be increasing probabilities")
    if pd < low:
        return "LOW"
    if pd < high:
        return "MEDIUM"
    return "HIGH"
