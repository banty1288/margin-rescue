import math


def wilson_lower_bound(passes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    p = passes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (center - margin) / denom


def wilson_upper_bound(events: int, total: int, z: float = 1.96) -> float:
    return 1.0 if total <= 0 else 1.0 - wilson_lower_bound(total - events, total, z)


def gate_status(
    passes: int,
    total: int,
    min_lower_bound: float = 0.99,
    min_samples: int = 385,
    errors: int = 0,
    unjudged: int = 0,
    judge_uncalibrated: bool = False,
) -> tuple[str, float]:
    """`total` counts distinct requests with a pass or fail verdict."""
    lb = wilson_lower_bound(passes, total)
    if errors:
        return "INCOMPLETE_ERRORS", lb
    if unjudged:
        return "UNJUDGED_OUTPUTS", lb
    if total < min_samples:
        return "SAMPLE_INSUFFICIENT", lb
    if lb < min_lower_bound:
        return "FAILED_PARITY_GATE", lb
    if judge_uncalibrated:
        return "JUDGE_NOT_CALIBRATED", lb
    return "ELIGIBLE_FOR_CANARY", lb
