"""Fictional rolling forecasts. Learn an ensemble calibration on an earlier block."""
from math import exp
from random import Random
from statistics import mean


def logistic(z):
    return 1 / (1 + exp(-z))


def simulate():
    rng = Random(41)
    # Each row represents one fictional match in kickoff order.
    for _ in range(240):
        level = rng.uniform(-2, 1)
        logits = [1.6 * level + rng.gauss(0, 0.7) for _ in range(3)]
        yield logits, int(rng.random() < logistic(level))


def fit(rows):
    # Learn slope and intercept on validation data only.
    a, b = 1.0, 0.0
    for _ in range(300):
        residuals = [(x, logistic(a * x + b) - y) for x, y in rows]
        a -= 0.1 * mean(x * error for x, error in residuals)
        b -= 0.1 * mean(error for _, error in residuals)
    return a, b


def demonstrate():
    raw = list(simulate())
    calibration, holdout = raw[:160], raw[160:]
    a, b = fit([(mean(x), y) for x, y in calibration])
    baseline = mean(y for _, y in calibration)
    predictors = {
        "earlier_rate": lambda x: baseline,
        "member": lambda x: logistic(x[0]),
        "ensemble": lambda x: logistic(mean(x)),
        "calibrated": lambda x: logistic(a * mean(x) + b),
    }
    return dict(
        synthetic=True,
        calibration_n=len(calibration),
        holdout_n=len(holdout),
        slope=a,
        intercept=b,
        brier={
            name: mean((predict(x) - y) ** 2 for x, y in holdout)
            for name, predict in predictors.items()
        },
    )


if __name__ == "__main__":
    import json

    print(json.dumps(demonstrate(), indent=2))
