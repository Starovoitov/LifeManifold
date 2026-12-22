"""Preregistered QD endpoints and paired inference for qd-deepseek-selector-v4."""

import math
import platform

import numpy as np
import scipy
from scipy import stats


ARMS = {
    "nas": ("D-U", "D-M", "G-U", "G-M", "R-U"),
    "binary": ("D-U", "D-M", "G-U", "G-M"),
}
CELLS = {"nas": 400, "binary": 100}
REFERENCE = {"nas": 45.0, "binary": 0.5}
CONTRASTS = {
    "deepseek_minus_mutation_uniform": ("D-U", "G-U"),
    "deepseek_minus_mutation_minimum": ("D-M", "G-M"),
    "S_D": ("D-U", "D-M"),
    "S_G": ("G-U", "G-M"),
}
STEPS = 200
INITIAL_STEPS = 20
TARGET = 20
TICK = 1e-9
TOL = 1e-9
ALPHA = 0.05
BOOTSTRAP_DRAWS = 10_000
VERSIONS = {
    "python_implementation": "CPython",
    "python": "3.12.3",
    "numpy": "2.5.5",
    "scipy": "1.18.1",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_versions():
    actual = {
        "python_implementation": platform.python_implementation(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    require(actual == VERSIONS, f"v4 requires {VERSIONS}; found {actual}")
    return actual


def _number(value):
    require(type(value) in (float, int, np.float64) and math.isfinite(value), "Expected finite numeric data")
    return float(value)


def _close(observed, expected, message):
    require(math.isclose(_number(observed), expected, rel_tol=0, abs_tol=TOL), message)


def normalized_auc(values):
    """Trapezoid over the 200 post-proposal points, in recorded order."""
    require(len(values) == STEPS, "AUC requires exactly 200 post-proposal points")
    q = [_number(value) for value in values]
    return math.fsum([0.5 * q[0], *q[1:-1], 0.5 * q[-1]]) / 199


def _replay(archive, row, phase, step, task):
    require((row.get("phase"), row.get("step"), row.get("status")) == (phase, step, "evaluated"),
            "Proposal steps are incomplete or out of order")
    cell = row.get("destination_cell")
    require(type(cell) is int and 0 <= cell < CELLS[task], "Invalid destination cell")
    fitness = _number(row.get("fitness"))
    incumbent = archive.get(cell)
    require(row.get("destination_prior_occupied") is (incumbent is not None), "Prior occupancy mismatch")
    if incumbent is None:
        require("incumbent_fitness" in row and row["incumbent_fitness"] is None,
                "Empty cell cannot have incumbent fitness")
        insertion, gain_new, gain_rep = "new_cell", fitness, 0.0
    else:
        _close(row.get("incumbent_fitness"), incumbent, "Incumbent fitness mismatch")
        if fitness > incumbent:
            insertion, gain_new, gain_rep = "replacement", 0.0, fitness - incumbent
        else:
            insertion, gain_new, gain_rep = "rejected", 0.0, 0.0
    if insertion != "rejected":
        archive[cell] = fitness
    require(row.get("insertion") == insertion, "Insertion classification mismatch")
    _close(row.get("gain_new"), gain_new, "First-occupancy gain mismatch")
    _close(row.get("gain_replacement"), gain_rep, "Within-cell gain mismatch")
    _close(row.get("qd_score"), math.fsum(archive.values()), "QD-score mismatch")
    require(type(row.get("coverage")) is int and row["coverage"] == len(archive), "Coverage mismatch")
    return gain_new, gain_rep


def reconstruct_run(initialization, search, task):
    """Check traces and compute endpoints; classify gains by pre-insertion occupancy."""
    require(task in ARMS and len(initialization) == INITIAL_STEPS and len(search) == STEPS,
            "Run must have its 20 initialization and 200 search proposals")
    archive = {}
    for step, row in enumerate(initialization, 1):
        _replay(archive, row, "initialization", step, task)
    initial_qd = math.fsum(archive.values())
    scores, coverage, new, rep = [], [], [], []
    for step, row in enumerate(search, 1):
        gain_new, gain_rep = _replay(archive, row, "search", step, task)
        weight = 1.0 if step == 1 else (200.5 - step) / 199
        new.append(weight * gain_new)
        rep.append(weight * gain_rep)
        scores.append(row["qd_score"])
        coverage.append(row["coverage"])
    auc, auc_new, auc_rep = normalized_auc(scores), math.fsum(new), math.fsum(rep)
    _close(auc, math.fsum((initial_qd, auc_new, auc_rep)), "Run-level AUC decomposition mismatch")
    return {
        "initial_qd": initial_qd, "qd_auc": auc, "new_auc": auc_new, "replacement_auc": auc_rep,
        "terminal_qd": float(scores[-1]), "occupied_auc": normalized_auc(coverage),
    }


def interaction(arms):
    """The subtraction order in the registration is part of the numeric specification."""
    return (arms["D-U"] - arms["G-U"]) - (arms["D-M"] - arms["G-M"])


def interaction_ticks(values):
    delta = np.asarray(values, dtype=np.float64)
    require(delta.ndim == 1 and np.isfinite(delta).all(), "Expected a finite interaction vector")
    with np.errstate(over="ignore"):
        rounded = np.rint(delta / TICK)
    require(np.all(np.abs(rounded) < float(2**63)), "Interaction ticks outside supported range")
    return rounded.astype(np.int64)


def _rank_diagnostics(ticks):
    absolute, counts = np.unique(np.abs(ticks[ticks != 0]), return_counts=True)
    tied = counts > 1
    return {
        "sign_counts": {
            "positive": int(np.count_nonzero(ticks > 0)),
            "negative": int(np.count_nonzero(ticks < 0)),
            "zero": int(np.count_nonzero(ticks == 0)),
        },
        "tied_nonzero_absolute_rank_groups": int(np.count_nonzero(tied)),
        "observations_in_tied_nonzero_absolute_rank_groups": int(counts[tied].sum()),
        "tied_nonzero_absolute_tick_multiplicities": [
            {"absolute_tick": int(tick), "count": int(count)}
            for tick, count in zip(absolute[tied], counts[tied], strict=True)
        ],
    }


def signed_rank(ticks):
    """Call the pinned SciPy auto method; infer its resolved branch from the same rules."""
    require(len(ticks) == TARGET, "Confirmatory signed-rank test requires 20 complete matched sets")
    if not np.any(ticks):
        return {"status": "all_zero_p_assigned", "resolved_method": "not_run_all_zero",
                "statistic": None, "raw_p": 1.0}
    # In 1.18.1, n=20 resolves to asymptotic when zeros or ties exist; otherwise exact.
    # Never substitute our own branching for SciPy's actual method="auto" execution.
    has_ties = len(np.unique(np.abs(ticks))) != len(ticks)
    method = "asymptotic" if np.any(ticks == 0) or has_ties else "exact"
    result = stats.wilcoxon(ticks, zero_method="wilcox", correction=False,
                            alternative="two-sided", method="auto")
    return {"status": "run", "resolved_method": method,
            "statistic": _number(result.statistic), "raw_p": _number(result.pvalue)}


def holm_adjust(p_values):
    ranked = sorted(p_values, key=p_values.__getitem__)
    adjusted = {}
    previous = 0.0
    for index, name in enumerate(ranked):
        p = _number(p_values[name])
        require(0 <= p <= 1, "Invalid family p-value")
        previous = min(1.0, max(previous, (len(ranked) - index) * p))
        adjusted[name] = previous
    return adjusted


def _summary(values, indices):
    result = {
        "n": len(values),
        "mean": float(values.mean()) if len(values) else None,
        "median": float(np.median(values)) if len(values) else None,
        "mean_ci95": None,
    }
    if indices is not None:
        means = values[indices].mean(axis=1)
        result["mean_ci95"] = np.quantile(means, [0.025, 0.975], method="linear").tolist()
    return result


def _task_report(task, sets):
    require(all(type(seed) is int for seed in sets) and len(sets) <= TARGET, "Invalid matched-set index")
    seeds = sorted(sets)
    require(all(set(sets[seed]) == set(ARMS[task]) for seed in seeds), "Partial or extra arms in a matched set")
    keys = ("initial_qd", "qd_auc", "new_auc", "replacement_auc", "terminal_qd", "occupied_auc")
    values = {
        key: {arm: np.array([_number(sets[seed][arm][key]) for seed in seeds], dtype=np.float64)
              for arm in ARMS[task]}
        for key in keys
    }
    initial, auc, new, rep = (values[key] for key in keys[:4])
    require(all(np.array_equal(initial["D-U"], initial[arm]) for arm in ARMS[task]),
            "Run-level starting QD-score is not matched")
    for arm in ARMS[task]:
        require(np.allclose(auc[arm], initial[arm] + new[arm] + rep[arm], rtol=0, atol=TOL),
                "Invalid run-level decomposition")
    contrast_defs = dict(CONTRASTS)
    if task == "nas":
        contrast_defs["deepseek_minus_random_uniform"] = ("D-U", "R-U")
    contrasts = {name: auc[left] - auc[right] for name, (left, right) in contrast_defs.items()}
    delta = interaction(auc)
    require(np.allclose(delta, contrasts["S_D"] - contrasts["S_G"], rtol=0, atol=TOL),
            "Operator-specific contrasts do not reconstruct the interaction")
    components = {"new_cell": interaction(new), "replacement": interaction(rep)}
    require(np.allclose(delta, components["new_cell"] + components["replacement"], rtol=0, atol=TOL),
            "Seed-level interaction decomposition mismatch")
    ticks = interaction_ticks(delta)
    indices = (np.random.default_rng(0).integers(0, len(seeds), size=(BOOTSTRAP_DRAWS, len(seeds)))
               if len(seeds) >= 2 else None)
    descriptive = _summary(delta, indices)
    reference = REFERENCE[task]
    ci = descriptive["mean_ci95"]
    test = (signed_rank(ticks) if len(seeds) == TARGET else
            {"status": "not_run_incomplete", "resolved_method": None, "statistic": None, "raw_p": None})
    return {
        "complete_seeds": seeds,
        "arm_summaries": {
            arm: {key: _summary(values[key][arm], indices) for key in keys if key != "initial_qd"}
            for arm in ARMS[task]
        },
        "interaction": {
            **descriptive, **_rank_diagnostics(ticks),
            "reference_magnitude": reference,
            "mean_in_reference_units": None if descriptive["mean"] is None else descriptive["mean"] / reference,
            "mean_ci95_in_reference_units": None if ci is None else [x / reference for x in ci],
            "test": test,
        },
        "secondary_contrasts": {name: _summary(vector, indices) for name, vector in contrasts.items()},
        "interaction_components": {name: _summary(vector, indices) for name, vector in components.items()},
        "seed_results": [
            {"seed": seed, "arms": sets[seed], "interaction": float(delta[i]), "interaction_ticks": int(ticks[i]),
             "secondary_contrasts": {name: float(vector[i]) for name, vector in contrasts.items()},
             "interaction_components": {name: float(vector[i]) for name, vector in components.items()}}
            for i, seed in enumerate(seeds)
        ],
    }


def analyze_tasks(runs_by_task):
    """Use one common bootstrap index matrix per task and one two-task Holm family."""
    versions = check_versions()
    require(set(runs_by_task) == set(ARMS), "Both registered tasks must be represented")
    tasks = {task: _task_report(task, runs_by_task[task]) for task in ARMS}
    family = {task: report["interaction"]["test"]["raw_p"] for task, report in tasks.items()}
    inputs = {task: p if p is not None else 1.0 for task, p in family.items()}
    adjusted = holm_adjust(inputs)
    for task, report in tasks.items():
        test = report["interaction"]["test"]
        tested = family[task] is not None
        test.update(holm_input_p=inputs[task], holm_adjusted_p=adjusted[task] if tested else None,
                    reject=adjusted[task] <= ALPHA if tested else None)
    return {
        "protocol": "qd-deepseek-selector-v4", "versions": versions, "tasks": tasks,
        "confirmatory_family": {"method": "Holm", "alpha": ALPHA, "members": list(ARMS)},
        "bootstrap": {"scope": "descriptive", "method": "paired_seed_percentile",
                      "resamples": BOOTSTRAP_DRAWS, "rng_seed": 0, "quantile_method": "linear"},
        "interpretation": {
            "interaction": "(D-U − G-U) − (D-M − G-M); positive favors uniform for the relative comparison",
            "test_null": "Seed-level interaction distribution is symmetric about zero, not zero mean",
            "test_ticks_auc": TICK,
            "non_rejection": "Inconclusive; not evidence of equivalence or invariant ranking",
            "between_task": "Different rejection decisions do not test a between-task difference",
            "between_study": "Earlier GPT-4o mini study is descriptive context, outside this Holm family",
            "decomposition": "Arithmetic contributions to AUC, not causal mediation",
        },
    }
