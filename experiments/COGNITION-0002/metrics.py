"""Outcome records and matched comparisons for the planning benchmark."""

from collections import defaultdict
from statistics import mean

METRICS = (
    "actual_success", "predicted_success", "predicted_goal_score", "prediction_discrepancy",
    "score_absolute_error", "selected_step_accuracy", "probe_step_accuracy",
    "probe_terminal_accuracy", "recall_accuracy", "plan_length", "candidate_count", "search_seconds",
)


def accuracy(predicted, actual):
    if not predicted:
        return None
    return mean(a == b for a, b in zip(predicted, actual, strict=True))


def outcome(goal, selected, actual, probe, actual_probe):
    predicted = tuple(item.symbol for item in selected.predictions)
    probe_symbols = tuple(item.symbol for item in probe.predictions) if probe else ()
    success = actual[-1] == goal
    predicted_success = predicted[-1] == goal if predicted else None
    score = selected.score(goal)
    return {
        "actual_success": success,
        "predicted_terminal": predicted[-1] if predicted else None,
        "predicted_success": predicted_success,
        "predicted_goal_score": score,
        "prediction_discrepancy": predicted_success != success if predicted else None,
        "score_absolute_error": abs(score - success) if score is not None else None,
        "selected_step_accuracy": accuracy(predicted, actual),
        "probe_step_accuracy": accuracy(probe_symbols, actual_probe),
        "probe_terminal_accuracy": probe_symbols[-1] == actual_probe[-1] if probe_symbols else None,
        "predicted_symbols": predicted,
        "probe_predicted_symbols": probe_symbols,
    }


def avg(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        for condition in ("all", row["condition"]):
            groups[row["method"], condition, row["horizon"]].append(row)
    output = []
    for (method, condition, horizon), items in sorted(groups.items()):
        reachable = [item for item in items if item["reachable"]]
        output.append({
            "method": method, "condition": condition, "horizon": horizon, "queries": len(items),
            "reachable": len(reachable), "unreachable": len(items) - len(reachable),
            "reachable_successes": sum(item["actual_success"] for item in reachable),
            "reachable_failures": sum(not item["actual_success"] for item in reachable),
            "reachable_success_rate": avg([item["actual_success"] for item in reachable]),
            "task_seeds": len({item["task_seed"] for item in items}),
            "brain_individuals": len({item["checkpoint_sha256"] for item in items if item["checkpoint_sha256"]}),
            **{name: avg([item[name] for item in items]) for name in METRICS},
        })
    return output


def comparisons(rows, baselines):
    """One row per ordered, matched pair, with reachability retained."""
    by_query = defaultdict(dict)
    for row in rows:
        by_query[row["scenario_id"], row["horizon"]][row["method"]] = row
    output = []
    for methods in by_query.values():
        for method, controls in baselines.items():
            if method not in methods:
                continue
            candidate = methods[method]
            for control in controls:
                if control not in methods:
                    continue
                baseline = methods[control]
                output.append({
                    **{key: candidate[key] for key in
                       ("task_seed", "scenario_id", "condition", "horizon", "reachable")},
                    "method": method, "baseline": control,
                    "method_success": candidate["actual_success"],
                    "baseline_success": baseline["actual_success"],
                    **{f"delta_{name}": candidate[name] - baseline[name]
                       if candidate[name] is not None and baseline[name] is not None else None
                       for name in METRICS},
                })
    return output


def pair_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["condition"] in ("temporal", "switch"):
            groups[row["method"], row["scenario_group"], row["horizon"]].append(row)
    return [{
        "method": method, "group": group, "condition": items[0]["condition"],
        "task_seed": items[0]["task_seed"], "horizon": horizon,
        "both_reachable": all(item["reachable"] for item in items),
        "both_successful": all(item["actual_success"] for item in items),
        "different_first_actions": items[0]["actions"][0] != items[1]["actions"][0],
        "identical_initial_neural_state": items[0]["initial_stream_digest"] == items[1]["initial_stream_digest"]
        if items[0]["condition"] == "switch" and items[0]["initial_stream_digest"] else None,
        "identical_fitted_model": items[0]["fitted_digest"] == items[1]["fitted_digest"]
        if items[0]["fitted_digest"] else None,
    } for (method, group, horizon), items in sorted(groups.items()) if len(items) == 2]
