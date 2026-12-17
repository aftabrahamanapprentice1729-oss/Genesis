"""Matched query, pair and capability summaries for NOESIS."""

from collections import defaultdict
from statistics import mean

from src.cognition.reliability import binary_metrics
from sensors import ARCHITECTURES


def average(values):
    items = [item for item in values if item is not None]
    return mean(items) if items else None


def groups(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def summarize(rows):
    fields = ("stage", "method", "variant", "policy", "condition", "composition", "delay", "depth", "fit_transitions")
    expanded = []
    for row in rows:
        expanded.extend((row, {**row, "composition": "all", "delay": 0, "depth": 0}))
        if row["stage"] == "memory":
            expanded.append({**row, "composition": "by-delay", "depth": 0})
        if row["composition"].startswith("unseen-"):
            expanded.append({**row, "composition": "unseen", "delay": 0, "depth": 0})
    for group, records in sorted(groups(expanded, fields).items()):
        paired = [r for r in records if r["query_type"] in ("memory", "switch")]
        pairs = [pair for pair in groups(paired, ("world_seed", "group_id")).values() if len(pair) == 2]
        predicted = [r for r in records if r["calibrated_goal_score"] is not None]
        yield {
            **dict(zip(fields, group)), "queries": len(records), "successes": sum(r["actual_success"] for r in records),
            "pairs": len(pairs), "both_successful": sum(all(r["actual_success"] for r in pair) for pair in pairs),
            "opposite_first_action_success_pairs": sum(all(r["actual_success"] for r in pair)
                and pair[0]["actions"][0] != pair[1]["actions"][0] for pair in pairs),
            "brain_individuals": len({r["checkpoint_sha256"] for r in records if r["checkpoint_sha256"]}),
            "task_splits": len({r["world_seed"] for r in records}),
            **{key: average([r.get(key) for r in records]) for key in (
                "actual_success", "memory_correct", "object_correct", "predicted_success", "disagreement",
                "step_accuracy", "selected_goal_score", "uncertainty", "candidates", "planning_calls",
                "feedback_observations", "observed_events", "encode_seconds", "search_seconds", "feedback_seconds",
                "decoder_fit_seconds", "transition_fit_seconds", "recall_parameters", "object_parameters",
                "candidate_width", "transition_parameters", "transition_matrix_bytes", "recovery",
                "recovery_beyond_open_prefix",
            )},
            **{f"calibrated_selected_{key}": value for key, value in
               (binary_metrics([r["calibrated_goal_score"] for r in predicted],
                               [r["actual_success"] for r in predicted]) if predicted else {}).items()},
        }


def comparisons(rows):
    for (seed, scenario, stage), queries in groups(rows, ("world_seed", "scenario_id", "stage")).items():
        index = {(r["method"], r["variant"], r["policy"], r["condition"], r["fit_transitions"]): r for r in queries}
        for row in queries:
            name, variant, policy, condition, budget = (row[k] for k in
                                                      ("method", "variant", "policy", "condition", "fit_transitions"))
            candidates = []
            if variant != "full" and stage != "dream":
                candidates.append((name, "full", policy, condition, budget))
            if stage == "dream" and variant != "no_offline":
                candidates.append((name, "no_offline", "open", "clean", 24))
                if variant == "generated":
                    candidates.extend((name, other, "open", "clean", budget)
                                      for other in ("real_replay", "additional_real", "shuffled_replay"))
            if condition != "clean":
                candidates.append((name, variant, policy, "clean", budget))
            if policy == "receding":
                candidates.append((name, variant, "open", condition, budget))
            if policy == "open" and variant == "full" and name in ARCHITECTURES:
                candidates.extend(((other, "full", "open", condition,
                                    0 if other in ("random", "oracle") else budget)
                                   for other in ("history", "current", "reservoir", "relational", "random", "oracle")))
                candidates.append((name, "full", "greedy", condition, budget))
            for key in candidates:
                ref = index.get(key)
                if ref is None:
                    continue
                yield {
                    "world_seed": seed, "scenario_id": scenario, "group_id": row["group_id"], "stage": stage,
                    **{k: row[k] for k in ("method", "variant", "policy", "condition", "fit_transitions",
                                            "composition", "delay", "depth")},
                    **{f"baseline_{key}": ref[key] for key in
                       ("method", "variant", "policy", "condition", "fit_transitions")},
                    "success": row["actual_success"], "baseline_success": ref["actual_success"],
                    **{f"delta_{field}": row[field] - ref[field] if row[field] is not None and ref[field] is not None
                       else None for field in ("actual_success", "memory_correct", "object_correct", "disagreement",
                                               "step_accuracy", "search_seconds", "candidates")},
                }


def inference_comparisons(rows):
    for (seed, scenario, probe), items in groups(rows, ("world_seed", "scenario_id", "probe")).items():
        index = {r["method"]: r for r in items}
        for method in ARCHITECTURES:
            row = index.get(method)
            if row is None:
                continue
            for control in ("history", "current", "reservoir", "relational", "oracle"):
                reference = index.get(control)
                if reference is None:
                    continue
                yield {
                    "world_seed": seed, "scenario_id": scenario, "stage": "inference", "probe": probe,
                    "method": method, "baseline_method": control, "group_id": row["group_id"],
                    "composition": row["composition"], "depth": row["depth"],
                    "direct_retrieval": row["direct_retrieval"],
                    "endpoint_correct": row["endpoint_correct"],
                    "baseline_endpoint_correct": reference["endpoint_correct"],
                    "delta_endpoint_correct": row["endpoint_correct"] - reference["endpoint_correct"],
                    "delta_step_accuracy": row["step_accuracy"] - reference["step_accuracy"],
                }


def criterion_results(rows, inference, config):
    targets = config["milestones"]

    def metric(name, stage, field, variant="full", condition="clean", policy="open", unseen=False, kind=None):
        selected = [r for r in rows if r["method"] == name and r["stage"] == stage and r["variant"] == variant
                    and r["condition"] == condition and r["policy"] == policy
                    and (not unseen or r["composition"].startswith("unseen-"))
                    and (kind is None or r["query_type"] == kind)]
        if field == "pair":
            pairs = [p for p in groups(selected, ("world_seed", "group_id")).values() if len(p) == 2]
            return average([all(r["actual_success"] for r in pair) for pair in pairs])
        return average([r[field] for r in selected])

    def difference(a, b):
        return a-b if a is not None and b is not None else None

    result = {}
    for method in ARCHITECTURES:
        recall = metric(method, "memory", "memory_correct")
        success = metric(method, "memory", "actual_success")
        unseen = metric(method, "composition", "actual_success", unseen=True)
        familiar = average([r["actual_success"] for r in rows if r["method"] == method and r["stage"] == "composition"
                            and r["policy"] == "open" and r["composition"] == "familiar"])
        inference_accuracy = average([r["endpoint_correct"] for r in inference if r["method"] == method
                                      and r["composition"].startswith("unseen-") and not r["direct_retrieval"]])
        values = {
            "recall_min": (recall, "min"),
            "minimum_recall_gain_over_reset_and_shuffled": (
                average([]) if recall is None else min(
                    [difference(recall, metric(method, "memory", "memory_correct", v))
                     for v in ("reset", "shuffled") if metric(method, "memory", "memory_correct", v) is not None],
                    default=None), "min"),
            "minimum_memory_success_gain_over_reset_and_shuffled": (
                min([difference(success, metric(method, "memory", "actual_success", v))
                     for v in ("reset", "shuffled") if success is not None and
                     metric(method, "memory", "actual_success", v) is not None], default=None), "min"),
            "inference_unseen_min": (inference_accuracy, "min"),
            "unseen_success_min": (unseen, "min"),
            "generalization_gap_max": (difference(familiar, unseen), "max"),
            "planning_greedy_margin": (difference(unseen, metric(method, "composition", "actual_success",
                                                               policy="greedy", unseen=True)), "min"),
            "switch_pair_min": (metric(method, "planning", "pair", kind="switch"), "min"),
            "robustness_drop_max": (difference(metric(method, "robustness", "actual_success"),
                                               metric(method, "robustness", "actual_success", condition="corrupted")), "max"),
            "association_corruption_margin": (difference(metric(method, "robustness", "actual_success",
                                                                 condition="corrupted"),
                                                         metric(method, "robustness", "actual_success",
                                                                "association_off", "corrupted")), "min"),
            "dream_gain_vs_real_replay": (difference(metric(method, "dream", "actual_success", "generated"),
                                                    metric(method, "dream", "actual_success", "real_replay")), "min"),
            "dream_gain_vs_shuffled_replay": (difference(metric(method, "dream", "actual_success", "generated"),
                                                        metric(method, "dream", "actual_success", "shuffled_replay")), "min"),
        }
        result[method] = {}
        for key, (value, direction) in values.items():
            target_key = "dream_margin" if key.startswith("dream_gain") else "history_margin" if key.startswith("minimum_") else key
            target = targets[target_key]
            result[method][key] = {"value": value, "threshold": target,
                                   "met": None if value is None else
                                   (value >= target if direction == "min" else value <= target)}
    return result
