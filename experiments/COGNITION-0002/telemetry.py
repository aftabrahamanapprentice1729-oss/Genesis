"""Read-only telemetry adapters for the original LOGOS observation path."""

from contextlib import ExitStack
from dataclasses import asdict
from unittest.mock import patch

import numpy as np

from src.cognition.logos import state_digest

SCHEMA = "genesis.cognition.planning/1"


def measurement(value=None, reason=None):
    return {"status": "available", "value": value} if reason is None else {
        "status": "unavailable", "reason": reason,
    }


def phase_amplitude(z):
    return {"phase_radians": np.angle(z).ravel().tolist(),
            "amplitude": np.abs(z).ravel().tolist()}


def observe(engine, observations):
    """Capture genuine endpoint states and native ADAM spike events if stepped."""
    events = []
    b = engine.stream.b
    standalone = engine.name == "TRINITY"
    network = b if standalone else b.brain
    adam = None if standalone else b.trial.adam.agent.brain

    for symbol in observations:
        spikes = []
        ticks = 0
        associative = {}

        def record_spikes(*args, **kwargs):
            nonlocal ticks
            result = original_step(*args, **kwargs)
            ticks += 1
            spikes.extend({"tick": ticks, "unit": int(unit)}
                          for unit in np.flatnonzero(result[1]))
            return result

        def record_trinity(*args, **kwargs):
            result = original_observe(*args, **kwargs)
            associative.update(forwarded=result["forwarded"].tolist(), accepted=result["accepted"])
            return result

        def record_parallel(*args, **kwargs):
            result = original_retrieve(*args, **kwargs)
            associative["forwarded"] = result.tolist()
            return result

        memory_hits = getattr(b, "memory_hits", None)
        with ExitStack() as hooks:
            if adam is not None:
                original_step = adam.network.step
                hooks.enter_context(patch.object(adam.network, "step", record_spikes))
            if standalone:
                original_observe = b.observe
                hooks.enter_context(patch.object(b, "observe", record_trinity))
            elif engine.name == "AEON":
                original_retrieve = b.retrieve
                hooks.enter_context(patch.object(b, "retrieve", record_parallel))
            observation = engine.observe(symbol)
        if not standalone:
            associative.update(cue=b.encoded.tolist(), accepted=bool(b.memory_hits > memory_hits))
            if engine.name == "AEON-S2-K1":
                associative["forwarded"] = b.forwarded.tolist()
        associative["ungated_reconstruction"] = measurement(
            reason="The architecture returns the forwarded code; the pre-gate candidate was not recorded.")
        if standalone:
            associative["cue"] = measurement(reason="The standalone observer does not return its pre-gate cue.")
        c = network.chronos.x
        events.append({
            "event": engine.stream.n, "symbol": symbol, "neural": observation["neural"],
            "oscillators": {
                "chronos": measurement(phase_amplitude(c[:, 0] + 1j * c[:, 1])),
                "equinox": measurement(phase_amplitude(network.equinox.brain.z)),
            },
            "association": measurement(associative),
            "spikes": measurement({
                "component": "ADAM feature pathway", "dt_ms": adam.dt, "ticks": ticks,
                "units": adam.n_core, "events": spikes,
            }) if ticks else measurement(reason="No spiking component stepped on this sensory path."),
            "recall_lag2_scores": measurement(engine.recall()) if engine.stream.n >= 3 else
            measurement(reason="LOGOS readout requires three observations."),
        })
    return events


def trace_result(row, search, probe, engine, scenario):
    prefix, actual = (), ()
    frozen = None
    if engine is not None:
        engine.reset()
        prefix = observe(engine, scenario.history)
        initial_digest = state_digest(engine.stream.b)
        actual = observe(engine, row["actual_symbols"])
        frozen = initial_digest == row["initial_stream_digest"]
        if not frozen:
            raise RuntimeError("Trace replay changed the initial neural state")
    return {
        "method": row["method"],
        "architecture": row["architecture"],
        "checkpoint_fingerprint": row["checkpoint_sha256"],
        "observation": measurement(prefix) if engine else measurement(reason="Non-neural control."),
        "memory": {
            "lag2_target": scenario.history[-3],
            "lag2_symbol": row["recalled_lag2"],
            "source": row["recall_source"],
        },
        "imagination": {
            "native_activity": measurement(reason="The rollout advances only the model state."),
            "candidates": [{**asdict(item), "terminal_score": item.score(scenario.goal),
                            "terminal_symbol": item.predictions[-1].symbol if item.predictions else None}
                           for item in search.candidates],
            "fixed_probe": asdict(probe) if probe else None,
        },
        "decision": {"actions": search.selected.actions, "criterion": search.criterion,
                     "predicted_symbol": row["predicted_terminal"], "score": row["predicted_goal_score"]},
        "execution": {"symbols": row["actual_symbols"],
                      "native_states": measurement(actual) if engine else measurement(reason="Non-neural control.")},
        "outcome": {key: row[key] for key in ("reachable", "shortest_length", "actual_success",
                    "predicted_success", "prediction_discrepancy", "score_absolute_error",
                    "selected_step_accuracy", "probe_step_accuracy")},
        "search": {key: row[key] for key in ("search_seconds", "candidate_count")},
        "integrity": {"replayed_initial_state": frozen, "fitted_digest": row["fitted_digest"]},
    }
