"""NEXUS (COMPLEXUS-0001 random LIF, slow synaptic decay)."""
from ._complex_geometry import build, ref, make_lif
from ._multiscale import MultiscaleNetwork, uniform_timescale


def create(seed):
    W, xy, _ = build(seed, "random", ref.E_WEIGHT, ref.I_WEIGHT)
    return make_lif(W), xy


def multiscale_reference(seed):
    W, xy, _ = build(seed, "random", ref.E_WEIGHT, ref.I_WEIGHT)
    return MultiscaleNetwork(W, uniform_timescale(W, 20)), xy
