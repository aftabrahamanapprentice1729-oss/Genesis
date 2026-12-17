"""FRACTA (COMPLEXUS-0001 broken-symmetry fractal LIF)."""
from ._complex_geometry import fractal_adjacency, fractal2, weighted, coordinates, make_lif, validate
from ._multiscale import MultiscaleNetwork, uniform_timescale, hierarchical_timescale


def connectivity(seed):
    A, _, _ = fractal2.hierarchical_rewire(fractal_adjacency(seed), seed + 1000, 512)
    validate(A)
    return weighted(A), coordinates(r=1/3)


def create(seed):
    W, xy = connectivity(seed)
    return make_lif(W), xy


def multiscale_reference(seed, hierarchical=False):
    W, xy = connectivity(seed)
    taus = hierarchical_timescale(W) if hierarchical else uniform_timescale(W, 20)
    return MultiscaleNetwork(W, taus), xy
