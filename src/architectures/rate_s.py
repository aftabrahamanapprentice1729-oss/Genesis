"""RATE state and associative memory implementations, not new wiring."""
from ._memory_rules import RateBrain, memory_masks, plasticity_update, memory_checkpoints, recall_all
from ._parallel import RateEncoder, AssociativeMemory
from .chronos import NativeNetwork


def RateS(W, seed):
    """Native RATE-S63 adapter plus its separate PREDICTION memory system."""
    return NativeNetwork(W, "RATE-S63", seed), AssociativeMemory()
