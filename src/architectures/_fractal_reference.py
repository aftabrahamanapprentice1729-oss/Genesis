"""Extracted from experiments/GEN-FRACTAL-0001/experiment.py; numerical definitions preserved.
Legacy experiment IDs remain internal compatibility names.
"""

from pathlib import Path
from copy import deepcopy
import sys
import csv
import json
import time
import numpy as np
from src.geometry.fractal import (
    N,
    EXCITATORY,
    INHIBITORY,
    ARCHITECTURES,
    build
)
from src.networks.refractory import (
    RefractoryLIFNetwork
)


DT = 1.0

STIMULUS_MS = 20.0

E_WEIGHT = 0.12

I_WEIGHT = -0.30

def make_network(W):

    return RefractoryLIFNetwork(

        W.copy(),

        v_rest=-70.0,

        v_reset=-70.0,

        v_threshold=-55.0,

        resistance=100.0,

        tau_m=20.0,

        tau_s=10.0,

        refractory_ms=5.0
    )
