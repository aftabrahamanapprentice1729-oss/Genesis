
"""
PROJECT GENESIS
ADAM-TRINITY — Neural Architecture Visualizer

Uses actual instantiated network matrices.
No invented synaptic connectivity.

Produces SVG diagrams, matrix atlases,
numerical snapshots and a source audit.
"""

from pathlib import Path
from copy import deepcopy
import argparse
import importlib.util
import inspect
import hashlib
import csv
import json
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
    Circle
)


# ==========================================
# 1. LOAD THE ACTUAL HOMEOSTASIS MODEL
# ==========================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

MODEL_PATH = HERE / "experiment.py"

spec = importlib.util.spec_from_file_location(
    "homeostasis_visualization",
    MODEL_PATH
)

homeo = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = homeo

spec.loader.exec_module(homeo)


# ==========================================
# 2. VISUAL DESIGN
# ==========================================

BG = "#080d16"
PANEL = "#101a29"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"

ORIGINAL = "#94a3b8"
CHRONOS = "#2dd4bf"
EQUINOX = "#a78bfa"
RATE = "#60a5fa"
MEMORY = "#f472b6"
PREDICTION = "#fbbf24"
POSITIVE = "#22d3ee"
NEGATIVE = "#f43f5e"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
    "font.size": 9
})


def save_figure(fig, path):

    fig.savefig(
        path.with_suffix(".svg"),
        bbox_inches="tight"
    )

    fig.savefig(
        path.with_suffix(".png"),
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 3. EXTRACT REAL NUMERICAL ARRAYS
# ==========================================

def collect_numeric(
    obj,
    name,
    output,
    depth=4,
    seen=None
):

    if seen is None:
        seen = set()

    if depth < 0:
        return

    if isinstance(obj, np.ndarray):

        if obj.dtype.kind in "biufc":
            output[name] = obj.copy()

        return

    if isinstance(
        obj,
        (int, float, complex, bool, np.number)
    ):

        output[name] = np.asarray(obj)

        return

    if obj is None:
        return

    if isinstance(obj, (str, bytes, Path)):
        return

    identity = id(obj)

    if identity in seen:
        return

    seen.add(identity)

    if isinstance(obj, (tuple, list)):

        try:
            arr = np.asarray(obj)

            if arr.dtype.kind in "biufc":

                output[name] = arr.copy()
                return

        except (ValueError, TypeError):
            pass

        for i, value in enumerate(obj):

            collect_numeric(
                value,
                f"{name}.{i}",
                output,
                depth - 1,
                seen
            )

        return

    if isinstance(obj, dict):

        for key, value in obj.items():

            collect_numeric(
                value,
                f"{name}.{key}",
                output,
                depth - 1,
                seen
            )

        return

    if hasattr(obj, "__dict__"):

        for key, value in vars(obj).items():

            if callable(value):
                continue

            collect_numeric(
                value,
                f"{name}.{key}",
                output,
                depth - 1,
                seen
            )


def extract_model(adam):

    data = {}

    # Original ADAM's actual neural core.
    # EDEN-0005C uses LifetimeADAM,
    # which contains PredictiveADAM.

    base = adam.trial.adam.agent.brain

    data["ADAM.core.W"] = np.asarray(
        base.network.W
    ).copy()

    data["ADAM.action_readout"] = (
        adam.W.copy()
    )

    collect_numeric(
        base.network,
        "ADAM.core",
        data
    )

    collect_numeric(
        base,
        "ADAM.continuous",
        data,
        depth=2
    )

    # Actual TRINITY populations.

    populations = {
        "TRINITY.CHRONOS":
            adam.brain.chronos,

        "TRINITY.EQUINOX":
            adam.brain.equinox,

        "TRINITY.RATE":
            adam.brain.rate
    }

    for name, brain in populations.items():

        collect_numeric(
            brain,
            name,
            data
        )

    # Exact sensory encoding matrix.

    indices = np.asarray(
        adam.code.indices,
        dtype=int
    )

    signs = np.asarray(
        adam.code.signs,
        dtype=float
    )

    S = np.zeros((64, 9))

    S[np.arange(64), indices] = signs

    data["TRINITY.sensory_mapping"] = S

    # Learned associative memory.

    collect_numeric(
        adam.memory,
        "TRINITY.memory",
        data
    )

    # Sensory encoder and feature integration.

    collect_numeric(
        adam.encoder,
        "TRINITY.encoder",
        data
    )

    collect_numeric(
        adam.feature_map,
        "TRINITY.fusion",
        data
    )

    # Actual residual and predictive readouts.

    data["TRINITY.residual_readout"] = (
        adam.V.copy()
    )

    data["WORLD.prediction_weights"] = (
        adam.world_model.W.copy()
    )

    data["WORLD.rls_covariance"] = (
        adam.world_model.P.copy()
    )

    # Current sensory and feature states.

    if adam.trial.x is not None:

        data["STATE.adam_features"] = (
            adam.trial.x.copy()
        )

    data["STATE.trinity_features"] = (
        adam.z.copy()
    )

    data["STATE.observation"] = np.asarray(
        adam.trial.observation
    ).copy()

    # Validate the HOMEOSTASIS dimensions.

    assert data[
        "ADAM.action_readout"
    ].shape == (4, 36)

    assert data[
        "TRINITY.residual_readout"
    ].shape == (4, 74)

    assert data[
        "WORLD.prediction_weights"
    ].shape == (4, 101, 10)

    assert data[
        "TRINITY.memory.W"
    ].shape == (64, 64)

    return data


# ==========================================
# 4. SAVE THE EXACT NUMERICAL SNAPSHOT
# ==========================================

def save_snapshot(data, output):

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output / "numerical_snapshot.npz",
        **data
    )

    with open(
        output / "array_inventory.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "name",
            "shape",
            "dtype",
            "elements",
            "nonzero",
            "mean_absolute_value",
            "max_absolute_value"
        ])

        for name, arr in sorted(data.items()):

            magnitude = np.abs(arr)

            writer.writerow([
                name,
                str(arr.shape),
                str(arr.dtype),
                arr.size,
                np.count_nonzero(arr),
                float(magnitude.mean())
                if arr.size else 0,
                float(magnitude.max())
                if arr.size else 0
            ])


# ==========================================
# 5. COMPLETE ARCHITECTURE DIAGRAM
# ==========================================

def draw_architecture(output, data):

    fig, ax = plt.subplots(
        figsize=(18, 13)
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    nodes = {}

    def node(
        key, x, y, w, h,
        label, detail, color
    ):

        nodes[key] = (x, y, w, h)

        ax.add_patch(
            FancyBboxPatch(
                (x - w/2, y - h/2),
                w, h,
                boxstyle="round,pad=0.008",
                facecolor=PANEL,
                edgecolor=color,
                linewidth=1.5,
                zorder=3
            )
        )

        ax.text(
            x, y + 0.012,
            label,
            color=color,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=11,
            zorder=4
        )

        ax.text(
            x, y - 0.015,
            detail,
            ha="center",
            va="center",
            fontsize=8,
            zorder=4
        )

    def connect(
        a, b,
        color=MUTED,
        curve=0.0
    ):

        x1, y1, w1, h1 = nodes[a]
        x2, y2, w2, h2 = nodes[b]

        if abs(y1-y2) < 0.025:

            direction = np.sign(x2-x1)

            start = (
                x1 + direction*w1/2,
                y1
            )

            end = (
                x2 - direction*w2/2,
                y2
            )

        elif y1 > y2:

            start = (x1, y1-h1/2)
            end = (x2, y2+h2/2)

        else:

            start = (x1, y1+h1/2)
            end = (x2, y2-h2/2)

        ax.add_patch(
            FancyArrowPatch(
                start, end,
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.4,
                color=color,
                alpha=0.8,
                connectionstyle=(
                    f"arc3,rad={curve}"
                ),
                zorder=1
            )
        )

    n_core = data["ADAM.core.W"].shape[0]

    ax.text(
        .5, .985,
        "GENESIS  /  ADAM–TRINITY",
        ha="center",
        fontsize=25,
        fontweight="bold"
    )

    ax.text(
        .5, .955,
        "HOMEOSTASIS — computational pathways",
        ha="center",
        fontsize=11,
        color=MUTED
    )

    node(
        "obs", .50, .895, .24, .065,
        "EDEN OBSERVATION",
        "9 binary sensory components",
        TEXT
    )

    node(
        "encode", .38, .785, .24, .065,
        "SENSORY EXPANSION",
        "9 → 64 bipolar components",
        CHRONOS
    )

    node(
        "body", .85, .895, .22, .065,
        "PHYSIOLOGY",
        "Energy + hunger + recent food",
        ORIGINAL
    )

    node(
        "original", .85, .715, .24, .085,
        "ORIGINAL ADAM",
        f"{n_core}-unit recurrent core",
        ORIGINAL
    )

    node(
        "chronos", .12, .65, .20, .075,
        "CHRONOS-128",
        "64 units / 128 state values",
        CHRONOS
    )

    node(
        "equinox", .38, .65, .20, .075,
        "EQUINOX",
        "64 complex units",
        EQUINOX
    )

    node(
        "rate", .63, .65, .19, .075,
        "RATE-S63",
        "64 rate-state values",
        RATE
    )

    node(
        "pca", .25, .505, .43, .075,
        "NONLINEAR FEATURE INTEGRATION",
        "8 + 8 → 152 → 48",
        CHRONOS
    )

    node(
        "memory", .63, .505, .19, .075,
        "ASSOCIATIVE MEMORY",
        "64 × 64 / gated recall",
        MEMORY
    )

    node(
        "base_features", .85, .52,
        .19, .065,
        "BASE FEATURES",
        "36 components",
        ORIGINAL
    )

    node(
        "rate_projection", .63, .40,
        .19, .065,
        "RATE PROJECTION",
        "64 → 16",
        RATE
    )

    node(
        "z", .35, .325, .25, .075,
        "TRINITY FEATURES",
        "48 + 16 = 64",
        CHRONOS
    )

    node(
        "world", .65, .325, .25, .075,
        "WORLD MODEL",
        "4 × 101 × 10 / RLS",
        PREDICTION
    )

    node(
        "residual", .35, .215, .30, .075,
        "RESIDUAL VALUE",
        "64 + 10 per action / 4 × 74",
        CHRONOS
    )

    node(
        "base_value", .85, .215,
        .24, .075,
        "ORIGINAL VALUE",
        "4 × 36",
        ORIGINAL
    )

    node(
        "combined", .55, .125,
        .36, .065,
        "COMBINED ACTION VALUES",
        "Q = Q_ADAM + 0.5 × Q_TRINITY",
        PREDICTION
    )

    node(
        "policy", .55, .035,
        .32, .050,
        "SOFTMAX → ACTION",
        "Temperature = 0.10",
        TEXT
    )

    connect("obs", "encode")

    connect("obs", "original", ORIGINAL)

    connect("body", "original", ORIGINAL)

    for name, color in [
        ("chronos", CHRONOS),
        ("equinox", EQUINOX),
        ("rate", RATE)
    ]:

        connect("encode", name, color)

    connect("chronos", "pca", CHRONOS)
    connect("equinox", "pca", EQUINOX)

    connect("rate", "memory", RATE)

    connect(
        "memory",
        "rate_projection",
        MEMORY
    )

    connect("pca", "z", CHRONOS)

    connect(
        "rate_projection",
        "z",
        RATE
    )

    connect(
        "original",
        "base_features",
        ORIGINAL
    )

    connect(
        "base_features",
        "base_value",
        ORIGINAL
    )

    connect("z", "world", PREDICTION)

    connect(
        "base_features",
        "world",
        PREDICTION
    )

    connect("z", "residual", CHRONOS)

    connect(
        "world",
        "residual",
        PREDICTION
    )

    connect(
        "residual",
        "combined",
        CHRONOS
    )

    connect(
        "base_value",
        "combined",
        ORIGINAL
    )

    connect("combined", "policy", TEXT)

    # External interaction closes the loop.
    # This is not a neural synapse.

    ax.annotate(
        "",
        xy=(.49, .895),
        xytext=(.39, .035),
        arrowprops={
            "arrowstyle": "-|>",
            "color": MUTED,
            "linestyle": "--",
            "connectionstyle": (
                "arc3,rad=-0.65"
            ),
            "alpha": 0.55
        },
        zorder=0
    )

    ax.text(
        .015, .30,
        "External experience feedback",
        rotation=90,
        color=MUTED,
        fontsize=9
    )

    save_figure(
        fig,
        output / "01_complete_architecture"
    )


# ==========================================
# 6. ACTUAL NETWORK CONNECTION GRAPHS
# ==========================================

def draw_connection_graph(ax, matrix, name):

    M = np.asarray(matrix)

    n = len(M)

    assert M.shape == (n, n)

    theta = (
        2 * np.pi
        * np.arange(n) / n
    )

    # Circular layout is a visualization
    # choice, not physical neuron geometry.

    coordinates = np.column_stack((
        np.cos(theta),
        np.sin(theta)
    ))

    rows, cols = np.nonzero(M)

    values = M[rows, cols]

    scale = max(
        float(np.abs(values).max())
        if len(values) else 0,
        1e-12
    )

    non_diagonal = rows != cols

    r = rows[non_diagonal]
    c = cols[non_diagonal]

    v = values[non_diagonal]

    segments = np.stack((
        coordinates[c],
        coordinates[r]
    ), axis=1)

    if np.iscomplexobj(M):

        colors = [
            EQUINOX for _ in v
        ]

    else:

        colors = [
            POSITIVE if weight > 0
            else NEGATIVE
            for weight in v
        ]

    if len(segments):

        ax.add_collection(
            LineCollection(
                segments,
                colors=colors,
                linewidths=(
                    .12 + 1.3
                    * np.abs(v) / scale
                ),
                alpha=(
                    .14 if len(v) > 1000
                    else .42
                )
            )
        )

    # Mark actual diagonal coefficients.

    for i in range(n):

        if M[i, i] != 0:

            ax.add_patch(
                Circle(
                    coordinates[i],
                    radius=.045,
                    fill=False,
                    edgecolor=PREDICTION,
                    linewidth=.7
                )
            )

    ax.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        s=32 if n <= 64 else 12,
        color=TEXT,
        edgecolor=BG,
        linewidth=.5,
        zorder=4
    )

    if n <= 64:

        for i, (x, y) in enumerate(
            coordinates
        ):

            ax.text(
                1.11*x,
                1.11*y,
                str(i),
                fontsize=5.5,
                ha="center",
                va="center",
                color=MUTED
            )

    ax.set_title(
        name,
        fontsize=8,
        pad=10
    )

    ax.text(
        0, -1.27,

        f"{n} indexed units | "
        f"{np.count_nonzero(M):,} "
        "nonzero coefficients",

        ha="center",
        color=MUTED,
        fontsize=7
    )

    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.36, 1.25)

    ax.set_aspect("equal")
    ax.axis("off")


def draw_connectivity_atlas(data, output):

    candidates = {}

    for name, arr in data.items():

        if arr.ndim != 2:
            continue

        if arr.shape[0] != arr.shape[1]:
            continue

        # Only population-sized matrices.
        # Do not mistake RLS covariance
        # matrices for recurrent networks.

        if arr.shape[0] not in (24, 64):
            continue

        if name.startswith((
            "ADAM.core",
            "TRINITY.CHRONOS",
            "TRINITY.EQUINOX",
            "TRINITY.RATE",
            "TRINITY.memory"
        )):

            candidates[name] = arr

    if not candidates:

        raise RuntimeError(
            "No population-sized matrices found"
        )

    entries = list(
        sorted(candidates.items())
    )

    per_page = 6

    for start in range(
        0, len(entries), per_page
    ):

        page = entries[
            start:start+per_page
        ]

        fig, axes = plt.subplots(
            2, 3,
            figsize=(18, 12)
        )

        axes = axes.ravel()

        for ax in axes:
            ax.axis("off")

        for ax, (name, matrix) in zip(
            axes, page
        ):

            draw_connection_graph(
                ax, matrix, name
            )

        fig.suptitle(
            "Actual population-sized matrices",
            fontsize=19,
            fontweight="bold"
        )

        fig.text(
            .5, .025,
            "Cyan: positive real coefficient   |   "
            "Red: negative real coefficient   |   "
            "Purple: complex coefficient\n"
            "Circular placement is illustrative; "
            "use the matrix atlas for direction "
            "and exact indexed structure.",
            ha="center",
            color=MUTED
        )

        fig.tight_layout(
            rect=(0, .06, 1, .93)
        )

        save_figure(
            fig,

            output / (
                "02_connectivity_"
                f"{start//per_page+1:02d}"
            )
        )


# ==========================================
# 7. EXACT MATRIX HEATMAPS
# ==========================================

def matrix_entries(data):

    for name, arr in sorted(data.items()):

        if arr.ndim == 2:

            matrices = [(name, arr)]

        elif (
            arr.ndim == 3
            and arr.shape[0] <= 8
        ):

            matrices = [
                (f"{name}[{i}]", arr[i])

                for i in range(
                    arr.shape[0]
                )
            ]

        else:
            continue

        for label, matrix in matrices:

            if min(matrix.shape) <= 1:
                continue

            if np.iscomplexobj(matrix):

                yield (
                    label + " — REAL",
                    matrix.real
                )

                yield (
                    label + " — IMAGINARY",
                    matrix.imag
                )

            else:

                yield label, matrix


def draw_matrix_atlas(data, output):

    entries = list(
        matrix_entries(data)
    )

    per_page = 6

    for start in range(
        0, len(entries), per_page
    ):

        page = entries[
            start:start+per_page
        ]

        fig, axes = plt.subplots(
            2, 3,
            figsize=(19, 12)
        )

        axes = axes.ravel()

        for ax in axes:
            ax.axis("off")

        for ax, (name, M) in zip(
            axes, page
        ):

            ax.axis("on")

            M = np.asarray(
                M, dtype=float
            )

            bound = max(
                float(np.max(np.abs(M))),
                1e-12
            )

            im = ax.imshow(
                M,
                cmap="RdBu",
                vmin=-bound,
                vmax=bound,
                interpolation="nearest",
                aspect="auto"
            )

            ax.set_title(
                f"{name}\n{M.shape}",
                fontsize=8
            )

            ax.set_xlabel(
                "Column index"
            )

            ax.set_ylabel(
                "Row index"
            )

            fig.colorbar(
                im,
                ax=ax,
                fraction=.038,
                pad=.03
            )

        fig.suptitle(
            "GENESIS — Numerical Matrix Atlas",
            fontsize=19,
            fontweight="bold"
        )

        fig.text(
            .5, .022,
            "Actual runtime coefficients. "
            "Each panel has its own color scale. "
            "Matrix semantics depend on the "
            "named object's source implementation.",
            ha="center",
            color=MUTED
        )

        fig.tight_layout(
            rect=(0, .045, 1, .94)
        )

        save_figure(
            fig,

            output / (
                "03_matrix_atlas_"
                f"{start//per_page+1:02d}"
            )
        )


# ==========================================
# 8. NEURAL STATE AND LEARNING DIAGNOSTICS
# ==========================================

def draw_learning_comparison(
    before, after, output
):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 9)
    )

    keys = [
        "ADAM.action_readout",
        "TRINITY.residual_readout",
        "TRINITY.memory.W"
    ]

    for column, key in enumerate(keys):

        A = before[key]
        B = after[key]

        bound = max(
            float(np.abs(A).max()),
            float(np.abs(B).max()),
            1e-12
        )

        for row, M in enumerate((A, B)):

            ax = axes[row, column]

            im = ax.imshow(
                M,
                cmap="RdBu",
                vmin=-bound,
                vmax=bound,
                aspect="auto",
                interpolation="nearest"
            )

            phase = (
                "JUVENILE CHECKPOINT"
                if row == 0
                else "AFTER ADULTHOOD"
            )

            ax.set_title(
                f"{phase}\n{key}",
                fontsize=9
            )

            fig.colorbar(
                im,
                ax=ax,
                fraction=.035
            )

        difference = np.linalg.norm(
            B-A
        )

        axes[1, column].set_xlabel(
            f"Weight-change norm: "
            f"{difference:.6f}"
        )

    fig.suptitle(
        "Learning During Adult Life",
        fontweight="bold",
        fontsize=20
    )

    fig.tight_layout()

    save_figure(
        fig,
        output / "04_learning_comparison"
    )


# ==========================================
# 9. EXACT SOURCE AUDIT
# ==========================================

def write_source_audit(adam, output):

    base = adam.trial.adam.agent.brain

    objects = {
        "Original continuous ADAM": base,

        "Original recurrent network":
            base.network,

        "CHRONOS":
            adam.brain.chronos,

        "EQUINOX wrapper":
            adam.brain.equinox,

        "RATE wrapper":
            adam.brain.rate,

        "Associative memory":
            adam.memory,

        "Sensory encoder":
            adam.encoder,

        "Sensory mapping":
            adam.code,

        "Feature map":
            adam.feature_map,

        "World model":
            adam.world_model,

        "Residual controller":
            adam
    }

    # Include the actual nested native
    # implementations when available.

    for label, wrapper in [
        ("EQUINOX", adam.brain.equinox),
        ("RATE", adam.brain.rate)
    ]:

        inner = getattr(
            wrapper,
            "brain",
            None
        )

        if inner is not None:

            objects[
                label + " native implementation"
            ] = inner

    source_paths = set()

    with open(
        output / "source_audit.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for name, obj in objects.items():

            file.write(
                "\n" + "="*80 + "\n"
                + name + "\n"
                + "="*80 + "\n"
            )

            cls = type(obj)

            file.write(
                f"Class: {cls.__name__}\n"
                f"Module: {cls.__module__}\n"
            )

            # Dynamic imports can prevent
            # inspect.getsource(cls) from
            # resolving an entire class.

            try:

                file.write(
                    inspect.getsource(cls)
                )

                path = inspect.getsourcefile(cls)

                if path:
                    source_paths.add(Path(path))

            except (
                OSError,
                TypeError
            ):

                for method_name in [
                    "__init__",
                    "observe",
                    "interval",
                    "step",
                    "features",
                    "transform",
                    "recall",
                    "update",
                    "advance"
                ]:

                    method = getattr(
                        obj,
                        method_name,
                        None
                    )

                    if method is None:
                        continue

                    try:

                        file.write(
                            "\n"
                            + inspect.getsource(
                                method
                            )
                        )

                        path = (
                            inspect.getsourcefile(
                                method
                            )
                        )

                        if path:

                            source_paths.add(
                                Path(path)
                            )

                    except (
                        OSError,
                        TypeError
                    ):

                        file.write(
                            f"\nSource unavailable: "
                            f"{method_name}\n"
                        )

        # Include experiment-level functions
        # that contribute to actual behaviour.

        for name, function in [
            (
                "Original softmax policy",
                homeo.original.policy
            ),
            (
                "Original reward function",
                homeo.original.old.calculate_reward
            ),
            (
                "Associative reconstruction gate",
                homeo.p2.gated_reconstruction
            )
        ]:

            file.write(
                "\n" + "="*80 + "\n"
                + name + "\n"
            )

            try:

                file.write(
                    inspect.getsource(function)
                )

                path = inspect.getsourcefile(
                    function
                )

                if path:

                    source_paths.add(
                        Path(path)
                    )

            except (
                OSError,
                TypeError
            ):

                file.write(
                    "\nSource unavailable\n"
                )

    # Hash actual source files for provenance.

    manifest = {}

    source_paths.add(MODEL_PATH)

    for path in sorted(source_paths):

        if path.is_file():

            manifest[str(path)] = (
                hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            )

    with open(
        output / "source_hashes.json",
        "w"
    ) as file:

        json.dump(
            manifest, file, indent=4
        )


# ==========================================
# 10. REPRODUCE ONE ACTUAL INDIVIDUAL
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=46
    )

    parser.add_argument(
        "--world",
        type=int,
        default=47000
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=180
    )

    args = parser.parse_args()

    output = (
        HERE / "visualization"
        / f"seed_{args.seed}"
        / f"world_{args.world}"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    budget = homeo.p3.RuntimeBudget(
        args.seconds
    )

    print(
        "Calibrating actual TRINITY...",
        flush=True
    )

    calibration = homeo.calibrate(
        args.seed,
        budget
    )

    print(
        "Creating ADAM-TRINITY...",
        flush=True
    )

    juvenile = homeo.ResidualADAM(
        args.seed,
        args.world,
        "ADAM_TRINITY",
        calibration
    )

    juvenile_result = juvenile.advance(
        homeo.JUVENILE,
        True,
        budget
    )

    assert juvenile_result[
        "age"
    ] == homeo.JUVENILE

    print(
        "Juvenile development complete.",
        flush=True
    )

    juvenile_data = extract_model(
        juvenile
    )

    # Exact copy of trained juvenile state.

    adult = deepcopy(juvenile)

    adult_result = adult.advance(
        homeo.ADULT,
        True,
        budget
    )

    adult_data = extract_model(adult)

    print(
        "Adult survival:",
        adult_result["age"],
        "/",
        homeo.ADULT,
        flush=True
    )

    print(
        "Exporting exact numerical arrays...",
        flush=True
    )

    juvenile_path = output / "juvenile"
    adult_path = output / "adult"

    save_snapshot(
        juvenile_data,
        juvenile_path
    )

    save_snapshot(
        adult_data,
        adult_path
    )

    print(
        "Rendering architecture...",
        flush=True
    )

    draw_architecture(
        output,
        adult_data
    )

    print(
        "Rendering connectivity matrices...",
        flush=True
    )

    draw_connectivity_atlas(
        juvenile_data,
        juvenile_path
    )

    draw_connectivity_atlas(
        adult_data,
        adult_path
    )

    print(
        "Rendering numerical matrix atlases...",
        flush=True
    )

    draw_matrix_atlas(
        juvenile_data,
        juvenile_path
    )

    draw_matrix_atlas(
        adult_data,
        adult_path
    )

    draw_learning_comparison(
        juvenile_data,
        adult_data,
        output
    )

    write_source_audit(
        adult,
        output
    )

    summary = {
        "experiment":
            "EDEN-0006B",

        "model":
            "ADAM_TRINITY",

        "brain_seed":
            args.seed,

        "world_seed":
            args.world,

        "juvenile":
            juvenile_result,

        "adult":
            adult_result,

        "juvenile_arrays":
            len(juvenile_data),

        "adult_arrays":
            len(adult_data),

        "note": (
            "Locally reproduced individual; "
            "not an archived original checkpoint."
        )
    }

    with open(
        output / "visualization_summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            default=str
        )

    print("\n=== VISUALIZATION COMPLETE ===")

    print(
        json.dumps(
            summary,
            indent=4,
            default=str
        )
    )

    print("\nOutput directory:")
    print(output.resolve())


if __name__ == "__main__":
    main()
