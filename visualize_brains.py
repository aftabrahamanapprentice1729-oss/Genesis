
"""
PROJECT GENESIS — Neural Architecture Atlas

Generates:
    GENESIS/TRINITY.svg
    GENESIS/AEON.svg

Actual network matrices are loaded from the local
GENESIS implementations.

No external visualization dependencies.
Requires NumPy and existing GENESIS modules.
"""

from pathlib import Path
from xml.sax.saxutils import escape
import importlib.util
import argparse
import math
import sys
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

BG = "#050910"
WHITE = "#e6f1ff"
MUTED = "#8195ae"

CYAN = "#22d3ee"
PURPLE = "#a78bfa"
BLUE = "#60a5fa"
PINK = "#f472b6"
GOLD = "#fbbf24"
RED = "#fb4767"
GREEN = "#34d399"
SILVER = "#b4c5d9"

POSITIVE = CYAN
NEGATIVE = RED

FONT = "JetBrains Mono, monospace"


def load_module(relative_path, name):

    path = ROOT / relative_path

    if not path.is_file():
        raise FileNotFoundError(path)

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================
# SVG RENDERING ENGINE
# ============================================================

class SVG:

    def __init__(self, width, height):

        self.width = width
        self.height = height

        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',

            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">',

            f"""
            <defs>

                <pattern id="grid"
                         width="40" height="40"
                         patternUnits="userSpaceOnUse">

                    <path d="M40 0 H0 V40"
                          fill="none"
                          stroke="#162638"
                          stroke-width="0.6"/>

                </pattern>

                <filter id="glow"
                        x="-100%" y="-100%"
                        width="300%" height="300%">

                    <feGaussianBlur stdDeviation="2.6"
                                    result="blur"/>

                    <feMerge>
                        <feMergeNode in="blur"/>
                        <feMergeNode in="SourceGraphic"/>
                    </feMerge>

                </filter>

                <marker id="arrow"
                        markerWidth="8"
                        markerHeight="8"
                        refX="7" refY="4"
                        orient="auto">

                    <path d="M0 0 L8 4 L0 8 Z"
                          fill="{MUTED}"/>

                </marker>

                <marker id="arrow_positive"
                        markerWidth="5"
                        markerHeight="5"
                        refX="4" refY="2.5"
                        orient="auto">

                    <path d="M0 0 L5 2.5 L0 5 Z"
                          fill="{POSITIVE}"/>

                </marker>

                <marker id="arrow_negative"
                        markerWidth="5"
                        markerHeight="5"
                        refX="4" refY="2.5"
                        orient="auto">

                    <path d="M0 0 L5 2.5 L0 5 Z"
                          fill="{NEGATIVE}"/>

                </marker>

            </defs>
            """,

            f'<rect width="100%" height="100%" '
            f'fill="{BG}"/>',

            '<rect width="100%" height="100%" '
            'fill="url(#grid)" opacity="0.45"/>'
        ]

    def add(self, value):
        self.parts.append(value)

    def text(
        self, x, y, content,
        size=20, color=WHITE,
        anchor="middle", bold=False
    ):

        weight = "700" if bold else "400"

        self.add(
            f'<text x="{x}" y="{y}" '
            f'fill="{color}" font-size="{size}" '
            f'font-family="{FONT}" '
            f'font-weight="{weight}" '
            f'text-anchor="{anchor}">'
            f'{escape(str(content))}</text>'
        )

    def lines(
        self, x, y, contents,
        size=17, color=MUTED,
        spacing=27
    ):

        for i, content in enumerate(contents):

            self.text(
                x, y + i*spacing,
                content, size, color
            )

    def circle(
        self, x, y, radius,
        fill, stroke="none",
        width=1, opacity=1,
        title=None, glow=False
    ):

        filter_attr = (
            'filter="url(#glow)"'
            if glow else ""
        )

        self.add(
            f'<circle cx="{x:.3f}" cy="{y:.3f}" '
            f'r="{radius}" fill="{fill}" '
            f'stroke="{stroke}" '
            f'stroke-width="{width}" '
            f'opacity="{opacity}" '
            f'{filter_attr}>'
            f'{self.tooltip(title)}</circle>'
        )

    @staticmethod
    def tooltip(title):

        if title is None:
            return ""

        return f'<title>{escape(str(title))}</title>'

    def path(
        self, d, color=MUTED,
        width=2.5, opacity=1,
        style="fixed", arrow=False,
        title=None, marker=None
    ):

        dash = {
            "fixed": "",
            "learned": 'stroke-dasharray="12 7"',
            "feedback": 'stroke-dasharray="3 10"'
        }[style]

        marker_attr = ""

        if marker:
            marker_attr = (
                f'marker-end="url(#{marker})"'
            )

        elif arrow:
            marker_attr = (
                'marker-end="url(#arrow)"'
            )

        self.add(
            f'<path d="{d}" fill="none" '
            f'stroke="{color}" '
            f'stroke-width="{width}" '
            f'opacity="{opacity}" '
            f'stroke-linecap="round" '
            f'stroke-linejoin="round" '
            f'{dash} {marker_attr}>'
            f'{self.tooltip(title)}</path>'
        )

    def operation(
        self, x, y, width, height,
        title, details,
        color=MUTED
    ):

        # Rectangles are reserved for mathematical
        # operations, not neural populations.

        self.add(
            f'<rect x="{x-width/2}" '
            f'y="{y-height/2}" '
            f'width="{width}" height="{height}" '
            f'rx="13" fill="#0a1422" '
            f'stroke="{color}" stroke-width="1.5"/>'
        )

        self.text(
            x, y-height/2+27,
            title, 19, color, bold=True
        )

        self.lines(
            x, y-height/2+53,
            details, 15, WHITE, 23
        )

    def header(self, title, subtitle):

        self.text(
            75, 75,
            "P R O J E C T   G E N E S I S",
            20, CYAN, anchor="start"
        )

        self.text(
            75, 145,
            title, 62, WHITE,
            anchor="start", bold=True
        )

        self.text(
            75, 187,
            subtitle,
            21, MUTED, anchor="start"
        )

        self.path(
            f"M75 212 H{self.width-75}",
            "#23364d", 1.5
        )

    def legend(self, y):

        entries = [
            ("fixed", CYAN, "Fixed signal pathway"),
            ("learned", GOLD, "Learned mapping"),
            ("feedback", PINK, "Feedback / plasticity"),
            ("fixed", RED, "Negative coefficient")
        ]

        for i, (style, color, label) in enumerate(entries):

            x = 90 + i*650

            self.path(
                f"M{x} {y} h90",
                color, 4,
                style=style
            )

            self.text(
                x+110, y+6,
                label,
                17, MUTED, anchor="start"
            )

    def save(self, filename):

        path = ROOT / filename

        path.write_text(
            "\n".join(self.parts + ["</svg>"]),
            encoding="utf-8"
        )

        print("Created:", path)


# ============================================================
# ACTUAL NEURAL CONNECTIVITY RENDERING
# ============================================================

def neuron_positions(n, cx, cy, radius, layout):

    positions = []

    golden_angle = math.pi * (3 - math.sqrt(5))

    for i in range(n):

        if layout == "spiral":

            angle = i * golden_angle

            r = radius * math.sqrt(
                (i+0.5) / n
            )

        elif layout == "ring":

            angle = 2*math.pi*i/n

            r = radius

        elif layout == "orbit":

            ring = i // 16

            angle = (
                2*math.pi*(i % 16)/16
                + ring*0.20
            )

            r = radius * (
                0.34 + 0.22*ring
            )

        else:

            raise ValueError(layout)

        positions.append([
            cx + r*math.cos(angle),
            cy + r*math.sin(angle)
        ])

    return np.asarray(positions)


def neural_core(
    svg, cx, cy, radius,
    name, matrix, color,
    equations,
    layout="spiral",
    two_state=False,
    learned=False,
    symmetric=False,
    self_dynamics=False,
    matrix_label="Connection matrix"
):

    M = np.asarray(matrix)

    if M.ndim != 2 or M.shape[0] != M.shape[1]:

        raise ValueError(
            f"{name}: expected square matrix, "
            f"received {M.shape}"
        )

    if np.iscomplexobj(M):

        raise ValueError(
            f"{name}: complex coefficients require "
            "a separate complex-valued renderer."
        )

    if not np.all(np.isfinite(M)):

        raise ValueError(
            f"{name}: nonfinite coefficients"
        )

    n = M.shape[0]

    if symmetric and not np.array_equal(M, M.T):

        # Never discard a directed coefficient.
        symmetric = False

    coords = neuron_positions(
        n, cx, cy, radius, layout
    )

    svg.text(
        cx, cy-radius-58,
        name, 29, color, bold=True
    )

    svg.text(
        cx, cy-radius-30,

        f"{n} units"
        + (
            f" | {2*n} real state values"
            if two_state else ""
        ),

        16, MUTED
    )

    # Faint orbital guides. These are visual
    # placement guides, not neural connections.

    for fraction in (0.42, 0.73, 1.08):

        svg.circle(
            cx, cy,
            radius*fraction,
            "none",
            color,
            width=0.65,
            opacity=0.12
        )

    bound = max(
        float(np.max(np.abs(M))),
        1e-12
    )

    edges = int(np.count_nonzero(M))

    dense = edges > 1200

    node_radius = 6.0 if n >= 64 else 9.0

    # Every nonzero actual coefficient is rendered.
    #
    # Convention:
    # M[target, source]

    targets, sources = np.nonzero(M)

    for target, source in zip(targets, sources):

        if symmetric and target < source:
            continue

        weight = float(M[target, source])

        source_xy = coords[source]
        target_xy = coords[target]

        x1, y1 = source_xy
        x2, y2 = target_xy

        sign_color = (
            POSITIVE if weight > 0
            else NEGATIVE
        )

        strength = abs(weight) / bound

        opacity = (
            0.025 + 0.16*strength
            if dense
            else 0.13 + 0.65*strength
        )

        width = (
            0.45 + 1.5*strength
        )

        if target == source:

            d = (
                f"M{x1-4} {y1-4} "
                f"C{x1-22} {y1-27} "
                f"{x1+22} {y1-27} "
                f"{x1+4} {y1-4}"
            )

        else:

            vector = target_xy - source_xy

            length = np.linalg.norm(vector)

            unit = vector / max(length, 1e-12)

            start = (
                source_xy + unit*node_radius
            )

            end = (
                target_xy - unit*node_radius
            )

            midpoint = (start+end)/2

            normal = np.array([
                -unit[1], unit[0]
            ])

            bend = min(15, 0.07*length)

            control = midpoint + bend*normal

            d = (
                f"M{start[0]:.3f} "
                f"{start[1]:.3f} "
                f"Q{control[0]:.3f} "
                f"{control[1]:.3f} "
                f"{end[0]:.3f} {end[1]:.3f}"
            )

        direction = (
            "↔" if symmetric else "→"
        )

        marker = None

        if not dense and not symmetric:

            marker = (
                "arrow_positive"
                if weight > 0
                else "arrow_negative"
            )

        svg.path(
            d,

            color=sign_color,
            width=width,
            opacity=opacity,

            style=(
                "learned" if learned
                else "fixed"
            ),

            marker=marker,

            title=(
                f"{name}: "
                f"{source} {direction} {target}; "
                f"coefficient = {weight:.12g}"
            )
        )

    # Draw every computational unit.

    for i, (x, y) in enumerate(coords):

        if self_dynamics:

            # A local retention operator, not
            # a connection to another rate unit.

            svg.path(
                f"M{x-4} {y-4} "
                f"C{x-18} {y-23} "
                f"{x+18} {y-23} "
                f"{x+4} {y-4}",

                color, 1.0, 0.55,

                title=(
                    f"Unit {i}: "
                    "local leaky state dynamics"
                )
            )

        svg.circle(
            x, y,
            node_radius+3,
            "none", color,
            opacity=0.16
        )

        svg.circle(
            x, y,
            node_radius,
            "#0b1421",
            color,
            width=1.25,
            glow=True,

            title=(
                f"{name} unit {i}: "
                + (
                    "two-dimensional state"
                    if two_state else "scalar state"
                )
            )
        )

        if two_state:

            svg.circle(
                x-2.1, y, 1.8, color
            )

            svg.circle(
                x+2.1, y, 1.8, WHITE
            )

        else:

            svg.circle(
                x, y, 2.1, color
            )

        svg.text(
            x, y-11,
            str(i), 8, MUTED
        )

    svg.text(
        cx, cy+radius+39,

        f"{matrix_label}: "
        f"{M.shape[0]}×{M.shape[1]} "
        f"| {edges:,} nonzero",

        15, color
    )

    svg.lines(
        cx,
        cy+radius+68,
        equations,
        size=16,
        spacing=24
    )

    return coords


# ============================================================
# EXACT SENSORY MAPPING
# ============================================================

def sensory_mapping(
    svg, x, y,
    indices, signs
):

    indices = np.asarray(indices)
    signs = np.asarray(signs)

    assert indices.shape == (64,)
    assert signs.shape == (64,)

    sensors = np.array([
        [x-100, y-100+i*25]
        for i in range(9)
    ])

    encoded = np.array([
        [x+90+(i//16)*17,
         y-135+(i%16)*18]
        for i in range(64)
    ])

    svg.text(
        x, y-175,
        "SENSORY EXPANSION",
        20, CYAN, bold=True
    )

    for i, (target_x, target_y) in enumerate(encoded):

        source_x, source_y = (
            sensors[indices[i]]
        )

        color = (
            CYAN if signs[i] > 0
            else RED
        )

        svg.path(
            f"M{source_x} {source_y} "
            f"C{x} {source_y} "
            f"{x} {target_y} "
            f"{target_x} {target_y}",

            color,
            0.85,
            0.24,

            title=(
                f"Sensor {indices[i]} "
                f"→ component {i}; "
                f"sign = {signs[i]:+g}"
            )
        )

        svg.circle(
            target_x, target_y,
            3.5, color
        )

    for i, (sx, sy) in enumerate(sensors):

        svg.circle(
            sx, sy, 5,
            SILVER,
            glow=True
        )

        svg.text(
            sx-14, sy+5,
            f"o{i}", 11, MUTED,
            anchor="end"
        )

    svg.text(
        x, y+179,

        "uᵢ = σᵢ(2oⱼ − 1)",

        17, WHITE
    )


# ============================================================
# FEATURE CLUSTERS AND OUTPUTS
# ============================================================

def feature_cluster(
    svg, cx, cy, count,
    color, name, cols=8,
    spacing=12
):

    rows = math.ceil(count / cols)

    points = []

    for i in range(count):

        x = (
            cx + (i % cols-(cols-1)/2)
            * spacing
        )

        y = (
            cy + (i // cols-(rows-1)/2)
            * spacing
        )

        points.append([x, y])

        svg.circle(
            x, y, 3.5,
            color,
            opacity=0.82,

            title=f"{name} feature {i}"
        )

    svg.text(
        cx,
        cy+rows*spacing/2+25,
        name,
        16, color
    )

    return np.asarray(points)


def weighted_readout(
    svg, cx, cy,
    W, title, color
):

    W = np.asarray(W)

    outputs, inputs = W.shape

    cols = 9
    rows = math.ceil(inputs/cols)

    input_points = np.array([
        [
            cx-105+(i%cols)*13,
            cy+(i//cols-(rows-1)/2)*13
        ]

        for i in range(inputs)
    ])

    output_points = np.array([
        [
            cx+145,
            cy+(i-(outputs-1)/2)*45
        ]

        for i in range(outputs)
    ])

    bound = max(
        float(np.abs(W).max()),
        1e-12
    )

    svg.text(
        cx, cy-105,
        title,
        21, color, bold=True
    )

    for action in range(outputs):

        for feature in range(inputs):

            weight = W[action, feature]

            if weight == 0:
                continue

            x1, y1 = input_points[feature]
            x2, y2 = output_points[action]

            sign_color = (
                CYAN if weight > 0 else RED
            )

            svg.path(
                f"M{x1} {y1} L{x2} {y2}",

                sign_color,

                width=(
                    0.4
                    + 1.2*abs(weight)/bound
                ),

                opacity=(
                    0.06
                    + 0.42*abs(weight)/bound
                ),

                style="learned",

                title=(
                    f"W[{action},{feature}] "
                    f"= {weight:.12g}"
                )
            )

    for i, (x, y) in enumerate(input_points):

        svg.circle(
            x, y, 3,
            color,
            title=f"Input feature {i}"
        )

    for i, (x, y) in enumerate(output_points):

        svg.circle(
            x, y, 10,
            BG, color,
            width=2,
            glow=True,

            title=f"Action {i}"
        )

        svg.text(
            x+20, y+5,
            str(i), 12, MUTED,
            anchor="start"
        )

    svg.text(
        cx, cy+120,
        f"Learned weights: {outputs}×{inputs}",
        16, MUTED
    )


def actions(svg, cx, cy):

    labels = ["NORTH", "EAST", "SOUTH", "WEST"]

    for i, label in enumerate(labels):

        y = cy + (i-1.5)*65

        svg.circle(
            cx, y, 14,
            BG, GOLD,
            width=2,
            glow=True
        )

        svg.circle(
            cx, y, 4, GOLD
        )

        svg.text(
            cx+26, y+6,
            label,
            15, WHITE,
            anchor="start"
        )


# ============================================================
# EXTRACT REAL COUPLING MATRICES
# ============================================================

def chronos_matrix(network):

    # CHRONOS ControlledNetwork stores
    # its row-normalized coupling as C.

    C = np.asarray(network.C)

    assert C.shape == (64, 64)

    return C.copy()


def equinox_matrix(network, reference_W):

    # Prefer the native implementation's stored W.
    #
    # When unavailable, use the exact reference
    # matrix supplied to its constructor.
    #
    # In that case the label explicitly identifies
    # it as the supplied matrix, not an effective
    # post-transformation coupling operator.

    native = getattr(
        network, "brain", None
    )

    if native is not None:

        W = getattr(native, "W", None)

        if W is not None:

            W = np.asarray(W)

            if W.shape == (64, 64):

                return (
                    W.copy(),
                    "Native stored W"
                )

    W = np.asarray(reference_W)

    assert W.shape == (64, 64)

    return (
        W.copy(),
        "Supplied reference W"
    )


def rate_retention(network):

    native = getattr(
        network, "brain", None
    )

    decay = getattr(
        native, "decay", None
    )

    if decay is not None:

        decay = np.asarray(decay)

        if decay.size == 1:

            return (
                f"α = {float(decay.item()):.5f}"
            )

    return "α = exp(−Δt/τ)"


# ============================================================
# THE THREE TRINITY POPULATIONS
# ============================================================

def draw_chronos(svg, x, y, radius, net):

    neural_core(
        svg, x, y, radius,

        "CHRONOS-128",

        chronos_matrix(net),

        CYAN,

        [
            "cᵢ ∈ ℝ²",
            "c̃ = D c + (I−D)[u + g C tanh(c)]",
            "c′ᵢ = R(ωᵢΔt)c̃ᵢ"
        ],

        layout="orbit",

        two_state=True,

        matrix_label="Normalized coupling C"
    )


def draw_equinox(
    svg, x, y, radius,
    net, W
):

    matrix, label = equinox_matrix(
        net, W
    )

    neural_core(
        svg, x, y, radius,

        "EQUINOX",

        matrix,

        PURPLE,

        [
            "zᵢ = xᵢ + iyᵢ ∈ ℂ",
            "żᵢ = (μ+iωᵢ)zᵢ − |zᵢ|²zᵢ + Fᵢ",
            "μ = −0.0085 | weak damping"
        ],

        layout="spiral",

        two_state=True,

        matrix_label=label
    )


def draw_rate(svg, x, y, radius, net):

    # RATE dynamics are independent leaky units.
    # Do not invent recurrent rate-unit edges.

    neural_core(
        svg, x, y, radius,

        "RATE — SENSORY STATE",

        np.zeros((64, 64)),

        BLUE,

        [
            "r′ = αr + (1−α)u",
            rate_retention(net)
        ],

        layout="spiral",

        self_dynamics=True,

        matrix_label="Inter-unit rate coupling"
    )


def draw_memory(
    svg, x, y, radius, memory
):

    neural_core(
        svg, x, y, radius,

        "RATE-S63 — ASSOCIATIVE MEMORY",

        memory.W,

        PINK,

        [
            "Mᵢᵢ = 0 | Storkey plasticity",
            "ΔMᵢⱼ = (aᵢaⱼ − aᵢhⱼᵢ − hᵢⱼaⱼ)/N",
            "a′ = sign(Ma + κa_cue)"
        ],

        layout="ring",

        learned=True,

        symmetric=True,

        matrix_label="Learned associative M"
    )


# ============================================================
# SVG 1 — FINAL TRINITY
# CONTEXT / SYNAPSE
# ============================================================

def render_trinity(homeo, seed, budget):

    W, _ = homeo.e6.ch.c2.build_reference(
        seed
    )

    patterns = homeo.p1.make_patterns(seed)

    # Actual PREDICTION memory preparation.
    # Not a randomly manufactured associative M.

    encoder, memory, familiar = (
        homeo.p1.prepare_memory(
            W, seed, patterns
        )
    )

    brain = homeo.e6.NeuralBackbone(
        W, seed
    )

    budget.check()

    svg = SVG(3200, 1880)

    svg.header(
        "T R I N I T Y",

        "CONTEXT / SYNAPSE — "
        "memory-mediated temporal and nonlinear computation"
    )

    svg.text(
        3100, 145,
        f"REFERENCE SEED {seed}",
        20, GOLD, anchor="end"
    )

    # --------------------------------------------------------
    # Signal pathways, drawn behind core populations
    # --------------------------------------------------------

    # Sensory input -> RATE
    svg.path(
        "M330 810 H425 V490 H500",
        BLUE, 3,
        arrow=True
    )

    # RATE -> encoder -> associative memory
    svg.path(
        "M680 680 V755",
        BLUE, 3,
        arrow=True
    )

    svg.path(
        "M680 855 V930",
        PINK, 3,
        arrow=True
    )

    # Memory -> contextual gate
    svg.path(
        "M860 1130 H960 V810 H1000",
        PINK, 3,
        arrow=True
    )

    # Encoded context can bypass reconstruction
    # when the gate rejects it.
    svg.path(
        "M830 805 H1000",
        BLUE, 2.5,
        arrow=True
    )

    # RATE-S gate -> CHRONOS and EQUINOX
    svg.path(
        "M1280 810 H1310 V490 H1380",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M1280 810 H1310 V1290 H1380",
        PURPLE, 3,
        arrow=True
    )

    # Oscillator outputs -> PCA
    svg.path(
        "M1740 490 H1860",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M1740 1290 H1860",
        PURPLE, 3,
        arrow=True
    )

    # PCA -> feature fusion
    svg.path(
        "M2090 490 H2180 V810 H2220",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M2090 1290 H2180 V810 H2220",
        PURPLE, 3,
        arrow=True
    )

    # Quadratic features -> learned prediction
    svg.path(
        "M2480 810 H2620",
        GOLD, 3,
        style="learned",
        arrow=True
    )

    svg.path(
        "M2880 810 H3010",
        GOLD, 3,
        arrow=True
    )

    # Experience-driven memory consolidation
    svg.path(
        "M530 805 H465 V1130 H500",
        PINK, 2.2,
        style="feedback",
        arrow=True
    )

    # Prediction feedback to online learner
    svg.path(
        "M3050 925 V1570 H2750 V880",
        GOLD, 2,
        style="feedback",
        arrow=True
    )

    # --------------------------------------------------------
    # External sensory input
    # --------------------------------------------------------

    svg.operation(
        190, 810,
        280, 150,

        "SENSORY INPUT",

        [
            "5 repeated observations",
            "64 bipolar components",
            "u ∈ {−1,+1}⁶⁴"
        ],

        BLUE
    )

    feature_cluster(
        svg, 190, 570,
        64, BLUE,
        "Sensory pattern",
        cols=8,
        spacing=17
    )

    # --------------------------------------------------------
    # RATE-S — actual unit-level representations
    # --------------------------------------------------------

    draw_rate(
        svg, 680, 490, 165,
        brain.rate
    )

    svg.operation(
        680, 805,
        300, 100,

        "ENCODER + CONTEXT",

        [
            f"Encoder W: {encoder.W.shape}",
            "Majority of 5 encoded cues"
        ],

        BLUE
    )

    draw_memory(
        svg, 680, 1130, 165,
        memory
    )

    svg.operation(
        1140, 810,
        280, 125,

        "FAMILIARITY GATE",

        [
            "cos(a, Ma) ≥ 0.8",
            "Context distance ≤ 0.125",
            "Accept recall or keep cue"
        ],

        PINK
    )

    # --------------------------------------------------------
    # CHRONOS and EQUINOX
    # --------------------------------------------------------

    draw_chronos(
        svg, 1560, 490, 165,
        brain.chronos
    )

    draw_equinox(
        svg, 1560, 1290, 165,
        brain.equinox, W
    )

    svg.operation(
        1975, 490,
        230, 100,

        "PCA / CHRONOS",

        [
            "128 → 12",
            "Standardize + whiten"
        ],

        CYAN
    )

    svg.operation(
        1975, 1290,
        230, 100,

        "PCA / EQUINOX",

        [
            "128 → 12",
            "Standardize + whiten"
        ],

        PURPLE
    )

    feature_cluster(
        svg, 1975, 610,
        12, CYAN,
        "Temporal components",
        cols=6,
        spacing=20
    )

    feature_cluster(
        svg, 1975, 1410,
        12, PURPLE,
        "Nonlinear components",
        cols=6,
        spacing=20
    )

    # --------------------------------------------------------
    # Quadratic fusion
    # --------------------------------------------------------

    svg.operation(
        2350, 810,
        260, 150,

        "QUADRATIC FUSION",

        [
            "v = [PCA(C), PCA(E)]",
            "24 + 300 = 324",
            "φ(v) = [v, vᵢvⱼ]"
        ],

        GREEN
    )

    feature_cluster(
        svg, 2350, 560,

        128,
        GREEN,

        "128 projected features",

        cols=16,
        spacing=12
    )

    svg.operation(
        2750, 810,
        260, 140,

        "PREDICTION HEAD",

        [
            "ŷ = Wᵀφ(v) + b",
            "Online RLS adaptation",
            "4 symbol scores"
        ],

        GOLD
    )

    for i in range(4):

        svg.circle(
            3050,
            810+(i-1.5)*40,
            9, GOLD,
            glow=True,
            title=f"Prediction class {i}"
        )

    svg.text(
        3050, 930,
        "OUTPUT", 17, GOLD
    )

    svg.text(
        2750, 1600,

        "Prediction error → online weight adaptation",

        17, GOLD
    )

    svg.text(
        1600, 1690,

        "CHRONOS and EQUINOX interact through "
        "quadratic cross terms, not direct recurrent synapses.",

        19, WHITE
    )

    svg.text(
        1600, 1725,

        "Core matrices and associative weights are instantiated "
        "from GENESIS; the prediction-head pathway is schematic.",

        16, MUTED
    )

    svg.legend(1810)

    svg.save("TRINITY.svg")


# ============================================================
# SVG 2 — AEON
# HOMEOSTASIS
# ============================================================

def render_aeon(
    homeo, seed, world_seed, budget
):

    calibration = homeo.calibrate(
        seed, budget
    )

    W, code, encoder, feature_map = (
        calibration
    )

    adam = homeo.ResidualADAM(
        seed,
        world_seed,
        "ADAM_TRINITY",
        calibration
    )

    print(
        "Reproducing AEON juvenile..."
    )

    juvenile = adam.advance(
        homeo.JUVENILE,
        True,
        budget
    )

    assert juvenile["age"] == homeo.JUVENILE

    print(
        "Reproducing adaptive adulthood..."
    )

    adult = adam.advance(
        homeo.ADULT,
        True,
        budget
    )

    print(
        "Adult lifespan:",
        adult["age"], "/", homeo.ADULT
    )

    original = adam.trial.adam.agent.brain

    original_W = np.asarray(
        original.network.W
    )

    svg = SVG(3400, 2520)

    svg.header(
        "A E O N",

        "HOMEOSTASIS — original survival pathway "
        "with heterogeneous residual cognition"
    )

    svg.text(
        3300, 145,

        f"SEED {seed} / WORLD {world_seed}",

        20, GOLD, anchor="end"
    )

    # --------------------------------------------------------
    # Original ADAM pathways
    # --------------------------------------------------------

    # Original sensory input -> original core
    svg.path(
        "M230 1110 H310 V420 H655",
        SILVER, 3,
        arrow=True
    )

    # Direct sensory bypass to base features
    svg.path(
        "M310 420 V270 H1310 V345",
        SILVER, 2,
        arrow=True
    )

    # Physiology -> base feature vector
    svg.path(
        "M1320 270 V345",
        SILVER, 2.5,
        arrow=True
    )

    svg.path(
        "M985 420 H1160",
        SILVER, 3,
        arrow=True
    )

    svg.path(
        "M1460 420 H1890",
        SILVER, 3,
        style="learned",
        arrow=True
    )

    # --------------------------------------------------------
    # Parallel TRINITY input
    # --------------------------------------------------------

    svg.path(
        "M230 1110 H350",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M590 1110 H615 V950 H655",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M615 1110 V1480 H655",
        PURPLE, 3,
        arrow=True
    )

    svg.path(
        "M615 1480 V2010 H655",
        BLUE, 3,
        arrow=True
    )

    # CHRONOS / EQUINOX -> PCA
    svg.path(
        "M985 950 H1180",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M985 1480 H1180",
        PURPLE, 3,
        arrow=True
    )

    # PCA outputs -> quadratic expansion
    svg.path(
        "M1420 950 H1490 V1215 H1560",
        CYAN, 3,
        arrow=True
    )

    svg.path(
        "M1420 1480 H1490 V1215 H1560",
        PURPLE, 3,
        arrow=True
    )

    # RATE -> code encoder -> associative memory
    svg.path(
        "M985 2010 H1070",
        BLUE, 3,
        arrow=True
    )

    svg.path(
        "M1250 2010 H1300",
        PINK, 3,
        arrow=True
    )

    # Associative recall -> gate and projection
    svg.path(
        "M1630 2010 H1720",
        PINK, 3,
        arrow=True
    )

    # Raw encoded representation bypass
    svg.path(
        "M1160 1960 V1780 H1810 V1960",
        BLUE, 2,
        arrow=True
    )

    svg.path(
        "M1810 1960 V1430 H1840",
        BLUE, 3,
        arrow=True
    )

    # Quadratic features -> integrated TRINITY
    svg.path(
        "M1840 1215 H1880 V1370",
        CYAN, 3,
        arrow=True
    )

    # Base features -> world model
    svg.path(
        "M1460 420 H1510 V840 H2050",
        SILVER, 2.5,
        arrow=True
    )

    # TRINITY features -> world model
    svg.path(
        "M2040 1370 H2070 V920",
        CYAN, 3,
        arrow=True
    )

    # World model -> action-conditioned features
    svg.path(
        "M2370 840 H2420 V1280",
        GOLD, 3,
        arrow=True
    )

    # TRINITY features -> residual readout
    svg.path(
        "M2040 1370 H2300",
        CYAN, 3,
        style="learned",
        arrow=True
    )

    # Original value -> final decision
    svg.path(
        "M2190 420 H2820 V1210",
        SILVER, 3,
        arrow=True
    )

    # Residual value -> final decision
    svg.path(
        "M2600 1370 H2680",
        GOLD, 3,
        arrow=True
    )

    svg.path(
        "M2960 1280 H3000 V1460",
        GOLD, 3,
        arrow=True
    )

    svg.path(
        "M3140 1510 H3210",
        GOLD, 3,
        arrow=True
    )

    # Learning feedback to original and residual readouts.
    svg.path(
        "M3080 1560 V2260 H2050 V570",
        PINK, 2,
        style="feedback",
        arrow=True
    )

    svg.path(
        "M2450 2260 V1510",
        PINK, 2,
        style="feedback",
        arrow=True
    )

    # Real experience updates world model.
    svg.path(
        "M3280 1640 V2340 H2210 V920",
        GOLD, 2,
        style="feedback",
        arrow=True
    )

    # Embodied interaction closes the loop.
    svg.path(
        "M3280 1640 V2395 H150 V1200",
        MUTED, 2.5,
        style="feedback",
        arrow=True
    )

    # --------------------------------------------------------
    # Sensory input
    # --------------------------------------------------------

    svg.operation(
        140, 1110,
        180, 180,

        "EDEN",

        [
            "4 food cues",
            "4 blocked cues",
            "1 constant",
            "Energy / body"
        ],

        SILVER
    )

    sensory_mapping(
        svg, 470, 1110,
        code.indices,
        code.signs
    )

    # --------------------------------------------------------
    # Original ADAM neural core
    # --------------------------------------------------------

    neural_core(
        svg,
        820, 420, 150,

        "ORIGINAL ADAM",

        original_W,

        SILVER,

        [
            "τₘ dVᵢ/dt = −(Vᵢ−Vrest) + RIᵢ",
            "J′ = decay(J) + W·spikes",
            "Threshold / reset / refractory"
        ],

        layout="spiral",

        matrix_label="Actual recurrent W"
    )

    svg.operation(
        1320, 270,
        260, 95,

        "PHYSIOLOGY",

        [
            "E/100, low energy,",
            "recent food"
        ],

        SILVER
    )

    svg.operation(
        1310, 420,
        300, 150,

        "ORIGINAL FEATURES",

        [
            "9 sensory values",
            "24 recurrent features",
            "3 physiological values"
        ],

        SILVER
    )

    weighted_readout(
        svg,
        2040, 420,

        adam.W,

        "ORIGINAL ACTION VALUE",

        SILVER
    )

    svg.text(
        2040, 600,
        "Q_A = W_A x_A",
        20, WHITE
    )

    # --------------------------------------------------------
    # All three TRINITY cores
    # --------------------------------------------------------

    draw_chronos(
        svg, 820, 950, 150,
        adam.brain.chronos
    )

    draw_equinox(
        svg, 820, 1480, 150,
        adam.brain.equinox, W
    )

    draw_rate(
        svg, 820, 2010, 150,
        adam.brain.rate
    )

    # --------------------------------------------------------
    # Oscillatory feature processing
    # --------------------------------------------------------

    svg.operation(
        1300, 950,
        240, 110,

        "CHRONOS PCA",

        [
            "128 → 8",
            "Frozen calibration"
        ],

        CYAN
    )

    svg.operation(
        1300, 1480,
        240, 110,

        "EQUINOX PCA",

        [
            "128 → 8",
            "Frozen calibration"
        ],

        PURPLE
    )

    svg.operation(
        1700, 1215,
        280, 150,

        "QUADRATIC EXPANSION",

        [
            "8 + 8 = 16",
            "16 + 136 = 152",
            "Projection + tanh → 48"
        ],

        GREEN
    )

    feature_cluster(
        svg, 1700, 1030,
        48, GREEN,

        "Oscillator features",

        cols=12,
        spacing=14
    )

    # --------------------------------------------------------
    # Actual associative memory
    # --------------------------------------------------------

    svg.operation(
        1160, 2010,
        180, 100,

        "RATE ENCODER",

        [
            "r → bipolar",
            "64 components"
        ],

        BLUE
    )

    draw_memory(
        svg, 1465, 2010, 145,
        adam.memory
    )

    svg.operation(
        1810, 2010,
        180, 100,

        "RECALL GATE",

        [
            "Accept / reject",
            "Projection → 16"
        ],

        PINK
    )

    svg.text(
        1480, 1760,

        "Original code bypass on rejected recall",

        16, BLUE
    )

    # --------------------------------------------------------
    # Integrated TRINITY feature vector
    # --------------------------------------------------------

    svg.operation(
        1940, 1370,
        200, 120,

        "TRINITY STATE",

        [
            "48 + 16 = 64",
            "z ∈ ℝ⁶⁴",
            "Bounded norm"
        ],

        CYAN
    )

    feature_cluster(
        svg, 1940, 1550,

        64,
        CYAN,

        "Integrated representation",

        cols=8,
        spacing=14
    )

    # --------------------------------------------------------
    # Predictive world model
    # --------------------------------------------------------

    svg.operation(
        2210, 840,
        320, 160,

        "ACTION WORLD MODEL",

        [
            "m = [x_A, z, 1] ∈ ℝ¹⁰¹",
            "Bₐ ∈ ℝ¹⁰¹ˣ¹⁰",
            "ŷₐ = Bₐᵀm",
            "RLS | ρ = 0.995"
        ],

        GOLD
    )

    # Visualize the four distinct action models.

    for i in range(4):

        feature_cluster(
            svg,
            2055+i*103,
            1030,

            10, GOLD,

            f"B{i}",

            cols=5,
            spacing=11
        )

    svg.text(
        2210, 1110,

        "Each predicts 9 sensory values + 1 reward",

        15, GOLD
    )

    # --------------------------------------------------------
    # Actual learned residual readout
    # --------------------------------------------------------

    weighted_readout(
        svg,
        2450, 1370,

        adam.V,

        "TRINITY RESIDUAL VALUE",

        CYAN
    )

    svg.text(
        2450, 1180,

        "fₐ = [z, clip(ŷₐ)/√10]",

        17, GOLD
    )

    svg.text(
        2450, 1535,

        "ΔQₐ = Vₐᵀfₐ",

        20, WHITE
    )

    # --------------------------------------------------------
    # Final action-value integration
    # --------------------------------------------------------

    svg.operation(
        2820, 1280,
        280, 140,

        "COMBINED VALUE",

        [
            "Q = Q_A + 0.5ΔQ",
            "Shared TD error δ",
            "4 action values"
        ],

        GOLD
    )

    svg.operation(
        3050, 1510,
        180, 100,

        "SOFTMAX",

        [
            "T = 0.10",
            "π = softmax(Q/T)"
        ],

        GOLD
    )

    actions(
        svg,
        3260, 1510
    )

    # --------------------------------------------------------
    # Learning equations
    # --------------------------------------------------------

    svg.lines(
        2790, 1880,

        [
            "TEMPORAL-DIFFERENCE LEARNING",

            "δ = r + γ Eπ[Q(s′,a′)] − Q(s,a)",

            "W_A ← W_A + αδx_A / max(1,||x_A||²)",

            "V ← V + αλδfₐ / max(1,||fₐ||²)",

            "α = 0.1 | γ = 0.95 | λ = 0.5"
        ],

        size=17,
        color=WHITE,
        spacing=32
    )

    svg.text(
        2500, 2230,

        "Shared TD error — modifies both action-value pathways",

        17, PINK
    )

    svg.text(
        2500, 2320,

        "Actual transition — updates the action-conditioned world model",

        17, GOLD
    )

    svg.text(
        1700, 2380,

        "Embodied feedback: action → environment → sensory experience",

        18, MUTED
    )

    svg.text(
        1700, 2430,

        "Actual reproduced numerical connectivity | "
        f"Adult lifespan: {adult['age']}/{homeo.ADULT}",

        17, WHITE
    )

    svg.legend(2480)

    svg.save("AEON.svg")


# ============================================================
# EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trinity-seed",
        type=int,
        default=172
    )

    parser.add_argument(
        "--adam-seed",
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

    homeo = load_module(
        "experiments/EDEN-0006B/experiment.py",
        "genesis_visual_architecture"
    )

    budget = homeo.p3.RuntimeBudget(
        args.seconds
    )

    print("\n=== GENESIS ARCHITECTURE ATLAS ===")

    print("\nGenerating final TRINITY...")

    render_trinity(
        homeo,
        args.trinity_seed,
        budget
    )

    print("\nGenerating AEON...")

    render_aeon(
        homeo,
        args.adam_seed,
        args.world,
        budget
    )

    print("\n=== COMPLETE ===")

    print(ROOT / "TRINITY.svg")
    print(ROOT / "AEON.svg")


if __name__ == "__main__":

    main()
