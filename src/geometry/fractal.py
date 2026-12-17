
import numpy as np


N = 64
DEGREE = 8

NEURONS = np.arange(N)

INHIBITORY = NEURONS % 4 == 3
EXCITATORY = ~INHIBITORY

ARCHITECTURES = (
    "random",
    "spatial",
    "modular",
    "fractal"
)


# ==========================================
# 1. RECURSIVE SPATIAL GEOMETRY
# ==========================================

def coordinates(r=1 / 3):

    if not 0 < r < 1:
        raise ValueError("Invalid scaling ratio")

    # Three-digit base-4 addresses.

    digits = np.array([

        [i // 16, (i // 4) % 4, i % 4]

        for i in range(N)
    ])

    xy = np.zeros((N, 2))

    for level in range(3):

        digit = digits[:, level]

        corners = np.column_stack([

            digit % 2,

            digit // 2
        ])

        xy += (
            (1 - r)
            * r ** level
            * corners
        )

    return xy


# ==========================================
# 2. RECURSIVE RECURRENT CONNECTIVITY
# ==========================================

def fractal_adjacency(seed):

    rng = np.random.default_rng(seed)

    A = np.zeros((N, N), dtype=bool)

    # Each four-neuron cluster contains:
    #
    # Cell types 0, 1, 2: excitatory
    # Cell type 3: inhibitory
    #
    # Each source connects to two neurons
    # of every target type.

    for a in range(4):

        middle = rng.permutation(
            [1, 2, 3]
        )

        distant = (

            rng.permutation([4, 8, 12])

            ^ rng.integers(
                0, 4, size=3
            )
        )

        masks = [

            (middle[0], distant[0]),

            (0, distant[1]),

            (0, middle[1]),

            (middle[2], distant[2])
        ]

        for offset, pair in enumerate(masks):

            b = (a + offset) % 4

            for group in range(16):

                source = 4 * group + a

                for mask in pair:

                    target_group = (
                        group ^ int(mask)
                    )

                    target = (
                        4 * target_group + b
                    )

                    A[target, source] = True

    return A


# ==========================================
# 3. DEGREE-PRESERVING REWIRING
# ==========================================

def rewire(
    adjacency,
    seed,
    mode,
    attempts=12000
):

    if mode not in (
        "random", "spatial", "modular"
    ):
        raise ValueError(mode)

    A = adjacency.copy()

    rng = np.random.default_rng(seed)

    blocks = []

    # Preserve source and target cell types
    # during every edge swap.

    for a in range(4):

        for b in range(4):

            target, source = np.where(

                A

                & (
                    NEURONS[None, :] % 4 == a
                )

                & (
                    NEURONS[:, None] % 4 == b
                )
            )

            blocks.append(

                np.column_stack([
                    source, target
                ])
            )

    xy = coordinates(r=0.5)

    distance = np.abs(

        xy[:, None, :]
        - xy[None, :, :]

    ).sum(axis=2)

    accepted = 0

    for _ in range(attempts):

        block = blocks[rng.integers(16)]

        i, j = rng.integers(
            len(block), size=2
        )

        s, t = block[i]
        u, v = block[j]

        # Existing edges:
        # s -> t
        # u -> v
        #
        # Proposed edges:
        # s -> v
        # u -> t

        if (
            s == u
            or t == v
            or s == v
            or u == t
            or A[v, s]
            or A[t, u]
        ):

            continue

        if mode == "modular":

            # Preserve large-region connectivity
            # for both sources and targets.

            flags = (

                s // 16 == t // 16,

                u // 16 == v // 16,

                s // 16 == v // 16,

                u // 16 == t // 16
            )

            if not all(
                flag == flags[0]
                for flag in flags
            ):

                continue

        if mode == "spatial":

            # Prefer shorter connections,
            # while retaining some long ones.

            delta = (

                distance[s, v]
                + distance[u, t]

                - distance[s, t]
                - distance[u, v]
            )

            if delta > 0:

                probability = np.exp(
                    -8.0 * delta
                )

                if rng.random() >= probability:

                    continue

        A[t, s] = False
        A[v, u] = False

        A[v, s] = True
        A[t, u] = True

        block[i, 1] = v
        block[j, 1] = t

        accepted += 1

    return A, accepted


# ==========================================
# 4. GRAPH CONNECTIVITY VALIDATION
# ==========================================

def strongly_connected(A):

    def reachable_count(M):

        visited = {0}
        stack = [0]

        while stack:

            source = stack.pop()

            targets = np.flatnonzero(
                M[:, source]
            )

            for target in targets:

                if target not in visited:

                    visited.add(target)
                    stack.append(target)

        return len(visited)

    return (

        reachable_count(A) == N

        and reachable_count(A.T) == N
    )


def validate(A):

    assert A.shape == (N, N)

    assert not np.any(np.diag(A))

    assert A.sum() == N * DEGREE

    # Every neuron receives eight inputs.

    assert np.all(
        A.sum(axis=1) == DEGREE
    )

    # Every neuron sends eight outputs.

    assert np.all(
        A.sum(axis=0) == DEGREE
    )

    assert np.all(

        A[:, EXCITATORY].sum(axis=1)
        == 6
    )

    assert np.all(

        A[:, INHIBITORY].sum(axis=1)
        == 2
    )

    assert strongly_connected(A)


# ==========================================
# 5. CONSTRUCT THE WEIGHTED NETWORK
# ==========================================

def build(
    seed,
    architecture,
    excitatory_weight=0.12,
    inhibitory_weight=-0.30
):

    A = fractal_adjacency(seed)

    accepted = 0

    if architecture in (
        "random",
        "spatial",
        "modular"
    ):

        A, accepted = rewire(
            A,
            seed + 500,
            architecture
        )

    elif architecture != "fractal":

        raise ValueError(architecture)

    validate(A)

    source_weights = np.where(

        INHIBITORY,

        inhibitory_weight,

        excitatory_weight
    )

    W = (
        A.astype(float)
        * source_weights[None, :]
    )

    assert np.allclose(

        W[:, EXCITATORY].sum(axis=1),

        6 * excitatory_weight
    )

    assert np.allclose(

        W[:, INHIBITORY].sum(axis=1),

        2 * inhibitory_weight
    )

    target, source = np.where(A)

    same_cluster = (
        target // 4 == source // 4
    )

    same_region = (
        target // 16 == source // 16
    )

    local = float(
        np.mean(same_cluster)
    )

    regional = float(np.mean(

        same_region & ~same_cluster
    ))

    distant = float(np.mean(
        ~same_region
    ))

    if architecture == "fractal":

        assert np.isclose(local, 2 / 8)
        assert np.isclose(regional, 3 / 8)
        assert np.isclose(distant, 3 / 8)

    if architecture == "modular":

        assert np.allclose(

            [
                A[
                    (NEURONS // 16 == i // 16),
                    i
                ].sum()

                for i in range(N)
            ],

            5
        )

    # Common reference coordinates for
    # comparing spatial connection lengths.

    common_xy = coordinates(r=0.5)

    edge_length = np.abs(

        common_xy[target]
        - common_xy[source]

    ).sum(axis=1)

    metadata = {

        "edges": int(A.sum()),

        "local_fraction": local,

        "regional_fraction": regional,

        "distant_fraction": distant,

        "mean_edge_length": float(
            edge_length.mean()
        ),

        "accepted_swaps": accepted
    }

    xy = coordinates(

        r=1 / 3
        if architecture == "fractal"
        else 0.5
    )

    return W, xy, metadata
