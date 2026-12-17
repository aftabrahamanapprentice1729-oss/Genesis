
import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from itertools import product
from pathlib import Path
from datetime import datetime
import argparse
import csv
import json
import time


# ============================================================
# PROJECT GENESIS
# MOBIUS-0002
# Complex geometric counterfactual cognition
# ============================================================

L, W = 8, 4

N = L * W
D = 2 * N

H = 4
GAMMA = 0.95

DELAYS = (1, 4, 8, 16, 32)

NAMES = (
    "RANDOM-O",
    "CYLINDER-C",
    "CYLINDER-X",
    "MOBIUS-C",
    "MOBIUS-X",
    "MOBIUS-NOPHASE",
)

PLANS = np.array(
    list(product((0, 1), repeat=H)),
    dtype=int,
)


# ============================================================
# 1. INVERTED MOBIUS EMBEDDING IN C^3
# ============================================================

def embedding():

    u, v = np.meshgrid(
        2 * np.pi * np.arange(L) / L,
        np.linspace(-0.45, 0.45, W),
        indexing="ij",
    )

    x = (1.5 + v * np.cos(u / 2)) * np.cos(u)
    y = (1.5 + v * np.cos(u / 2)) * np.sin(u)
    z = -v * np.sin(u / 2)

    p = np.stack(
        (x, y, z), -1
    ).reshape(N, 3)

    x, y, z = p.T

    return p + 1j * 0.35 * np.stack(
        (
            y + x * z / 3,
            z + x * y / 3,
            x + y * z / 3,
        ),
        -1,
    )


# ============================================================
# 2. COMPLEX GEOMETRIC NEURAL SUBSTRATE
# ============================================================

class Model:

    def __init__(self, name, seed):

        rng = np.random.default_rng(seed)

        self.name = name

        c = embedding()

        grid = np.arange(N).reshape(L, W)

        src = np.roll(grid, 1, axis=0)

        twisted = src.copy()
        twisted[0] = src[0, ::-1]

        self.src = (
            twisted
            if name.startswith("MOBIUS")
            else src
        ).ravel()

        if name == "RANDOM-O":
            self.src = rng.permutation(N)

        # Conjugating boundary.

        self.conj = np.zeros(N, bool)

        if name in (
            "MOBIUS-X",
            "CYLINDER-X",
            "MOBIUS-NOPHASE",
        ):
            self.conj[:W] = True

        # Same destination phase field across
        # topology controls.

        theta = np.angle(
            np.sum(
                c.conj() * c[twisted.ravel()],
                axis=1,
            )
        )

        self.phase = np.exp(1j * theta)

        if name == "MOBIUS-NOPHASE":
            self.phase[:] = 1

        # Orthogonal transverse mixing.
        # The mixing angle depends on C^3 distance.

        d = np.linalg.norm(
            c[grid[:, ::2].ravel()]
            - c[grid[:, 1::2].ravel()],
            axis=1,
        )

        angle = 0.12 * np.exp(-d * d)

        self.co = np.cos(angle)
        self.si = np.sin(angle)

        # Multiple memory timescales.

        self.ret = np.tile(
            [0.99, 0.94, 0.94, 0.99], L
        )

        # Identical localized input encoders.

        rng = np.random.default_rng(seed + 100)

        q, _ = np.linalg.qr(
            rng.normal(size=(2 * W, 5))
        )

        self.B = 0.85 * (
            q[:W] + 1j * q[W:]
        )

        # Matched quadratic feature map.

        idx = (
            np.arange(D)
            .reshape(2, L, W)
            .transpose(1, 0, 2)
            .reshape(L, 2 * W)
        )

        pairs = set()

        for i in range(L):
            for a in idx[i]:
                for b in idx[i]:
                    pairs.add(
                        tuple(sorted((a, b)))
                    )

        for j in (1, 2, 4):
            for a in idx[0]:
                for b in idx[j]:
                    pairs.add(
                        tuple(sorted((a, b)))
                    )

        self.ii, self.jj = np.array(
            sorted(pairs)
        ).T

        # Selected cubic interactions.

        self.port = idx[0]
        self.pinv = q.T / 0.85

        self.pi, self.pj = np.triu_indices(
            5, 1
        )

        self.past = idx[[1, 2]].ravel()

        # Verify transport orthogonality in
        # equivalent real coordinates.

        eye = np.eye(D)

        z = eye[:, :N] + 1j * eye[:, N:]

        y = self.transport(z)

        real = np.concatenate(
            (y.real, y.imag), axis=-1
        )

        self.orth_error = float(
            np.max(
                np.abs(real @ real.T - eye)
            )
        )

        assert self.orth_error < 1e-10, (
            "Transport is not orthogonal"
        )

    def transport(self, h):

        # Permutation: norm preserving.

        y = h[..., self.src].copy()

        # Complex conjugation: real orthogonal.

        y[..., self.conj] = (
            y[..., self.conj].conj()
        )

        # Phase rotation: norm preserving.

        y *= self.phase

        # Transverse Givens rotations:
        # norm preserving.

        a = y[..., ::2].copy()
        b = y[..., 1::2].copy()

        y[..., ::2] = (
            self.co * a - self.si * b
        )

        y[..., 1::2] = (
            self.si * a + self.co * b
        )

        return y

    def step(self, h, x, a):

        x = np.asarray(x)

        a = np.broadcast_to(
            a, x.shape[:-1]
        )

        inp = 2 * np.concatenate(
            (x, a[..., None]),
            axis=-1,
        ) - 1

        # Controlled decay after orthogonal transport.

        y = self.ret * self.transport(h)

        # Localized write gate.

        y[..., :W] = (
            0.35 * y[..., :W]
            + inp @ self.B.T
        )

        # Amplitude regulation.
        # No unnecessary tanh at every transport step.

        return y / np.maximum(
            1, np.abs(y) / 3
        )

    def feat(self, h):

        z = np.concatenate(
            (h.real, h.imag),
            axis=-1,
        )

        local = (
            z[..., self.port] @ self.pinv.T
        )

        cubic = (
            local[..., self.pi, None]
            * local[..., self.pj, None]
            * z[..., None, self.past]
        ).reshape(z.shape[:-1] + (-1,))

        return np.concatenate(
            (
                np.ones(z.shape[:-1] + (1,)),
                z,
                z[..., self.ii]
                * z[..., self.jj],
                cubic,
            ),
            axis=-1,
        )

    def zero(self):

        return np.zeros(N, complex)


# ============================================================
# 3. ACTION-DEPENDENT NONLINEAR WORLD
# ============================================================

def transition(x, p, q, a):

    a = np.asarray(a, dtype=int)

    return np.stack(
        (
            x[..., 1] ^ q[..., 0],

            x[..., 0] ^ p[..., 2] ^ a,

            x[..., 1] ^ a,

            x[..., 0] ^ q[..., 1] ^ a,
        ),
        axis=-1,
    )


def reward(y, a):

    # Resource benefit - hazard cost - action cost.

    return (
        2 * y[..., 2]
        - 3 * y[..., 3]
        - 0.15 * a
    )


def episodes(seed, n, length, iid=False):

    rng = np.random.default_rng(seed)

    out = []

    for _ in range(n):

        x = rng.integers(
            0, 2, size=(length + 3, 4)
        )

        a = rng.integers(
            0, 2, size=length + 2
        )

        if not iid:

            for t in range(2, length + 2):

                x[t + 1] = transition(
                    x[t],
                    x[t - 1],
                    x[t - 2],
                    a[t],
                )

        out.append((x, a))

    return out


# ============================================================
# 4. LEARNING
# ============================================================

def fit(X, Y, weights=None):

    X = np.asarray(X, float)
    Y = np.asarray(Y, float)

    if weights is None:
        weights = np.ones(len(X))

    # Normalized weighted ridge regression.

    s = np.sqrt(
        weights / np.sum(weights)
    )

    A = X * s[:, None]

    b = Y * s.reshape(
        (-1,) + (1,) * (Y.ndim - 1)
    )

    reg = 0.0003 * np.eye(X.shape[1])

    reg[0, 0] = 0

    return np.linalg.solve(
        A.T @ A + reg,
        A.T @ b,
    )


def collect(m, eps, iid=False):

    F = []
    Y = []
    C = []
    anchors = []

    for x, a in eps:

        h = m.zero()

        for t in range(2, len(a)):

            pre = h.copy()

            h = m.step(h, x[t], a[t])

            if t < 34:
                continue

            F.append(m.feat(h))

            if iid:

                Y.append([
                    x[t - d, 0]
                    for d in DELAYS
                ])

                C.append(
                    x[t, 0] ^ x[t - 4, 1]
                )

            else:

                Y.append(x[t + 1])

                if (
                    t % 12 == 0
                    and t + H < len(x)
                ):

                    anchors.append((
                        pre,
                        x[t],
                        x[t - 1],
                        x[t - 2],
                        x[t + 1:t + H + 1],
                        a[t:t + H],
                    ))

    return (
        np.asarray(F),
        np.asarray(Y),
        np.asarray(C),
        anchors,
    )


def bits(y):

    return (y >= 0.5).astype(int)


def acc(y, t):

    return 100 * float(
        np.mean(bits(y) == t)
    )


# ============================================================
# 5. PARALLEL COUNTERFACTUAL TIMELINES
# ============================================================

def roll(m, world, h, x, plans):

    # Every hypothetical timeline starts
    # from an independent copy of the present.

    h = np.repeat(
        h[None, :],
        len(plans),
        axis=0,
    )

    x = np.repeat(
        x[None, :],
        len(plans),
        axis=0,
    )

    scores = np.zeros(len(plans))

    predictions = []

    for k in range(plans.shape[1]):

        a = plans[:, k]

        h = m.step(h, x, a)

        prob = np.clip(
            m.feat(h) @ world,
            0,
            1,
        )

        scores += (
            GAMMA ** k * reward(prob, a)
        )

        # Internally predicted next observation.
        # No actual future observation is supplied.

        x = bits(prob)

        predictions.append(x.copy())

    return (
        scores,
        np.stack(predictions, axis=1),
    )


# ============================================================
# 6. ORACLE EVALUATION
# ============================================================

def truth(x, p, q, plans):

    x, p, q = [
        np.repeat(
            z[None, :],
            len(plans),
            axis=0,
        )
        for z in (x, p, q)
    ]

    score = np.zeros(len(plans))

    for k in range(plans.shape[1]):

        a = plans[:, k]

        y = transition(x, p, q, a)

        score += (
            GAMMA ** k * reward(y, a)
        )

        q, p, x = p, x, y

    return score


def action_regret(scores, a):

    return float(
        scores.max()
        - scores[PLANS[:, 0] == a].max()
    )


def policy_feat(m, h, x):

    return m.feat(
        m.step(h, x, 0)
    )


# ============================================================
# 7. COMPLETE COGNITIVE ASSESSMENT
# ============================================================

def run(name, seed, train, test, mt, me):

    start = time.perf_counter()

    m = Model(name, seed)

    # Train the world model.

    X, Y, _, ta = collect(m, train)

    T, Z, _, ea = collect(m, test)

    world = fit(X, Y)

    # Independent IID memory assessment.
    # Prevent exploiting environmental correlations
    # as a substitute for genuine delayed recall.

    X, Y, C, _ = collect(m, mt, True)

    Tm, Zm, Cm, _ = collect(m, me, True)

    mem = fit(X, Y)
    logic = fit(X, C)

    recall = 100 * np.mean(
        bits(Tm @ mem) == Zm,
        axis=0,
    )

    # ========================================================
    # 8. DREAM LEARNING
    # ========================================================

    rng = np.random.default_rng(seed + 400)

    order = rng.permutation(len(ta))

    real_ids = order[
        :min(32, len(ta) // 2)
    ]

    dream_ids = order[
        len(real_ids):len(real_ids) + 48
    ]

    rx, ry = [], []
    dx, dy = [], []

    # Small amount of genuine policy supervision.

    for i in real_ids:

        h, x, p, q, *_ = ta[i]

        s = truth(x, p, q, PLANS)

        rx.append(policy_feat(m, h, x))

        ry.append(
            PLANS[np.argmax(s), 0]
        )

    # Generate new situations internally.

    for i in dream_ids:

        h, x, *_ = ta[i]

        h = h.copy()
        x = x.copy()

        for _ in range(3):

            a = int(rng.integers(2))

            h = m.step(h, x, a)

            x = bits(
                m.feat(h) @ world
            )

            s, _ = roll(
                m, world, h, x, PLANS
            )

            best = [
                s[PLANS[:, 0] == a].max()
                for a in (0, 1)
            ]

            # Filter weak synthetic decisions.

            if abs(best[0] - best[1]) >= 0.1:

                dx.append(
                    policy_feat(m, h, x)
                )

                dy.append(
                    int(best[1] > best[0])
                )

    few = fit(rx, ry)

    if dx:

        dream = fit(
            np.concatenate((rx, dx)),
            np.concatenate((ry, dy)),
            np.r_[
                np.ones(len(rx)),
                np.full(len(dx), 0.25),
            ],
        )

    else:

        dream = few

    # ========================================================
    # 9. TIMELINE SELECTION AND IMAGINATION
    # ========================================================

    stats = []
    imag = []
    errors = []

    for h, x, p, q, target, actions in ea:

        # Model evaluates possible futures.

        pred, _ = roll(
            m, world, h, x, PLANS
        )

        # Actual counterfactual outcomes.

        actual = truth(x, p, q, PLANS)

        j = int(np.argmax(pred))

        a = int(PLANS[j, 0])

        # Greedy one-step baseline.

        greedy = int(
            np.argmax(
                roll(
                    m,
                    world,
                    h,
                    x,
                    np.array([[0], [1]]),
                )[0]
            )
        )

        f = policy_feat(m, h, x)

        _, yp = roll(
            m,
            world,
            h,
            x,
            actions[None, :],
        )

        imag.append(yp[0] == target)

        errors.append(
            np.mean(np.abs(pred - actual))
        )

        stats.append([
            actual[j],

            actual.max(),

            actual.max() - actual[j],

            action_regret(actual, a),

            action_regret(actual, greedy),

            action_regret(
                actual,
                int(bits(f @ few)),
            ),

            action_regret(
                actual,
                int(bits(f @ dream)),
            ),

            action_regret(
                actual,
                int(rng.integers(2)),
            ),
        ])

    s = np.mean(stats, axis=0)

    im = 100 * np.mean(
        imag, axis=(0, 2)
    )

    # ========================================================
    # 10. CLOSED-LOOP SURVIVAL
    # ========================================================

    closed = {}

    for mode in (
        "planner",
        "greedy",
        "random",
        "oracle",
    ):

        rewards = []
        safe = []

        anchors = ea[
            ::max(1, len(ea) // 8)
        ][:8]

        for h, x, p, q, *_ in anchors:

            h, x, p, q = [
                z.copy()
                for z in (h, x, p, q)
            ]

            for _ in range(20):

                if mode == "oracle":

                    a = int(
                        PLANS[
                            np.argmax(
                                truth(x, p, q, PLANS)
                            ),
                            0,
                        ]
                    )

                elif mode == "random":

                    a = int(rng.integers(2))

                elif mode == "greedy":

                    a = int(
                        np.argmax(
                            roll(
                                m,
                                world,
                                h,
                                x,
                                np.array([[0], [1]]),
                            )[0]
                        )
                    )

                else:

                    a = int(
                        PLANS[
                            np.argmax(
                                roll(
                                    m,
                                    world,
                                    h,
                                    x,
                                    PLANS,
                                )[0]
                            ),
                            0,
                        ]
                    )

                # Only the selected action
                # affects the real environment.

                y = transition(x, p, q, a)

                rewards.append(reward(y, a))
                safe.append(1 - y[3])

                h = m.step(h, x, a)

                q, p, x = p, x, y

        closed[mode + "_reward"] = float(
            np.mean(rewards)
        )

        closed[mode + "_safe"] = (
            100 * float(np.mean(safe))
        )

    # ========================================================
    # 11. METRICS
    # ========================================================

    row = dict(

        architecture=name,

        seed=seed,

        orth_error=m.orth_error,

        prediction=acc(T @ world, Z),

        memory_mean=float(recall.mean()),

        cognition=acc(Tm @ logic, Cm),

        imagination_4=float(im[-1]),

        plan_reward=s[0],

        oracle_reward=s[1],

        plan_regret=s[2],

        first_regret=s[3],

        greedy_regret=s[4],

        few_regret=s[5],

        dream_regret=s[6],

        random_regret=s[7],

        dream_gain=s[5] - s[6],

        branch_mae=float(np.mean(errors)),

        dream_samples=len(dx),

        seconds=time.perf_counter() - start,
    )

    row.update({
        f"memory_{d}": float(v)
        for d, v in zip(DELAYS, recall)
    })

    row.update(closed)

    assert all(
        np.isfinite(v)
        for k, v in row.items()
        if k != "architecture"
    )

    return row


# ============================================================
# 12. EXPERIMENT RUNNER
# ============================================================

def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--seeds", type=int, default=3
    )

    p.add_argument(
        "--start-seed", type=int, default=1
    )

    p.add_argument(
        "--train", type=int, default=32
    )

    p.add_argument(
        "--test", type=int, default=12
    )

    p.add_argument(
        "--length", type=int, default=96
    )

    a = p.parse_args()

    assert (
        a.seeds >= 1
        and a.train >= 8
        and a.test >= 2
        and a.length >= 80
    )

    rows = []

    print("\nPROJECT GENESIS — MOBIUS-0002")
    print("=" * 80)
    print("Complex neurons:", N)
    print("Real scalar states:", D)
    print("Planning horizon:", H)
    print("Alternative futures:", len(PLANS))
    print("=" * 80)

    for seed in range(
        a.start_seed,
        a.start_seed + a.seeds,
    ):

        b = seed * 100000

        datasets = [

            episodes(
                b + 1000,
                a.train,
                a.length,
            ),

            episodes(
                b + 20000,
                a.test,
                a.length,
            ),

            episodes(
                b + 40000,
                a.train,
                a.length,
                True,
            ),

            episodes(
                b + 60000,
                a.test,
                a.length,
                True,
            ),
        ]

        for name in NAMES:

            r = run(name, seed, *datasets)

            rows.append(r)

            print(
                f"{name:15} "
                f"seed={seed} "
                f"MEM={r['memory_mean']:.2f} "
                f"PRED={r['prediction']:.2f} "
                f"COG={r['cognition']:.2f} "
                f"PLAN_REG={r['first_regret']:.3f} "
                f"DREAM_GAIN={r['dream_gain']:+.3f} "
                f"SURV={r['planner_safe']:.2f}",
                flush=True,
            )

    summary = []

    for name in NAMES:

        subset = [
            r for r in rows
            if r["architecture"] == name
        ]

        summary.append(
            dict(
                architecture=name,

                **{
                    k: float(
                        np.mean([
                            r[k] for r in subset
                        ])
                    )
                    for k in rows[0]
                    if k not in (
                        "architecture",
                        "seed",
                    )
                },
            )
        )

    out = (
        Path("results/MOBIUS-0002")
        / datetime.now().strftime(
            "%Y%m%d-%H%M%S-%f"
        )
    )

    out.mkdir(parents=True)

    for file, data in [
        ("metrics.csv", rows),
        ("summary.csv", summary),
    ]:

        with open(
            out / file, "w", newline=""
        ) as f:

            w = csv.DictWriter(
                f,
                fieldnames=list(data[0]),
            )

            w.writeheader()
            w.writerows(data)

    pairs = []

    for name in NAMES:

        if name == "MOBIUS-X":
            continue

        for k in rows[0]:

            if k in (
                "architecture", "seed"
            ):
                continue

            x = [
                r[k] for r in rows
                if r["architecture"] == "MOBIUS-X"
            ]

            y = [
                r[k] for r in rows
                if r["architecture"] == name
            ]

            delta = np.asarray(x) - np.asarray(y)

            pairs.append(
                dict(
                    control=name,
                    metric=k,
                    mean_delta=float(delta.mean()),
                    std_delta=float(delta.std()),
                    seeds=len(delta),
                )
            )

    with open(
        out / "paired_comparisons.csv",
        "w",
        newline="",
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(pairs[0]),
        )

        w.writeheader()
        w.writerows(pairs)

    (out / "config.json").write_text(
        json.dumps(
            dict(
                args=vars(a),
                nodes=N,
                horizon=H,
                gamma=GAMMA,
                development_seed=0,
            ),
            indent=2,
        )
    )

    print("\nAGGREGATE RESULTS")
    print("=" * 80)

    for r in summary:

        print(
            f"{r['architecture']:15} | "
            f"MEM={r['memory_mean']:.2f} | "
            f"PRED={r['prediction']:.2f} | "
            f"COG={r['cognition']:.2f} | "
            f"IMAG={r['imagination_4']:.2f} | "
            f"REG={r['first_regret']:.3f} | "
            f"DREAM={r['dream_gain']:+.3f} | "
            f"REWARD={r['planner_reward']:.3f}"
        )

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
