
"""
PROJECT GENESIS
DREAM-0004B — ONEIROS: Consolidation

Representation ablation
Probability calibration
Imagination dosage
Distribution-shift evaluation

Permanent architectures and persistent checkpoints.
No neural-core modifications.
"""

from pathlib import Path
from copy import deepcopy
from datetime import datetime
from functools import lru_cache

import argparse
import csv
import hashlib
import json
import sys
import time

import numpy as np


# =====================================================
# 1. PERMANENT ARCHITECTURES
# =====================================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

from src.architectures import aeon, trinity
from src.checkpointing import load
from src.checkpointing.checkpoint import state_digest


PATHS = {
    'AEON': (
        ROOT / 'checkpoints/aeon'
        / 'juvenile_seed46_world47000.gcp'
    ),

    'TRINITY': (
        ROOT / 'checkpoints/trinity'
        / 'synapse_seed172_train1200.gcp'
    )
}

H, PROMPT, GAMMA, SLIP = 4, 5, .95, .20

REPS = (
    'QUAD32',
    'QUAD_FULL',
    'NATIVE_FULL'
)

DOSES = (.5, 1., 2., 4.)

TEMPS = (1., .5, .75, 1.25, 1.5, 2.)


def sha(p):
    return hashlib.sha256(
        p.read_bytes()
    ).hexdigest()


# =====================================================
# 2. STOCHASTIC ENVIRONMENT
# =====================================================

def transition(h, a, u, slip=SLIP):

    return (
        h[-1] + h[-3] + 1
        + 2*a + int(u < slip)
    ) % 4


def reward(s):

    return float(s == 0)


# =====================================================
# 3. NUMERICAL UTILITIES
# =====================================================

def ridge(X, Y, lam):

    # Centered ridge regression.
    # The intercept is not regularized.
    # Use the dual system when cheaper.

    X, Y = np.asarray(X), np.asarray(Y)

    mx, my = X.mean(0), Y.mean(0)

    x, y = X-mx, Y-my

    n, d = x.shape

    if n < d:

        W = x.T @ np.linalg.solve(
            x @ x.T + n*lam*np.eye(n),
            y
        )

    else:

        W = np.linalg.solve(
            x.T @ x + n*lam*np.eye(d),
            x.T @ y
        )

    return np.concatenate((
        W,
        np.expand_dims(my-mx@W, 0)
    ), axis=0)


def norm(x, mu, sd):

    return np.clip(
        (np.atleast_2d(x)-mu)/sd,
        -8, 8
    )


def stats(x):

    return (
        x.mean(0),
        np.where(
            x.std(0) > 1e-6,
            x.std(0),
            1.
        )
    )


def bias(x):

    return np.c_[
        x,
        np.ones(len(x))
    ]


# =====================================================
# 4. NATIVE NEURAL INTERFACE
# =====================================================

class Probe:

    def __init__(self, name, brain, perm):

        self.name = name
        self.o = deepcopy(brain)
        self.perm = perm

        self.before = self.protected()

    def protected(self):

        o = self.o

        if self.name == 'AEON':

            return deepcopy((
                o.W,
                o.V,
                o.world_model.W,
                o.world_model.P,
                o.memory.W,
                o.encoder.W,
                o.memory.writes,

                # Protect original ADAM SNN.

                o.trial.adam.agent.brain.network.W,

                o.trial.adam.agent.brain.network.v_threshold,

                {
                    k: v
                    for k, v in vars(o.world).items()
                    if k != 'rng'
                },

                o.world.rng.bit_generator.state,

                o.trial.rng.bit_generator.state
            ))

        return deepcopy((
            o.memory.W,
            o.encoder.W,
            o.learner.W,
            o.learner.P,
            o.memory.writes
        ))

    def verify(self):

        for a, b in zip(
            self.before,
            self.protected()
        ):

            if isinstance(a, np.ndarray):

                np.testing.assert_array_equal(a, b)

            else:

                assert a == b

    def observe(self, s):

        o = self.o

        if self.name == 'TRINITY':

            # Preserve serial sensory processing.

            r = o.observe(
                np.repeat(
                    o.patterns[self.perm[s]][None],
                    5,
                    axis=0
                )
            )

            C, E = r['C'], r['E']

            pc, pe = o.pca_c, o.pca_e

            native = r['features'][:-1]

        else:

            # Preserve parallel sensory processing.

            obs = np.zeros(9)

            obs[self.perm[s]] = obs[8] = 1.

            o.trial.observation = obs.copy()

            o.trial.x = o.trial.adam.features(
                obs,
                o.world.energy
            )

            o.observe(False)

            C, E = o.C, o.E

            pc, pe = (
                o.feature_map.pca_c,
                o.feature_map.pca_e
            )

            native = np.r_[
                o.trial.x,
                o.z
            ]

        p = np.r_[
            pc.transform(C[None])[0],
            pe.transform(E[None])[0]
        ]

        assert np.isfinite(p).all()
        assert np.isfinite(native).all()

        return p.copy(), native.copy()


# =====================================================
# 5. SHARED COMPUTATION
# =====================================================

class Cache:

    """
    Share neural states only when their complete
    sensory histories are identical.

    Different histories receive independent copies.
    """

    def __init__(
        self,
        name,
        brain,
        perm,
        prompt,
        budget
    ):

        self.budget = budget

        b = Probe(name, brain, perm)

        for s in prompt:

            f = b.observe(s)

        b.verify()

        self.states = {
            tuple(prompt): (b, f)
        }

    def at(self, h):

        h = tuple(h)

        if h not in self.states:

            self.budget.check()

            b = deepcopy(
                self.at(h[:-1])[0]
            )

            f = b.observe(h[-1])

            b.verify()

            self.states[h] = (b, f)

        return self.states[h]

    def real(
        self,
        prompt,
        actions,
        noise,
        slip=SLIP
    ):

        h = list(prompt)

        p, n = self.at(h)[1]

        rows = []

        for t, (a, u) in enumerate(
            zip(actions, noise)
        ):

            s = transition(
                h, int(a), u, slip
            )

            h.append(s)

            q, m = self.at(h)[1]

            rows.append((
                t, p, int(a), s,
                reward(s), q, n, m
            ))

            p, n = q, m

        return rows


# =====================================================
# 6. LEARNED WORLD MODEL
# =====================================================

class Model:

    def __init__(self, rows):

        P = np.stack([r[1] for r in rows])
        Q = np.stack([r[5] for r in rows])
        N = np.stack([r[6] for r in rows])

        A, S, R = (
            np.array([r[i] for r in rows])
            for i in (2, 3, 4)
        )

        self.mu, self.sd = stats(P)

        Z, T = self.encode(P), self.encode(Q)

        self.fm, self.fs = stats(
            trinity.quadratic_features(Z)
        )

        F = self.features(Z)

        _, _, vt = np.linalg.svd(
            F,
            full_matrices=False
        )

        self.vproj = vt[:32].T

        assert self.vproj.shape[1] == 32

        self.nm, self.ns = stats(N)

        # Future-symbol prediction.

        self.symbol = np.stack([
            ridge(
                F[A == a],
                np.eye(4)[S[A == a]],
                .02
            )
            for a in range(2)
        ])

        # Conditional latent dynamics.

        self.dynamics = []

        self.rewards = np.array([
            R[S == s].mean()
            for s in range(4)
        ])

        for s in range(4):

            assert (S == s).sum() > 10

            self.dynamics.append(
                ridge(
                    Z[S == s],
                    T[S == s],
                    .001
                )
            )

        self.temp = 1.

    def encode(self, p):

        return (p-self.mu)/self.sd

    def features(self, z):

        return norm(
            trinity.quadratic_features(
                np.atleast_2d(z)
            ),

            self.fm,
            self.fs
        )

    def vf(self, z, n, rep):

        if rep == 'NATIVE_FULL':

            return norm(
                n,
                self.nm,
                self.ns
            )

        f = self.features(z)

        if rep == 'QUAD32':

            return f @ self.vproj

        return f

    def probs(self, z, a, temp=1.):

        scores = (
            bias(self.features(z))[0]
            @ self.symbol[a]
        )

        p = np.maximum(
            scores, 1e-6
        ) ** (1/temp)

        return p/p.sum()

    def advance(self, z, s):

        v = np.r_[z, 1.] @ self.dynamics[s]

        assert np.isfinite(v).all()

        return (
            np.clip(v, -8, 8),

            int((abs(v) > 8).sum())
        )

    def save(self, path):

        np.savez_compressed(
            path,

            mu=self.mu,
            sd=self.sd,

            fm=self.fm,
            fs=self.fs,

            nm=self.nm,
            ns=self.ns,

            vproj=self.vproj,

            symbol=self.symbol,

            dynamics=np.stack(self.dynamics),

            rewards=self.rewards,

            temp=self.temp
        )


def encode(model, rows):

    return [
        (
            t,
            model.encode(p),
            a,
            r,
            model.encode(q),
            n,
            m
        )

        for t, p, a, s, r, q, n, m in rows
    ]


# =====================================================
# 7. IMAGINATION
# =====================================================

def dream(
    model,
    p,
    actions,
    uniforms,
    temp
):

    z = model.encode(p)

    rows = []

    clips = 0

    for t, (a, u) in enumerate(
        zip(actions, uniforms)
    ):

        a = int(a)

        prob = model.probs(
            z, a, temp
        )

        # Shared uniform random numbers allow
        # matched raw/calibrated comparisons.

        s = min(
            3,

            int(
                np.searchsorted(
                    np.cumsum(prob),
                    u,
                    side='right'
                )
            )
        )

        q, c = model.advance(z, s)

        clips += c

        # Native ADAM/RATE activity is NOT fabricated.

        rows.append((
            t,
            z,
            a,
            model.rewards[s],
            q,
            None,
            None
        ))

        z = q

    return rows, clips


def brier(model, rows, temp):

    return float(np.mean([

        np.sum((
            model.probs(
                model.encode(p), a, temp
            )
            - np.eye(4)[s]
        )**2)

        for t, p, a, s, r, q, n, m in rows
    ]))


# =====================================================
# 8. OFFLINE VALUE LEARNING
# =====================================================

def fit_policy(model, rows, rep):

    W = [None] * H

    for t in reversed(range(H)):

        b = [
            r for r in rows
            if r[0] == t
        ]

        z = np.stack([r[1] for r in b])

        a = np.array([r[2] for r in b])

        y = np.array([r[3] for r in b])

        n = (
            np.stack([r[5] for r in b])
            if rep == 'NATIVE_FULL'
            else None
        )

        F = model.vf(z, n, rep)

        if t+1 < H:

            q = np.stack([r[4] for r in b])

            m = (
                np.stack([r[6] for r in b])
                if rep == 'NATIVE_FULL'
                else None
            )

            v = (
                bias(model.vf(q, m, rep))
                @ W[t+1].T
            )

            y += GAMMA * np.clip(
                v, 0, H-t-1
            ).max(1)

        W[t] = np.stack([

            ridge(
                F[a == k],
                y[a == k],
                .03
            )

            for k in range(2)
        ])

    W = np.stack(W)

    assert np.isfinite(W).all()

    return W


# =====================================================
# 9. FROZEN REAL-WORLD EVALUATION
# =====================================================

def evaluate(
    cache,
    model,
    W,
    rep,
    prompt,
    noise,
    slip
):

    h = list(prompt)

    ret = total = 0.

    for t, u in enumerate(noise):

        p, n = cache.at(h)[1]

        f = bias(
            model.vf(
                model.encode(p),
                n,
                rep
            )
        )[0]

        a = int(
            np.argmax(W[t] @ f)
        )

        s = transition(h, a, u, slip)

        h.append(s)

        r = reward(s)

        ret += GAMMA**t * r

        total += r

    return ret, total


# =====================================================
# 10. MATHEMATICAL CONTROLS
# =====================================================

def history_policy(prompts, actions, noise):

    counts = np.ones(
        (4, 4, 4, 2, 4)
    ) * .1

    rs, rn = np.zeros(4), np.zeros(4)

    for h, aa, uu in zip(
        prompts, actions, noise
    ):

        h = list(h)

        for a, u in zip(aa, uu):

            s = transition(h, int(a), u)

            counts[(*h[-3:], a, s)] += 1

            rs[s] += reward(s)

            rn[s] += 1

            h.append(s)

    assert (rn > 0).all()

    rs /= rn

    prob = counts / counts.sum(
        -1, keepdims=True
    )

    V = np.zeros((4, 4, 4))

    policy = np.zeros(
        (H, 4, 4, 4),
        int
    )

    for t in reversed(range(H)):

        Q = np.zeros((4, 4, 4, 2))

        for i, j, k, a in np.ndindex(
            4, 4, 4, 2
        ):

            Q[i, j, k, a] = sum(

                prob[i, j, k, a, s]

                * (
                    rs[s]
                    + GAMMA*V[j, k, s]
                )

                for s in range(4)
            )

        policy[t] = Q.argmax(-1)

        V = Q.max(-1)

    return policy


@lru_cache(None)
def oracle(h, t, slip):

    if t == H:

        return 0., 0

    v = []

    for a in range(2):

        q = 0.

        for u, p in (
            (0., slip),
            (1., 1-slip)
        ):

            s = transition(h, a, u, slip)

            q += p * (

                reward(s)

                + GAMMA * oracle(
                    (*h[1:], s),
                    t+1,
                    slip
                )[0]
            )

        v.append(q)

    return max(v), int(np.argmax(v))


# =====================================================
# 11. RESULT UTILITIES
# =====================================================

def write(path, rows):

    if not rows:

        return

    tmp = path.with_suffix('.tmp')

    with tmp.open('w', newline='') as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        w.writeheader()

        w.writerows(rows)

    tmp.replace(path)


def aggregate(rows, keys):

    g = {}

    for r in rows:

        key = tuple(r[k] for k in keys)

        g.setdefault(key, []).append(r)

    return [

        dict(
            zip(keys, k),

            return_mean=float(np.mean([
                r['return_'] for r in v
            ])),

            reward_mean=float(np.mean([
                r['reward'] for r in v
            ])),

            episodes=len(v)
        )

        for k, v in sorted(g.items())
    ]


# =====================================================
# 12. ONE COMPLETE TASK-DATA SEED
# =====================================================

def run_seed(
    seed,
    brains,
    n,
    nv,
    ne,
    budget
):

    rng = np.random.default_rng(seed)

    perm = rng.permutation(4)

    def data(k):

        return (
            rng.integers(
                4, size=(k, PROMPT)
            ),

            rng.integers(
                2, size=(k, H)
            ),

            rng.random((k, H))
        )

    prompts, actions, noise = data(n)

    # Independent calibration and evaluation sets.

    val = data(nv)

    test = data(ne)

    # Nested augmentation budgets.

    ids = rng.integers(n, size=4*n)

    extra_u = rng.random((4*n, H))

    dream_u = rng.random((4*n, H))

    results = []

    diagnostics = []

    saved = {}

    def record(
        name, rep, mode, dose,
        slip, ep, v, r
    ):

        results.append(dict(

            seed=seed,
            system=name,

            rep=rep,
            mode=mode,
            dose=dose,

            slip=slip,
            episode=ep,

            return_=v,
            reward=r
        ))

    for name, brain in brains.items():

        archive = [None]*n

        extra = [None]*(4*n)

        # Reuse identical real sensory histories
        # without merging distinct neural states.

        for i in range(n):

            budget.check()

            c = Cache(
                name,
                brain,
                perm,
                prompts[i],
                budget
            )

            archive[i] = c.real(
                prompts[i],
                actions[i],
                noise[i]
            )

            for j in np.flatnonzero(ids == i):

                extra[j] = c.real(
                    prompts[i],
                    actions[i],
                    extra_u[j]
                )

        real = [
            r for e in archive for r in e
        ]

        model = Model(real)

        base = encode(model, real)

        # Probability calibration.

        validation = []

        for h, a, u in zip(*val):

            validation += Cache(
                name,
                brain,
                perm,
                h,
                budget
            ).real(h, a, u)

        val_scores = {

            T: brier(model, validation, T)

            for T in TEMPS
        }

        model.temp = min(
            TEMPS,
            key=val_scores.get
        )

        replay = [
            encode(model, archive[i])
            for i in ids
        ]

        extra = [
            encode(model, e)
            for e in extra
        ]

        raw, cal = [], []

        clip_raw, clip_cal = [], []

        for j, i in enumerate(ids):

            budget.check()

            p = archive[i][0][1]

            # Uncalibrated imagination at 1x.

            if j < n:

                e, c = dream(
                    model,
                    p,
                    actions[i],
                    dream_u[j],
                    1.
                )

                raw.append(e)

                clip_raw.append(c)

            # Calibrated imagination up to 4x.

            e, c = dream(
                model,
                p,
                actions[i],
                dream_u[j],
                model.temp
            )

            cal.append(e)

            clip_cal.append(c)

        policies = {}

        info = {}

        def fit(
            rep, mode, dose,
            aug, clips=0
        ):

            budget.check()

            key = (rep, mode, dose)

            assert len(aug) == int(n*dose)*H

            policies[key] = fit_policy(
                model,
                base+aug,
                rep
            )

            info[key] = (
                len(aug),
                clips
            )

        def prefix(episodes, dose):

            return [

                r

                for e in episodes[:int(n*dose)]

                for r in e
            ]

        # Representation and dosage ablations.

        for rep in REPS:

            fit(
                rep,
                'NO_OFFLINE',
                0.,
                []
            )

            for dose in (
                (1.,)
                if rep == 'NATIVE_FULL'
                else DOSES
            ):

                fit(
                    rep,
                    'REAL_REPLAY',
                    dose,
                    prefix(replay, dose)
                )

                fit(
                    rep,
                    'EXTRA_REAL',
                    dose,
                    prefix(extra, dose)
                )

                if rep != 'NATIVE_FULL':

                    fit(
                        rep,
                        'DREAM_CAL',
                        dose,
                        prefix(cal, dose),

                        sum(
                            clip_cal[:int(n*dose)]
                        )
                    )

            if rep != 'NATIVE_FULL':

                fit(
                    rep,
                    'DREAM_RAW',
                    1.,
                    prefix(raw, 1.),
                    sum(clip_raw)
                )

        # Test original uncertainty and
        # out-of-distribution uncertainty.

        for slip in (.20, .35):

            diagnostic = []

            for ep, (h, a, u) in enumerate(
                zip(*test)
            ):

                budget.check()

                c = Cache(
                    name,
                    brain,
                    perm,
                    h,
                    budget
                )

                diagnostic += c.real(
                    h, a, u, slip
                )

                for (rep, mode, dose), W in (
                    policies.items()
                ):

                    v, r = evaluate(
                        c,
                        model,
                        W,
                        rep,
                        h,
                        u,
                        slip
                    )

                    record(
                        name, rep, mode,
                        dose, slip, ep, v, r
                    )

            br0 = brier(
                model,
                diagnostic,
                1.
            )

            br1 = brier(
                model,
                diagnostic,
                model.temp
            )

            for (rep, mode, dose), W in (
                policies.items()
            ):

                added, clipped = info[
                    (rep, mode, dose)
                ]

                diagnostics.append(dict(

                    seed=seed,

                    system=name,

                    rep=rep,
                    mode=mode,
                    dose=dose,
                    slip=slip,

                    real_rows=len(base),

                    calibration_rows=len(validation),

                    added_rows=added,

                    parameters=W.size,

                    temp=model.temp,

                    validation_brier_raw=val_scores[1.],

                    validation_brier_cal=val_scores[
                        model.temp
                    ],

                    test_brier_raw=br0,

                    test_brier_cal=br1,

                    clipped=clipped,

                    latent_dims=len(model.mu)
                ))

        saved[name] = (
            model,
            policies
        )

        print(
            seed,
            name,
            'complete',
            flush=True
        )

    # Mathematical controls.

    hp = history_policy(
        prompts, actions, noise
    )

    for slip in (.20, .35):

        for ep, (h, a, u) in enumerate(
            zip(*test)
        ):

            for mode in (
                'HISTORY',
                'RANDOM',
                'ORACLE'
            ):

                hist = list(h)

                v = r = 0.

                for t in range(H):

                    if mode == 'HISTORY':

                        act = int(
                            hp[(t, *hist[-3:])]
                        )

                    elif mode == 'RANDOM':

                        act = int(a[t])

                    else:

                        act = oracle(
                            tuple(hist[-3:]),
                            t,
                            slip
                        )[1]

                    s = transition(
                        hist,
                        act,
                        u[t],
                        slip
                    )

                    hist.append(s)

                    r += reward(s)

                    v += GAMMA**t * reward(s)

                record(
                    'CONTROL',
                    'CONTROL',
                    mode,
                    0.,
                    slip,
                    ep,
                    v,
                    r
                )

    # 14 policies per quadratic representation.
    # Three native policies.
    # Three mathematical controls.

    assert len(results) == (
        2*(14*2+3)+3
    )*2*ne

    assert len({

        (
            r['system'],
            r['rep'],
            r['mode'],
            r['dose'],
            r['slip'],
            r['episode']
        )

        for r in results

    }) == len(results)

    return (
        results,
        diagnostics,
        saved,
        perm
    )


# =====================================================
# 13. MAIN EXPERIMENT
# =====================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--mode',
        choices=['pilot', 'standard'],
        default='pilot'
    )

    ap.add_argument(
        '--max-seconds',
        type=float
    )

    args = ap.parse_args()

    pilot = args.mode == 'pilot'

    seeds = (
        [502]
        if pilot
        else list(range(503, 508))
    )

    n, nv, ne = (
        (48, 12, 8)
        if pilot
        else (96, 24, 48)
    )

    budget = trinity.RuntimeBudget(

        args.max_seconds

        or (60 if pilot else 300)
    )

    start = time.perf_counter()

    out = (
        HERE / 'results'

        / datetime.now().strftime(
            '%Y%m%d-%H%M%S-%f'
        )
    )

    out.mkdir(parents=True)

    hashes = {
        k: sha(v)
        for k, v in PATHS.items()
    }

    brains = {
        k: load(v, trusted=True)
        for k, v in PATHS.items()
    }

    parent = {
        k: state_digest(v)
        for k, v in brains.items()
    }

    assert isinstance(
        brains['AEON'], aeon.AEON
    )

    assert isinstance(
        brains['TRINITY'], trinity.Trinity
    )

    rows, diag, done = [], [], []

    keys = [
        'system',
        'rep',
        'mode',
        'dose',
        'slip'
    ]

    def finish():

        assert hashes == {
            k: sha(v)
            for k, v in PATHS.items()
        }

        assert parent == {
            k: state_digest(v)
            for k, v in brains.items()
        }

        ss = aggregate(
            rows,
            ['seed']+keys
        )

        summary = aggregate(
            rows,
            keys
        )

        write(
            out/'episodes.csv',
            rows
        )

        write(
            out/'diagnostics.csv',
            diag
        )

        write(
            out/'seed_summary.csv',
            ss
        )

        write(
            out/'summary.csv',
            summary
        )

        tmp = out/'decision.tmp'

        tmp.write_text(json.dumps(dict(

            experiment='DREAM-0004B',

            requested=seeds,

            completed=done,

            complete=done == seeds,

            elapsed=time.perf_counter()-start,

            checkpoint_hashes=hashes,

            checkpoints_unchanged=True,

            real_episodes=n,

            calibration_episodes=nv,

            evaluation_episodes=ne,

            summary=summary

        ), indent=2))

        tmp.replace(
            out/'decision.json'
        )

    finish()

    for seed in seeds:

        try:

            block, d, saved, perm = run_seed(
                seed,
                brains,
                n,
                nv,
                ne,
                budget
            )

        except trinity.p3.BudgetExceeded:

            print(
                'Budget reached; '
                'incomplete seed discarded.'
            )

            break

        # Preserve learned world models and policies.

        for name, (m, p) in saved.items():

            m.save(
                out/f'{name}_{seed}_model.npz'
            )

            np.savez_compressed(

                out/f'{name}_{seed}_policies.npz',

                perm=perm,

                **{
                    f'{rep}_{mode}_{dose:g}': W

                    for (rep, mode, dose), W
                    in p.items()
                }
            )

        rows += block

        diag += d

        done.append(seed)

        finish()

        print(
            'Saved seed',
            seed,
            flush=True
        )

    print(
        'Completed:',
        done,

        'Results:',
        out
    )


if __name__ == '__main__':

    main()
