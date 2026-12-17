
"""
PROJECT GENESIS
DREAM-0003D — PHANTASIA
Latent Trajectory Sampling

Persistent AEON and TRINITY architectures.
Frozen neural cores.
Deterministic and stochastic latent evolution.
"""

from pathlib import Path
from copy import deepcopy
from datetime import datetime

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
    ),
}

PROMPT, H, K = 5, 32, 8

HORIZONS = (1, 2, 4, 8, 16, 32)


# =====================================================
# 2. ENVIRONMENTAL SEQUENCES
# =====================================================

def rule(h):

    return (
        int(h[-1]) + int(h[-3]) + 1
    ) % 4


def data(seed, n):

    rng = np.random.default_rng(
        seed * 1000 + 1
    )

    perm = rng.permutation(4)

    train, test = [], []

    for _ in range(20):

        s = rng.integers(
            4, size=3
        ).tolist()

        while len(s) < 32:

            s.append(
                int(rng.integers(4))
                if rng.random() < .15
                else rule(s)
            )

        train.append(s)

    for _ in range(n):

        s = rng.integers(
            4, size=PROMPT
        ).tolist()

        for _ in range(H):

            s.append(rule(s))

        test.append(s)

    return perm, train, test


# =====================================================
# 3. FROZEN STATE PROTECTION
# =====================================================

def frozen(o, name):

    if name == 'AEON':

        return deepcopy((
            o.W,
            o.V,
            o.world_model.W,
            o.world_model.P,
            o.memory.W,
            o.encoder.W,
            o.memory.writes,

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


def check(a, b):

    for x, y in zip(a, b):

        if isinstance(x, np.ndarray):

            np.testing.assert_array_equal(
                x, y
            )

        else:

            assert x == y, (
                'Protected state changed'
            )


# =====================================================
# 4. NATIVE NEURAL PROBE
# =====================================================

class Probe:

    def __init__(self, name, brain, perm):

        self.name = name

        self.o = deepcopy(brain)

        self.perm = perm

        self.before = frozen(
            self.o, name
        )

    def observe(self, s):

        o = self.o

        if self.name == 'TRINITY':

            # Native serial sensory processing.

            r = o.observe(

                np.repeat(
                    o.patterns[
                        self.perm[s]
                    ][None],
                    5,
                    axis=0
                )
            )

            C, E = r['C'], r['E']

            pc, pe = o.pca_c, o.pca_e

            native = r['features'][:-1]

        else:

            # Native parallel sensory processing.

            obs = np.zeros(9)

            obs[self.perm[s]] = 1.

            obs[8] = 1.

            o.trial.observation = obs.copy()

            o.trial.x = (
                o.trial.adam.features(
                    obs,
                    o.world.energy
                )
            )

            o.observe(False)

            C, E = o.C, o.E

            pc = o.feature_map.pca_c
            pe = o.feature_map.pca_e

            native = np.r_[
                o.trial.x,
                o.z
            ]

        # Existing compressed neural representation.

        p = np.r_[
            pc.transform(C[None])[0],
            pe.transform(E[None])[0]
        ]

        assert p.shape == (
            (16,) if self.name == 'AEON'
            else (24,)
        )

        assert np.isfinite(p).all()

        assert np.isfinite(native).all()

        return p.copy(), native.copy()

    def verify(self):

        check(
            self.before,
            frozen(self.o, self.name)
        )


# =====================================================
# 5. READOUT AND RIDGE LEARNING
# =====================================================

def quad(p):

    return trinity.quadratic_features(
        np.atleast_2d(p)
    )


def ridge(X, Y, lam):

    F = np.c_[
        X,
        np.ones(len(X))
    ]

    R = np.eye(F.shape[1]) * lam

    R[-1, -1] = 0

    return np.linalg.solve(
        F.T @ F / len(F) + R,
        F.T @ Y / len(F)
    )


class Head:

    def __init__(self, X, y):

        self.mu = X.mean(0)

        sd = X.std(0)

        self.sd = np.where(
            sd > 1e-6,
            sd,
            1.
        )

        self.W = ridge(
            self.transform(X),
            np.eye(4)[y],
            .02
        )

    def transform(self, X):

        return np.clip(

            (
                np.atleast_2d(X)
                - self.mu
            ) / self.sd,

            -8,
            8
        )

    def predict(self, X):

        F = self.transform(X)

        return (
            np.c_[
                F,
                np.ones(len(F))
            ] @ self.W
        ).argmax(1)


# =====================================================
# 6. LATENT DYNAMICS
# =====================================================

class Dynamics:

    def __init__(self, P, Q, y):

        self.mu = P.mean(0)

        sd = P.std(0)

        self.sd = np.where(
            sd > 1e-6,
            sd,
            1.
        )

        Z = self.encode(P)

        T = self.encode(Q)

        self.W = []

        self.res = []

        # Learn one conditional transition model
        # for each of the four possible symbols.

        for s in range(4):

            x = Z[y == s]

            t = T[y == s]

            assert len(x) > 10

            W = ridge(
                x, t, .001
            )

            self.W.append(W)

            predicted = (
                np.c_[
                    x,
                    np.ones(len(x))
                ] @ W
            )

            # Empirical residual distribution.

            self.res.append(
                t - predicted
            )

    def encode(self, p):

        return (
            p - self.mu
        ) / self.sd

    def decode(self, z):

        return z * self.sd + self.mu

    def advance(self, z, s, rng=None):

        # Conditional deterministic prediction.

        v = np.r_[z, 1.] @ self.W[s]

        # Optional stochastic residual sampling.

        if rng is not None:

            v = v + self.res[s][

                rng.integers(
                    len(self.res[s])
                )
            ]

        assert np.isfinite(v).all()

        # Bound extrapolation and measure
        # how frequently clipping is necessary.

        clipped = float(
            np.mean(np.abs(v) > 8)
        )

        return (
            np.clip(v, -8, 8),
            clipped
        )


# =====================================================
# 7. TRAINING ON OBSERVED EXPERIENCES
# =====================================================

def train_models(
    name, brain, perm, train, budget
):

    P, Q, N, Y = [], [], [], []

    for seq in train:

        budget.check()

        b = Probe(
            name,
            brain,
            perm
        )

        states = [

            b.observe(s)

            for s in seq
        ]

        b.verify()

        for t in range(
            2, len(seq)-1
        ):

            P.append(states[t][0])

            Q.append(states[t+1][0])

            N.append(states[t][1])

            Y.append(seq[t+1])

    P, Q, N, Y = map(
        np.asarray,
        (P, Q, N, Y)
    )

    return (

        Head(quad(P), Y),

        Head(N, Y),

        Dynamics(P, Q, Y)
    )


# =====================================================
# 8. IMAGINATION AND TRAJECTORY SAMPLING
# =====================================================

def evaluate(
    name,
    brain,
    perm,
    seq,
    models,
    seed,
    episode,
    budget
):

    qhead, nhead, dyn = models

    base = Probe(
        name, brain, perm
    )

    # Only five genuine initial observations.

    for s in seq[:PROMPT]:

        p, n = base.observe(s)

    base.verify()

    z0 = dyn.encode(p)

    rows = []

    modes = (
        'SENSORY_QUAD',
        'SENSORY_NATIVE',
        'LATENT_MEAN',
        'LATENT_SAMPLE',
        'TRUE_SYMBOL_LATENT'
    )

    for mode in modes:

        particles = (
            K if mode == 'LATENT_SAMPLE'
            else 1
        )

        for particle in range(particles):

            rng = np.random.default_rng(

                np.random.SeedSequence([
                    seed,
                    episode,
                    particle,
                    992
                ])
            )

            b = (

                deepcopy(base)

                if mode.startswith('SENSORY')

                else None
            )

            z = z0.copy()

            pp = p.copy()

            nn = n.copy()

            hist = list(seq[:PROMPT])

            for k in range(H):

                budget.check()

                pred = int(

                    nhead.predict(nn)[0]

                    if mode == 'SENSORY_NATIVE'

                    else qhead.predict(
                        quad(pp)
                    )[0]
                )

                actual = seq[PROMPT+k]

                row = dict(
                    seed=seed,

                    system=name,

                    mode=mode,

                    episode=episode,

                    particle=particle,

                    step=k+1,

                    actual=actual,

                    pred=pred,

                    correct=int(pred == actual),

                    coherent=int(
                        pred == rule(hist)
                    ),

                    latent_mse=0.,

                    clipped=0.
                )

                # The correct future symbol is used
                # ONLY in the privileged diagnostic.

                stim = (

                    actual

                    if mode == 'TRUE_SYMBOL_LATENT'

                    else pred
                )

                hist.append(stim)

                if b is not None:

                    # Original sensory-feedback
                    # generation mechanism.

                    pp, nn = b.observe(stim)

                    z = dyn.encode(pp)

                else:

                    # Direct latent-state evolution.
                    # No sensory stimulation.

                    z, row['clipped'] = (

                        dyn.advance(

                            z,

                            stim,

                            rng
                            if mode == 'LATENT_SAMPLE'
                            else None
                        )
                    )

                    pp = dyn.decode(z)

                row['_z'] = z.copy()

                rows.append(row)

            if b is not None:

                b.verify()

    # Obtain reference neural trajectories AFTER
    # generating the experimental trajectories.
    #
    # These cannot influence the imagined paths.

    teacher = deepcopy(base)

    prev = z0

    diag = []

    truth = []

    for k, actual in enumerate(
        seq[PROMPT:]
    ):

        budget.check()

        nxt = dyn.encode(
            teacher.observe(actual)[0]
        )

        truth.append(nxt)

        est, _ = dyn.advance(
            prev, actual
        )

        diag.append(dict(

            seed=seed,

            system=name,

            episode=episode,

            step=k+1,

            conditional_mse=float(
                np.mean((est-nxt)**2)
            ),

            persistence_mse=float(
                np.mean((prev-nxt)**2)
            )
        ))

        prev = nxt

    teacher.verify()

    for r in rows:

        generated = r.pop('_z')

        reference = truth[
            r['step']-1
        ]

        r['latent_mse'] = float(

            np.mean(
                (generated-reference)**2
            )
        )

    return rows, diag


# =====================================================
# 9. MATHEMATICAL CONTROLS
# =====================================================

def controls(
    train, seq, seed, episode
):

    table = np.zeros(
        (4, 4, 4, 4),
        int
    )

    markov = np.zeros(
        (4, 4),
        int
    )

    for s in train:

        for t in range(
            2, len(s)-1
        ):

            table[
                tuple(s[t-2:t+2])
            ] += 1

            markov[
                s[t], s[t+1]
            ] += 1

    rows = []

    for mode in (
        'HISTORY',
        'MARKOV',
        'ORACLE'
    ):

        h = list(seq[:PROMPT])

        for k, actual in enumerate(
            seq[PROMPT:]
        ):

            c = table[
                tuple(h[-3:])
            ]

            pred = (

                rule(h)

                if mode == 'ORACLE'

                else int(

                    (
                        c

                        if mode == 'HISTORY'
                        and c.sum()

                        else markov[h[-1]]

                    ).argmax()
                )
            )

            rows.append(dict(

                seed=seed,

                system='CONTROL',

                mode=mode,

                episode=episode,

                particle=0,

                step=k+1,

                actual=actual,

                pred=pred,

                correct=int(pred == actual),

                coherent=int(
                    pred == rule(h)
                ),

                latent_mse='',

                clipped=''
            ))

            h.append(pred)

    return rows


# =====================================================
# 10. SAVE AND SUMMARIZE RESULTS
# =====================================================

def write(path, rows):

    if not rows:

        return

    tmp = path.with_suffix('.tmp')

    with tmp.open(
        'w', newline=''
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=list(rows[0])
        )

        w.writeheader()

        w.writerows(rows)

    tmp.replace(path)


def summarize(rows):

    groups = {}

    for r in rows:

        key = (
            r['seed'],
            r['system'],
            r['mode']
        )

        groups.setdefault(
            key, []
        ).append(r)

    out = []

    for (seed, system, mode), g in (
        sorted(groups.items())
    ):

        for h in HORIZONS:

            a = [

                r for r in g

                if r['step'] <= h
            ]

            end = [

                r for r in a

                if r['step'] == h
            ]

            failed = {

                (r['episode'], r['particle'])

                for r in a

                if not r['correct']
            }

            out.append(dict(

                seed=seed,

                system=system,

                mode=mode,

                horizon=h,

                trajectories=len(end),

                accuracy=float(np.mean([

                    r['correct']

                    for r in a
                ])),

                coherence=float(np.mean([

                    r['coherent']

                    for r in a
                ])),

                perfect=1-len(failed)/len(end),

                endpoint=float(np.mean([

                    r['correct']

                    for r in end
                ])),

                latent_mse=(

                    float(np.mean([

                        r['latent_mse']

                        for r in a
                    ]))

                    if system != 'CONTROL'

                    else ''
                ),

                clipped=(

                    float(np.mean([

                        r['clipped']

                        for r in a
                    ]))

                    if system != 'CONTROL'

                    else ''
                )
            ))

    return out


# =====================================================
# 11. MAIN EXPERIMENT
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--mode',
        choices=['pilot', 'standard'],
        default='pilot'
    )

    parser.add_argument(
        '--max-seconds',
        type=float
    )

    args = parser.parse_args()

    seeds = (

        [302]

        if args.mode == 'pilot'

        else list(range(302, 307))
    )

    n = (
        6 if args.mode == 'pilot'
        else 24
    )

    seconds = args.max_seconds or (

        45 if args.mode == 'pilot'
        else 240
    )

    budget = trinity.RuntimeBudget(
        seconds
    )

    start = time.perf_counter()

    output = (

        HERE / 'results'

        / datetime.now().strftime(
            '%Y%m%d-%H%M%S-%f'
        )
    )

    output.mkdir(parents=True)

    hashes = {

        k: hashlib.sha256(
            v.read_bytes()
        ).hexdigest()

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
        brains['AEON'],
        aeon.AEON
    )

    assert isinstance(
        brains['TRINITY'],
        trinity.Trinity
    )

    rows = []

    diag = []

    done = []

    def finish():

        unchanged = all(

            hashlib.sha256(
                PATHS[k].read_bytes()
            ).hexdigest() == v

            for k, v in hashes.items()
        )

        assert unchanged

        assert all(

            state_digest(brains[k]) == v

            for k, v in parent.items()
        )

        ss = summarize(rows)

        groups = {}

        for r in ss:

            key = (

                r['system'],

                r['mode'],

                r['horizon']
            )

            groups.setdefault(
                key, []
            ).append(r)

        summary = []

        metrics = (
            'accuracy',
            'coherence',
            'perfect',
            'endpoint',
            'latent_mse',
            'clipped'
        )

        for (system, mode, h), g in (
            sorted(groups.items())
        ):

            summary.append(dict(

                system=system,

                mode=mode,

                horizon=h,

                seeds=len(g),

                **{

                    m: float(np.mean([

                        r[m] for r in g

                    ]))

                    if g[0][m] != ''

                    else ''

                    for m in metrics
                }
            ))

        files = (

            ('rollouts.csv', rows),

            ('one_step_dynamics.csv', diag),

            ('seed_summary.csv', ss),

            ('summary.csv', summary)
        )

        for filename, records in files:

            write(
                output / filename,
                records
            )

        decision = dict(

            experiment='DREAM-0003D',

            mode=args.mode,

            completed=done,

            requested=seeds,

            complete=done == seeds,

            elapsed=time.perf_counter()-start,

            checkpoint_hashes=hashes,

            checkpoints_unchanged=unchanged,

            particles=K,

            episodes=n,

            summary=summary
        )

        tmp = output / 'decision.tmp'

        tmp.write_text(

            json.dumps(
                decision,
                indent=2
            )
        )

        tmp.replace(
            output / 'decision.json'
        )

    finish()

    for seed in seeds:

        block = []

        db = []

        perm, train, test = data(
            seed, n
        )

        try:

            for name, brain in brains.items():

                models = train_models(

                    name,

                    brain,

                    perm,

                    train,

                    budget
                )

                for ep, seq in enumerate(test):

                    r, d = evaluate(

                        name,

                        brain,

                        perm,

                        seq,

                        models,

                        seed,

                        ep,

                        budget
                    )

                    block += r

                    db += d

                print(
                    seed,
                    name,
                    'completed',
                    flush=True
                )

            for ep, seq in enumerate(test):

                block += controls(
                    train,
                    seq,
                    seed,
                    ep
                )

            assert len(block) == (
                2 * (4+K) + 3
            ) * n * H

            assert len(db) == 2 * n * H

            identifiers = {

                (
                    r['system'],

                    r['mode'],

                    r['episode'],

                    r['particle'],

                    r['step']
                )

                for r in block
            }

            assert len(identifiers) == len(block)

            assert all(

                r['correct']

                for r in block

                if r['mode'] == 'ORACLE'
            )

        except trinity.p3.BudgetExceeded:

            print(
                'Budget reached; '
                'incomplete seed discarded.',
                flush=True
            )

            break

        rows += block

        diag += db

        done.append(seed)

        finish()

        for r in summarize(block):

            if r['horizon'] in (8, 32):

                print(

                    r['system'],

                    r['mode'],

                    r['horizon'],

                    f"accuracy={r['accuracy']:.2%}",

                    flush=True
                )

    finish()

    print(
        'Completed',
        done,
        'Results:',
        output
    )


if __name__ == '__main__':

    main()
