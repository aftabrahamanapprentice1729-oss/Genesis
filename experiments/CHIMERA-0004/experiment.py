
"""GENESIS CHIMERA-0004 — PANTHEON, episode-level routing."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import argparse, csv, hashlib, importlib.util, json, sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path[:0] = [
    str(ROOT),
    str(ROOT/'experiments/DREAM-0003')
]

from src.architectures import aeon, aeon_s, aeon_s2, trinity
from src.checkpointing import load
from src.checkpointing.checkpoint import state_digest
import phantasia as ph

# Reuse the original ONEIROS learning mechanism.
spec = importlib.util.spec_from_file_location(
    'pantheon_oneiros',
    ROOT/'experiments/DREAM-0004/experiment.py'
)

one = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = one
spec.loader.exec_module(one)

PATHS = {
    **ph.PATHS,

    'AEON-S': (
        ROOT/'checkpoints/aeon_s'
        /'serial_v01_seed46_world47000.gcp'
    ),

    'AEON-S2-K1': (
        ROOT/'checkpoints/aeon_s2'
        /'AEON-S2-K1_seed46_world47000.gcp'
    )
}

NAMES = tuple(PATHS)

TASKS = (
    'memory', 'prediction',
    'imagination', 'decision'
)

METHODS = (
    *NAMES,
    'RANDOM', 'FIXED', 'LEARNED',
    'THRESHOLD', 'COOPERATIVE', 'ORACLE'
)

H, L = 4, 32

MAX_RETURN = sum(one.GAMMA**t for t in range(H))

FIXED = dict(
    memory='TRINITY',
    prediction='TRINITY',
    imagination='AEON',
    decision='AEON'
)

ZERO = np.zeros(64, bool)


# =====================================================
# 1. INTEGRITY AND ENVIRONMENT
# =====================================================

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tag(name):
    return 'TRINITY' if name == 'TRINITY' else 'AEON'


def protect(b, name):
    return ph.protected(b, tag(name))


def verify(b, name, before):
    ph.assert_protected(before, protect(b, name))


def rule(h):
    return int(h[-1]+h[-3]+1) % 4


def transition(h, a, u, slip):
    return (rule(h)+2*int(a)+int(u<slip)) % 4


# =====================================================
# 2. INDEPENDENT NEURAL EXPERTS
# =====================================================

def sense(b, name, perm, s, mask, calls):
    calls[name] += 1

    if name == 'TRINITY':

        p = b.patterns[perm[s]]

        r = b.observe(
            np.repeat(
                np.where(mask, -p, p)[None],
                5, axis=0
            )
        )

        C, E = r['C'], r['E']
        pc, pe = b.pca_c, b.pca_e

        native = r['features'][:-1]

    else:

        obs = ph.aeon_observation(s, perm)

        b.trial.observation = obs.copy()

        b.trial.x = b.trial.adam.features(
            obs, b.world.energy
        )

        # Corrupt cognitive sensory codes only.
        encode = b.code.encode

        b.code.encode = lambda x: np.where(
            mask, -encode(x), encode(x)
        )

        try:
            b.observe(False)
        finally:
            del b.code.encode

        C, E = b.C, b.E

        pc, pe = (
            b.feature_map.pca_c,
            b.feature_map.pca_e
        )

        native = (
            b.native_cognitive
            if name == 'AEON-S2-K1'
            else b.z
        )

    p = np.r_[
        pc.transform(C[None])[0],
        pe.transform(E[None])[0]
    ]

    assert np.isfinite(p).all()
    assert np.isfinite(native).all()

    return p.copy(), native.copy()


def start(parent, name, perm, prompt, masks, calls):

    b = deepcopy(parent)
    before = protect(b, name)

    for s, m in zip(prompt, masks):
        p, n = sense(
            b, name, perm, int(s), m, calls
        )

    verify(b, name, before)

    return b, p, n


# =====================================================
# 3. NUMERICAL UTILITIES
# =====================================================

def stats(X):
    sd = X.std(0)

    return (
        X.mean(0),
        np.where(sd > 1e-6, sd, 1.)
    )


def norm(X, mu, sd):
    return np.clip(
        (np.atleast_2d(X)-mu)/sd,
        -8, 8
    )


def bias(X):
    return np.c_[X, np.ones(len(X))]


# =====================================================
# 4. MEMORY AND PREDICTION HEADS
# =====================================================

class Head:

    def __init__(self, X, y):

        self.mu, self.sd = stats(X)

        self.W = one.ridge(
            norm(X, self.mu, self.sd),
            np.eye(4)[y],
            .02
        )

    def probs(self, x):

        q = np.maximum(
            bias(norm(x, self.mu, self.sd))[0]
            @ self.W,
            1e-6
        )

        return q/q.sum()


# =====================================================
# 5. LATENT IMAGINATION
# =====================================================

class Latent:

    def __init__(self, P, Q, S):

        self.mu, self.sd = stats(P)

        Z, T = self.encode(P), self.encode(Q)

        self.head = Head(
            trinity.quadratic_features(Z),
            S
        )

        self.W = np.stack([
            one.ridge(
                Z[S == s],
                T[S == s],
                .001
            )
            for s in range(4)
        ])

    def encode(self, p):

        return (p-self.mu)/self.sd

    def probs(self, z):

        return self.head.probs(
            trinity.quadratic_features(z[None])[0]
        )

    def advance(self, z, s):

        return np.clip(
            np.r_[z, 1.] @ self.W[s],
            -8, 8
        )


# =====================================================
# 6. TRAIN EACH EXPERT
# =====================================================

def fit_expert(
    parent, name, perm, train,
    dp, da, du, seed, budget, calls
):

    P, Q, X, Y, S = [], [], [], [], []

    # Cognitive training.

    for seq in train:

        budget.check()

        b = deepcopy(parent)
        before = protect(b, name)

        fs = [
            sense(b, name, perm, int(s), ZERO, calls)
            for s in seq
        ]

        verify(b, name, before)

        for t in range(2, len(seq)-1):

            p, n = fs[t]

            P.append(p)
            Q.append(fs[t+1][0])
            X.append(n)

            Y.append(seq[t-2])
            S.append(seq[t+1])

    P, Q, X, Y, S = map(
        np.asarray, (P, Q, X, Y, S)
    )

    mem = Head(X, Y)
    nxt = Head(X, S)

    latent = Latent(P, Q, S)

    # Decision training using genuine experiences.

    archive = []

    for h, aa, uu in zip(dp, da, du):

        budget.check()
        h = list(h)

        b, p, _ = start(
            parent, name, perm,
            h, [ZERO]*len(h), calls
        )

        before = protect(b, name)
        rows = []

        for t, (a, u) in enumerate(zip(aa, uu)):

            s = transition(h, a, u, .2)
            h.append(s)

            q, _ = sense(
                b, name, perm, s, ZERO, calls
            )

            rows.append((
                t, p, int(a), s, float(s == 0), q
            ))

            p = q

        verify(b, name, before)
        archive.append(rows)

    model = one.Model([
        r for ep in archive for r in ep
    ])

    base = one.encode_rows(
        model,
        [r for ep in archive for r in ep]
    )

    # Matched 1x imagined experience.

    rng = np.random.default_rng(seed+40000)

    idx = rng.integers(
        len(archive),
        size=len(archive)
    )

    aug = []

    for j, i in enumerate(idx):

        gen = np.random.default_rng(
            np.random.SeedSequence([seed, j, 771])
        )

        res = np.random.default_rng(
            np.random.SeedSequence([seed, j, 772])
        )

        aug += one.dream(
            model,
            model.encode(archive[i][0][1]),
            da[i],
            'DREAM_SYMBOL_SAMPLE',
            gen, res
        )[0]

    return dict(
        mem=mem,
        nxt=nxt,
        latent=latent,
        model=model,

        base=one.fit_policy(model, base),

        dream=one.fit_policy(model, base+aug)
    )


# =====================================================
# 7. INDEPENDENT AND COOPERATIVE OUTPUTS
# =====================================================

def qvals(e, p, t, mode='dream'):

    m = e['model']

    f = np.r_[
        m.value_features(m.encode(p))[0],
        1.
    ]

    return e[mode][t] @ f


def rollout_latent(models, ps):

    zs = [
        m.encode(p)
        for m, p in zip(models, ps)
    ]

    seq = []

    for _ in range(L):

        s = int(
            np.mean([
                m.probs(z)
                for m, z in zip(models, zs)
            ], axis=0).argmax()
        )

        seq.append(s)

        # Cooperative models evolve along
        # the same internally generated sequence.

        zs = [
            m.advance(z, s)
            for m, z in zip(models, zs)
        ]

    return np.asarray(seq)


def act_episode(
    names, initial, experts, perm,
    prompt, us, slip, calls, mode='dream'
):

    states = [
        deepcopy(initial[k][0])
        for k in names
    ]

    ps = [
        initial[k][1].copy()
        for k in names
    ]

    before = [
        protect(b, k)
        for b, k in zip(states, names)
    ]

    h = list(prompt)
    ret = 0.

    for t, u in enumerate(us):

        # One expert: its own action values.
        # Multiple experts: equal-weight cooperation.

        a = int(
            np.mean([
                qvals(experts[k], p, t, mode)
                for k, p in zip(names, ps)
            ], axis=0).argmax()
        )

        s = transition(h, a, u, slip)
        h.append(s)

        ret += one.GAMMA**t * (s == 0)

        if t+1 < H:

            ps = [
                sense(b, k, perm, s, ZERO, calls)[0]
                for b, k in zip(states, names)
            ]

    for b, k, x in zip(states, names, before):
        verify(b, k, x)

    return float(ret)


# =====================================================
# 8. MIXED-TASK QUERY GENERATION
# =====================================================

def gate_input(scores):

    s = np.asarray(scores, float)

    ordered = np.sort(s, axis=1)

    return np.r_[
        s.ravel(),
        ordered[:, -1]-ordered[:, -2]
    ]


def cases(
    parents, experts, perm, seed,
    count, split, budget, calls
):

    rng = np.random.default_rng(
        np.random.SeedSequence([
            seed,
            100 if split == 'cal' else 200
        ])
    )

    out = []

    for ep in range(count):

        budget.check()

        prompt = rng.integers(
            4, size=5
        ).tolist()

        noise = (0., .1, .2)[ep % 3]

        masks = rng.random((5, 64)) < noise

        initial = {
            k: start(
                parents[k], k, perm,
                prompt, masks, calls
            )
            for k in NAMES
        }

        def add(task, regime, scores, values, coop, base=None):

            v = np.asarray(values, float)

            x = gate_input(scores)

            assert np.isfinite(x).all()

            assert np.all(
                (v >= 0) & (v <= 1+1e-12)
            )

            out.append(dict(
                episode=ep,
                task=task,
                regime=regime,
                x=x,
                utilities=v,
                coop=float(coop),
                baseline=base
            ))

        # Memory and native prediction.

        for task, head, y in [
            ('memory', 'mem', prompt[-3]),
            ('prediction', 'nxt', rule(prompt))
        ]:

            p = np.stack([
                experts[k][head].probs(initial[k][2])
                for k in NAMES
            ])

            add(
                task, noise, p,
                p.argmax(1) == y,
                int(p.mean(0).argmax() == y)
            )

        # Extended latent imagination.

        truth = list(prompt)

        for _ in range(L):
            truth.append(rule(truth))

        truth = np.asarray(truth[5:])

        models = [
            experts[k]['latent'] for k in NAMES
        ]

        ps = [
            initial[k][1] for k in NAMES
        ]

        p = np.stack([
            m.probs(m.encode(z))
            for m, z in zip(models, ps)
        ])

        seqs = [
            rollout_latent([m], [z])
            for m, z in zip(models, ps)
        ]

        coop = rollout_latent(models, ps)

        add(
            'imagination', noise, p,

            [np.mean(s == truth) for s in seqs],

            np.mean(coop == truth)
        )

        # Decision queries:
        # clean sensory inputs, stochastic outcomes.
        #
        # Calibration sees only 20% uncertainty.
        # Evaluation includes 35% uncertainty.

        slip = (
            .2
            if split == 'cal' or ep % 2 == 0
            else .35
        )

        if noise:

            initial = {
                k: start(
                    parents[k], k, perm,
                    prompt, [ZERO]*5, calls
                )
                for k in NAMES
            }

        us = rng.random(H)

        p = np.stack([
            qvals(experts[k], initial[k][1], 0)
            / MAX_RETURN
            for k in NAMES
        ])

        v = [
            act_episode(
                [k], initial, experts, perm,
                prompt, us, slip, calls
            )
            for k in NAMES
        ]

        base = [
            act_episode(
                [k], initial, experts, perm,
                prompt, us, slip, calls, 'base'
            )
            for k in NAMES
        ]

        coop = act_episode(
            NAMES, initial, experts, perm,
            prompt, us, slip, calls
        )

        add(
            'decision', slip, p,

            np.array(v)/MAX_RETURN,

            coop/MAX_RETURN,

            np.array(base)/MAX_RETURN
        )

    return out


# =====================================================
# 9. THE EXECUTIVE GATE
# =====================================================

class Gate:

    def __init__(self, cal):

        self.params = {}

        # Only calibration outcomes are used
        # to learn the gate.

        for task in TASKS:

            g = [
                r for r in cal
                if r['task'] == task
            ]

            X = np.stack([
                r['x'] for r in g
            ])

            Y = np.stack([
                r['utilities'] for r in g
            ])

            mu, sd = stats(X)

            W = one.ridge(
                norm(X, mu, sd),
                Y,
                .1
            )

            self.params[task] = (mu, sd, W)

    def predict(self, task, x):

        mu, sd, W = self.params[task]

        return np.clip(
            bias(norm(x, mu, sd))[0] @ W,
            0, 1
        )

    def save(self, p):

        np.savez_compressed(
            p,

            **{
                f'{t}_{n}': v

                for t, pp in self.params.items()

                for n, v in zip(
                    ('mu', 'sd', 'W'), pp
                )
            }
        )


# =====================================================
# 10. ROUTING EVALUATION
# =====================================================

def score(test, gate, seed):

    rng = np.random.default_rng(seed+95000)

    rows = []

    for r in test:

        t = r['task']

        v = r['utilities']

        # The deployable gate uses only initial
        # expert outputs, never future utilities.

        u = gate.predict(t, r['x'])

        order = np.argsort(
            -u, kind='stable'
        )

        best = int(order[0])

        gap = float(
            u[best]-u[order[1]]
        )

        routes = {

            **{
                k: i for i, k in enumerate(NAMES)
            },

            'RANDOM': int(
                rng.integers(len(NAMES))
            ),

            'FIXED': NAMES.index(FIXED[t]),

            'LEARNED': best,

            'THRESHOLD': (
                -1 if gap <= .05 else best
            ),

            'COOPERATIVE': -1,

            # Privileged diagnostic only.
            'ORACLE': int(v.argmax())
        }

        for m, i in routes.items():

            val = r['coop'] if i == -1 else v[i]

            rows.append(dict(

                seed=seed,
                episode=r['episode'],
                task=t,
                regime=r['regime'],
                method=m,

                selected=(
                    'ALL' if i == -1 else NAMES[i]
                ),

                score=float(val),

                raw_return=(
                    float(val*MAX_RETURN)
                    if t == 'decision' else ''
                ),

                no_offline=(
                    float(r['baseline'][i]*MAX_RETURN)
                    if t == 'decision' and m in NAMES
                    else ''
                ),

                gate_gap=gap
            ))

    return rows


# =====================================================
# 11. RESULT STORAGE
# =====================================================

def write(path, rows):

    if not rows:
        return

    tmp = path.with_suffix('.tmp')

    with tmp.open('w', newline='') as f:

        w = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        w.writeheader()
        w.writerows(rows)

    tmp.replace(path)


def summarize(rows):

    g = {}

    for r in rows:

        key = (
            r['seed'], r['task'],
            r['regime'], r['method']
        )

        g.setdefault(key, []).append(r['score'])

    return [

        dict(
            seed=k[0],
            task=k[1],
            regime=k[2],
            method=k[3],
            score=float(np.mean(v)),
            queries=len(v)
        )

        for k, v in sorted(g.items())
    ]


# =====================================================
# 12. MAIN EXPERIMENT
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

    a = ap.parse_args()

    pilot = a.mode == 'pilot'

    seeds = (
        [602]
        if pilot
        else list(range(603, 608))
    )

    nt, nl, nd, nc, ne = (
        (12, 24, 48, 8, 9)
        if pilot
        else (20, 32, 96, 24, 36)
    )

    budget = trinity.RuntimeBudget(
        a.max_seconds or (
            90 if pilot else 300
        )
    )

    out = (
        HERE/'results'
        /datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    )

    out.mkdir(parents=True)

    hashes = {
        k: sha(p)
        for k, p in PATHS.items()
    }

    parents = {
        k: load(p, trusted=True)
        for k, p in PATHS.items()
    }

    source = {

        str(Path(m.__file__).relative_to(ROOT)):
        sha(Path(m.__file__))

        for m in (
            aeon, aeon_s, aeon_s2,
            trinity, ph, one
        )
    }

    before = {
        k: state_digest(b)
        for k, b in parents.items()
    }

    rows, done = [], []
    counts = {}

    def finish():

        assert hashes == {
            k: sha(p)
            for k, p in PATHS.items()
        }

        assert before == {
            k: state_digest(b)
            for k, b in parents.items()
        }

        assert all(
            sha(ROOT/p) == v
            for p, v in source.items()
        )

        write(out/'queries.csv', rows)

        write(
            out/'seed_summary.csv',
            summarize(rows)
        )

        (out/'decision.json').write_text(

            json.dumps(dict(

                experiment='CHIMERA-0004',

                mode=a.mode,

                requested=seeds,
                completed=done,
                complete=done == seeds,

                elapsed=budget.elapsed(),

                checkpoint_hashes=hashes,

                source_hashes=source,

                checkpoints_unchanged=True,

                train_episodes=nt,

                decision_train_episodes=nd,

                calibration_queries_per_task=nc,

                test_queries_per_task=ne,

                observation_calls=counts

            ), indent=2)
        )

    finish()

    for seed in seeds:

        rng = np.random.default_rng(seed)

        perm = rng.permutation(4)

        calls = dict.fromkeys(NAMES, 0)

        train = [

            ph.episode(
                rng, nl,
                'delayed_modular', .15
            )

            for _ in range(nt)
        ]

        dp = rng.integers(4, size=(nd, 5))
        da = rng.integers(2, size=(nd, H))
        du = rng.random((nd, H))

        try:

            experts = {

                k: fit_expert(
                    parents[k], k, perm, train,
                    dp, da, du, seed, budget, calls
                )

                for k in NAMES
            }

            cal = cases(
                parents, experts, perm,
                seed, nc, 'cal', budget, calls
            )

            gate = Gate(cal)

            test = cases(
                parents, experts, perm,
                seed, ne, 'test', budget, calls
            )

            block = score(test, gate, seed)

            assert len(block) == (
                ne * len(TASKS) * len(METHODS)
            )

        except trinity.p3.BudgetExceeded:

            print(
                'Budget reached; incomplete seed discarded.',
                flush=True
            )

            break

        gate.save(out/f'gate_{seed}.npz')

        rows += block
        done.append(seed)

        counts[str(seed)] = calls

        finish()

        print(
            'Completed', seed,
            'elapsed', round(budget.elapsed(), 2),
            flush=True
        )

    finish()
    print(out)


if __name__ == '__main__':
    main()
