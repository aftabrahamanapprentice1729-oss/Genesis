"""GENESIS DREAM-0004 — ONEIROS."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
import argparse, csv, hashlib, json, sys, time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.architectures import aeon, trinity
from src.checkpointing import load
from src.checkpointing.checkpoint import state_digest

PATHS = {
    'AEON': ROOT/'checkpoints/aeon/juvenile_seed46_world47000.gcp',
    'TRINITY': ROOT/'checkpoints/trinity/synapse_seed172_train1200.gcp'
}

H, PROMPT, SLIP, GAMMA = 4, 5, .20, .95

MODES = (
    'NO_OFFLINE', 'REAL_REPLAY', 'DREAM_MEAN',
    'DREAM_SYMBOL_SAMPLE', 'DREAM_SAMPLE', 'EXTRA_REAL'
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# 1. STOCHASTIC ENVIRONMENT

def transition(h, a, u):
    return (h[-1] + h[-3] + 1 + 2*a + int(u < SLIP)) % 4

def reward(s):
    return float(s == 0)


# 2. PERMANENT NEURAL ARCHITECTURES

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
                o.W, o.V, o.world_model.W, o.world_model.P,
                o.memory.W, o.encoder.W, o.memory.writes,
                {k: v for k, v in vars(o.world).items()
                 if k != 'rng'},
                o.world.rng.bit_generator.state,
                o.trial.rng.bit_generator.state
            ))

        return deepcopy((
            o.memory.W, o.encoder.W, o.learner.W,
            o.learner.P, o.memory.writes
        ))

    def verify(self):
        for a, b in zip(self.before, self.protected()):
            if isinstance(a, np.ndarray):
                np.testing.assert_array_equal(a, b)
            else:
                assert a == b

    def observe(self, s):
        o = self.o

        if self.name == 'TRINITY':
            # Preserve serial RATE-S -> CHRONOS/EQUINOX.
            p = o.patterns[self.perm[s]]
            r = o.observe(np.repeat(p[None], 5, axis=0))
            C, E = r['C'], r['E']
            pc, pe = o.pca_c, o.pca_e

        else:
            # Preserve AEON's parallel processing.
            obs = np.zeros(9)
            obs[self.perm[s]], obs[8] = 1., 1.
            o.trial.observation = obs.copy()
            o.trial.x = o.trial.adam.features(
                obs, o.world.energy
            )
            o.observe(False)
            C, E = o.C, o.E
            pc, pe = o.feature_map.pca_c, o.feature_map.pca_e

        p = np.r_[
            pc.transform(C[None])[0],
            pe.transform(E[None])[0]
        ]

        assert p.shape == (
            (16,) if self.name == 'AEON' else (24,)
        )
        assert np.isfinite(p).all()
        return p


def prompt_probe(name, brain, perm, h):
    b = Probe(name, brain, perm)
    for s in h:
        p = b.observe(s)
    return b, p


def real_episode(name, brain, perm, prompt, actions, noise):
    h = list(prompt)
    b, p = prompt_probe(name, brain, perm, h)
    rows = []

    for t, (a, u) in enumerate(zip(actions, noise)):
        s = transition(h, int(a), u)
        q = b.observe(s)
        rows.append((t, p, int(a), s, reward(s), q))
        h.append(s)
        p = q

    b.verify()
    return rows


# 3. RIDGE REGRESSION

def ridge(X, Y, lam):
    X = np.c_[X, np.ones(len(X))]
    R = np.eye(X.shape[1]) * lam
    R[-1, -1] = 0

    return np.linalg.solve(
        X.T @ X / len(X) + R,
        X.T @ Y / len(X)
    )


# 4. LEARNED LATENT WORLD MODEL

class Model:
    def __init__(self, rows):
        P = np.stack([r[1] for r in rows])
        Q = np.stack([r[5] for r in rows])
        A = np.array([r[2] for r in rows])
        S = np.array([r[3] for r in rows])
        R = np.array([r[4] for r in rows])

        self.mu = P.mean(0)
        self.sd = np.where(P.std(0) > 1e-6, P.std(0), 1.)
        Z, T = self.encode(P), self.encode(Q)

        F = trinity.quadratic_features(Z)
        self.fm = F.mean(0)
        self.fs = np.where(F.std(0) > 1e-6, F.std(0), 1.)
        F = self.features(Z)

        # Matched 32-dimensional value-learning interface.
        _, _, vt = np.linalg.svd(F, full_matrices=False)
        self.vproj = vt[:32].T
        assert self.vproj.shape[1] == 32

        # Action-conditioned future-symbol prediction.
        self.symbol = np.stack([
            ridge(F[A == a], np.eye(4)[S[A == a]], .02)
            for a in range(2)
        ])

        self.dynamics, self.res = [], []

        # Learn conditional latent dynamics.
        for s in range(4):
            x, y = Z[S == s], T[S == s]
            assert len(x) > 10
            W = ridge(x, y, .001)
            self.dynamics.append(W)
            self.res.append(
                y - np.c_[x, np.ones(len(x))] @ W
            )

        # Rewards learned from actual experiences.
        self.rewards = np.array([
            R[S == s].mean() for s in range(4)
        ])

    def encode(self, p):
        return (p - self.mu) / self.sd

    def features(self, z):
        F = trinity.quadratic_features(np.atleast_2d(z))
        return np.clip((F - self.fm) / self.fs, -8, 8)

    def value_features(self, z):
        return self.features(z) @ self.vproj

    def probs(self, z, a):
        scores = np.r_[self.features(z)[0], 1.] @ self.symbol[a]
        p = np.maximum(scores, 1e-6)
        return p / p.sum()

    def advance(self, z, s, rng=None):
        q = np.r_[z, 1.] @ self.dynamics[s]

        if rng is not None:
            q += self.res[s][rng.integers(len(self.res[s]))]

        assert np.isfinite(q).all()
        return np.clip(q, -8, 8), int(np.sum(np.abs(q) > 8))

    def save(self, path):
        np.savez_compressed(
            path,
            mu=self.mu, sd=self.sd,
            fm=self.fm, fs=self.fs,
            vproj=self.vproj,
            symbol=self.symbol,
            dynamics=np.stack(self.dynamics),
            rewards=self.rewards,
            **{f'residual_{s}': r for s, r in enumerate(self.res)}
        )


def encode_rows(model, rows):
    return [
        (t, model.encode(p), a, r, model.encode(q))
        for t, p, a, s, r, q in rows
    ]


# 5. DREAM GENERATION

def dream(model, first, actions, mode, rng, res_rng):
    z = first.copy()
    rows, clipped = [], 0

    for t, a in enumerate(actions):
        a = int(a)
        p = model.probs(z, a)

        s = int(
            p.argmax() if mode == 'DREAM_MEAN'
            else rng.choice(4, p=p)
        )

        q, c = model.advance(
            z, s, res_rng if mode == 'DREAM_SAMPLE' else None
        )

        rows.append((t, z, a, model.rewards[s], q))
        clipped += c
        z = q

    return rows, clipped


# 6. OFFLINE VALUE LEARNING

def fit_policy(model, rows):
    W = [None] * H

    for t in reversed(range(H)):
        batch = [r for r in rows if r[0] == t]
        z = np.stack([r[1] for r in batch])
        a = np.array([r[2] for r in batch])
        y = np.array([r[3] for r in batch])
        F = model.value_features(z)

        if t + 1 < H:
            q = np.stack([r[4] for r in batch])
            v = np.c_[
                model.value_features(q),
                np.ones(len(q))
            ] @ W[t+1].T

            y += GAMMA * np.clip(v, 0, H-t-1).max(1)

        W[t] = np.stack([
            ridge(F[a == k], y[a == k], .03)
            for k in range(2)
        ])

    return np.stack(W)


# 7. CONTROL POLICIES

def history_policy(prompts, actions, noise):
    counts = np.ones((4, 4, 4, 2, 4)) * .1
    rs, rn = np.zeros(4), np.zeros(4)

    for h, acts, us in zip(prompts, actions, noise):
        h = list(h)
        for a, u in zip(acts, us):
            s = transition(h, int(a), u)
            counts[(*h[-3:], a, s)] += 1
            rs[s] += reward(s)
            rn[s] += 1
            h.append(s)

    assert np.all(rn > 0)
    rs /= rn
    prob = counts / counts.sum(axis=-1, keepdims=True)
    V = np.zeros((4, 4, 4))
    policy = np.zeros((H, 4, 4, 4), int)

    for t in reversed(range(H)):
        Q = np.zeros((4, 4, 4, 2))

        for i, j, k, a in np.ndindex(4, 4, 4, 2):
            Q[i, j, k, a] = sum(
                prob[i, j, k, a, s] *
                (rs[s] + GAMMA * V[j, k, s])
                for s in range(4)
            )

        policy[t] = Q.argmax(-1)
        V = Q.max(-1)

    return policy


@lru_cache(None)
def oracle(h, t):
    if t == H:
        return 0., 0

    values = []

    for a in range(2):
        v = 0.
        for u, p in ((0., SLIP), (1., 1-SLIP)):
            s = transition(h, a, u)
            v += p * (
                reward(s) +
                GAMMA * oracle((*h[1:], s), t+1)[0]
            )
        values.append(v)

    return max(values), int(np.argmax(values))


# 8. REAL ENVIRONMENT EVALUATION

def evaluate(name, brain, perm, model, W, prompt, noise):
    h = list(prompt)
    b, p = prompt_probe(name, brain, perm, h)
    ret, total = 0., 0.

    for t, u in enumerate(noise):
        f = np.r_[model.value_features(model.encode(p))[0], 1.]
        a = int(np.argmax(W[t] @ f))
        s = transition(h, a, u)
        r = reward(s)

        total += r
        ret += GAMMA**t * r
        h.append(s)
        p = b.observe(s)

    b.verify()
    return ret, total


# 9. RESULT STORAGE

def write(path, rows):
    if rows:
        tmp = path.with_suffix('.tmp')

        with tmp.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        tmp.replace(path)


# 10. MAIN EXPERIMENT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['pilot', 'standard'],
                    default='pilot')
    ap.add_argument('--max-seconds', type=float)
    args = ap.parse_args()

    pilot = args.mode == 'pilot'
    seeds = [402] if pilot else list(range(402, 407))
    n = 48 if pilot else 96
    ne = 12 if pilot else 32

    budget = trinity.RuntimeBudget(
        args.max_seconds or (60 if pilot else 300)
    )

    start = time.perf_counter()
    out = HERE/'results'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)

    hashes = {k: sha(v) for k, v in PATHS.items()}
    brains = {k: load(v, trusted=True) for k, v in PATHS.items()}
    parent = {k: state_digest(v) for k, v in brains.items()}

    results, diagnostics, done = [], [], []

    assert isinstance(brains['AEON'], aeon.AEON)
    assert isinstance(brains['TRINITY'], trinity.Trinity)

    def finish():
        assert hashes == {k: sha(v) for k, v in PATHS.items()}
        assert parent == {k: state_digest(v) for k, v in brains.items()}

        summary = []

        for name in (*brains, 'CONTROL'):
            for mode in (*MODES, 'ORACLE', 'RANDOM', 'HISTORY'):
                g = [
                    r for r in results
                    if r['system'] == name and r['mode'] == mode
                ]

                if g:
                    summary.append(dict(
                        system=name, mode=mode, seeds=len(done),
                        return_mean=float(np.mean([r['return_'] for r in g])),
                        reward_mean=float(np.mean([r['reward'] for r in g]))
                    ))

        write(out/'episodes.csv', results)
        write(out/'diagnostics.csv', diagnostics)
        write(out/'summary.csv', summary)

        seed_summary = []

        for seed in done:
            for r in summary:
                g = [
                    x for x in results
                    if x['seed'] == seed
                    and x['system'] == r['system']
                    and x['mode'] == r['mode']
                ]

                seed_summary.append(dict(
                    seed=seed,
                    system=r['system'],
                    mode=r['mode'],
                    return_mean=float(np.mean([x['return_'] for x in g])),
                    reward_mean=float(np.mean([x['reward'] for x in g]))
                ))

        write(out/'seed_summary.csv', seed_summary)

        tmp = out/'decision.tmp'
        tmp.write_text(json.dumps(dict(
            experiment='DREAM-0004',
            requested=seeds,
            completed=done,
            complete=done == seeds,
            checkpoint_hashes=hashes,
            checkpoints_unchanged=True,
            real_episodes=n,
            augmentation_episodes=n,
            evaluation_episodes=ne,
            elapsed=time.perf_counter()-start,
            summary=summary
        ), indent=2))
        tmp.replace(out/'decision.json')

    finish()

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(4)
        prompts = rng.integers(4, size=(n, PROMPT))
        actions = rng.integers(2, size=(n, H))
        noise = rng.random((n, H))
        indices = rng.integers(n, size=n)
        extra_noise = rng.random((n, H))

        test = rng.integers(4, size=(ne, PROMPT))
        test_noise = rng.random((ne, H))
        test_actions = rng.integers(2, size=(ne, H))

        block, db, models = [], [], {}

        try:
            for name, brain in brains.items():
                archive = []

                for h, a, u in zip(prompts, actions, noise):
                    budget.check()
                    archive.append(
                        real_episode(name, brain, perm, h, a, u)
                    )

                real = [r for ep in archive for r in ep]
                model = Model(real)
                base = encode_rows(model, real)

                aug = {k: [] for k in MODES}
                clips = {k: 0 for k in MODES}

                for j, i in enumerate(indices):
                    budget.check()

                    aug['REAL_REPLAY'] += encode_rows(
                        model, archive[i]
                    )

                    extra = real_episode(
                        name, brain, perm, prompts[i],
                        actions[i], extra_noise[j]
                    )
                    aug['EXTRA_REAL'] += encode_rows(model, extra)

                    for mode in (
                        'DREAM_MEAN',
                        'DREAM_SYMBOL_SAMPLE',
                        'DREAM_SAMPLE'
                    ):
                        gen = np.random.default_rng(
                            np.random.SeedSequence([seed, j, 771])
                        )
                        res_rng = np.random.default_rng(
                            np.random.SeedSequence([seed, j, 772])
                        )

                        ep, c = dream(
                            model,
                            model.encode(archive[i][0][1]),
                            actions[i], mode, gen, res_rng
                        )
                        aug[mode] += ep
                        clips[mode] += c

                policies = {
                    k: fit_policy(model, base + aug[k])
                    for k in MODES
                }

                br, modal, mse, persist = [], [], [], []

                for ep, (h, u, a) in enumerate(
                    zip(test, test_noise, test_actions)
                ):
                    budget.check()

                    # Independent predictive-model diagnostics.
                    diagnostic = real_episode(
                        name, brain, perm, h, a, u
                    )

                    for _, p, act, s, r, q in diagnostic:
                        z, target = model.encode(p), model.encode(q)
                        prob = model.probs(z, act)
                        y = np.eye(4)[s]

                        br.append(np.sum((prob-y)**2))
                        modal.append(np.sum((np.eye(4)[prob.argmax()]-y)**2))
                        mse.append(np.mean((model.advance(z,s)[0]-target)**2))
                        persist.append(np.mean((z-target)**2))

                    # Frozen evaluation of all learned policies.
                    for mode, W in policies.items():
                        budget.check()

                        v, r = evaluate(
                            name, brain, perm, model, W, h, u
                        )

                        block.append(dict(
                            seed=seed, system=name,
                            mode=mode, episode=ep,
                            return_=v, reward=r
                        ))

                for mode in MODES:
                    db.append(dict(
                        seed=seed,
                        system=name,
                        mode=mode,
                        real_rows=len(base),
                        added_rows=len(aug[mode]),
                        clipped_coordinates=clips[mode],
                        brier=float(np.mean(br)),
                        modal_brier=float(np.mean(modal)),
                        conditional_mse=float(np.mean(mse)),
                        persistence_mse=float(np.mean(persist)),
                        policy_parameters=policies[mode].size,
                        symbol_parameters=model.symbol.size,
                        latent_dimensions=len(model.mu)
                    ))

                assert all(
                    W.size == H*2*33 and np.isfinite(W).all()
                    for W in policies.values()
                )

                models[name] = (model, policies)
                print(seed, name, 'complete', flush=True)

            # Evaluate mathematical control agents.
            hp = history_policy(prompts, actions, noise)

            for ep, (h, u, acts) in enumerate(
                zip(test, test_noise, test_actions)
            ):
                for mode in ('ORACLE', 'RANDOM', 'HISTORY'):
                    history = list(h)
                    v = r = 0.

                    for t in range(H):
                        if mode == 'ORACLE':
                            a = oracle(tuple(history[-3:]), t)[1]
                        elif mode == 'HISTORY':
                            a = int(hp[(t, *history[-3:])])
                        else:
                            a = int(acts[t])

                        s = transition(history, a, u[t])
                        x = reward(s)
                        history.append(s)
                        v += GAMMA**t * x
                        r += x

                    block.append(dict(
                        seed=seed, system='CONTROL',
                        mode=mode, episode=ep,
                        return_=v, reward=r
                    ))

            assert len(block) == (2*len(MODES)+3)*ne

            assert len({
                (r['system'], r['mode'], r['episode'])
                for r in block
            }) == len(block)

        except trinity.p3.BudgetExceeded:
            print('Budget reached: incomplete seed discarded.')
            break

        # Persist learned imagination models and policies.
        for name, (model, policies) in models.items():
            model.save(out/f'{name}_{seed}_model.npz')

            np.savez_compressed(
                out/f'{name}_{seed}_policies.npz',
                perm=perm, **policies
            )

        results += block
        diagnostics += db
        done.append(seed)
        finish()

    finish()
    print('Completed:', done, 'Results:', out)


if __name__ == '__main__':
    main()