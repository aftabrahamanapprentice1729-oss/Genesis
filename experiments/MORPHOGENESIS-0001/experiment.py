
"""MORPH-0001: paired internal plasticity."""

from pathlib import Path
from copy import deepcopy
import argparse, csv, hashlib, json, sys, time
import importlib.util
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

from src.architectures import adam, trinity
from src.architectures.plasticity import Plasticity
from src.checkpointing.checkpoint import state_digest

spec = importlib.util.spec_from_file_location(
    'common_ground',
    ROOT/'experiments/EDEN-0007/experiment.py'
)

cg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cg
spec.loader.exec_module(cg)

NAMES = ('AEON-S2-K1', 'AEON')
MODES = ('FIXED', 'STDP', 'R_STDP')

PHASES = (
    'normal_adaptive',
    'normal_frozen',
    'stress_adaptive'
)


# =====================================================
# 1. NEURAL CORE AND PARAMETER PROTECTION
# =====================================================

def core(o):
    return o.brain.trial.adam.agent.brain


def protected(o):
    b = o.brain
    c = core(o)

    return state_digest((
        b.W,
        b.V,
        b.world_model.W,
        b.world_model.P,
        b.encoder.W,
        b.feature_map,
        c.input_weights,
        c.network.v_threshold
    ))


# =====================================================
# 2. DEVELOPMENT WITH INTERNAL PLASTICITY
# =====================================================

def advance(o, p, steps, learning, stress, budget):

    w = o.world
    net = core(o).network

    age = w.age
    food = w.food_eaten
    coll = w.collisions
    support = w.total_support

    old = net.W.copy()
    fixed = protected(o)
    frozen = o.frozen_state()

    energy = [w.energy]
    reward = 0.
    start = time.perf_counter()

    p.reset_metrics(net)

    with p.capture(net, learning):

        for i in range(steps):

            if w.done:
                break

            if i % 16 == 0:
                budget.check()

            if stress and i >= 150:
                w.FOOD_ENERGY = 15.

            a = int(o.rng.choice(
                4,
                p=adam.policy(o.W @ o.x, 'softmax')
            ))

            t = w.transition(a)

            r = adam.old.calculate_reward(
                'clipped', t
            )

            reward += r
            o.recent_food = float(t['ate'])

            # Reward precedes the next observation.
            # No future spikes influence this update.

            p.reward(net, r, learning)

            nxt = (
                o.observe(t['observation'], learning)
                if t['alive'] else None
            )

            if nxt is not None:
                p.end_window()

            if learning:

                adam.learn(
                    o.W, o.x, a, r, nxt,
                    not t['alive'], 'softmax'
                )

            o.x = nxt
            energy.append(w.energy)

    p.check(net)

    assert protected(o) == fixed

    if not learning:

        assert frozen == o.frozen_state()

        np.testing.assert_array_equal(
            net.W, old
        )

    if p.mode == 'FIXED':

        np.testing.assert_array_equal(
            net.W, p.initial
        )

    z = net.W[p.idx]
    init = p.initial[p.idx]

    return dict(
        age=w.age-age,

        survived=int(
            w.alive and w.age-age == steps
        ),

        food=w.food_eaten-food,
        collisions=w.collisions-coll,
        support=w.total_support-support,

        mean_energy=float(np.mean(energy)),
        reward=reward,

        mean_hz=float(
            p.count.sum()*1000
            / max(1, p.ms*net.n)
        ),

        silent_fraction=(
            p.silent/max(1, p.windows)
        ),

        peak_neuron_hz=p.peak,

        relative_weight_change=float(
            np.linalg.norm(z-init)
            / np.linalg.norm(init)
        ),

        changed_links=int(
            np.count_nonzero(
                np.abs(z-init) > 1e-10
            )
        ),

        phase_weight_change=float(
            np.linalg.norm(net.W-old)
        ),

        bound_fraction=float(np.mean(
            (z <= p.low+1e-10)
            | (z >= p.high-1e-10)
        )),

        elapsed=time.perf_counter()-start
    )


# =====================================================
# 3. REPRESENTATION RETENTION PROBE
# =====================================================

def probe_data(o, seed):

    rng = np.random.default_rng(seed+93000)

    patterns = rng.integers(
        0, 2, size=(4, 9)
    )

    seq = rng.integers(
        0, 4, size=(16, 16)
    )

    c = deepcopy(core(o))
    c.reset_brain = False

    X, Y = [], []

    for ep in seq:

        c.network.reset()

        for i, s in enumerate(ep):

            x = c.neural_features(
                np.r_[patterns[s], np.zeros(3)]
            )

            if i >= 2:
                X.append(x)
                Y.append((s, ep[i-2]))

    return np.asarray(X), np.asarray(Y)


def fit_probe(X, Y):

    n = len(X)//2

    x = np.c_[X[:n], np.ones(n)]

    return np.linalg.solve(
        x.T @ x + .02*np.eye(x.shape[1]),
        x.T @ np.eye(4)[Y[:n]].reshape(n, 8)
    )


def probe(o, seed, ref):

    X, Y = probe_data(o, seed)
    X0, Y0, W = ref

    assert np.array_equal(Y, Y0)

    n = len(X)//2

    pred = (
        np.c_[X[n:], np.ones(n)] @ W
    ).reshape(-1, 2, 4).argmax(2)

    acc = (pred == Y[n:]).mean(0)

    return dict(

        current_accuracy=float(acc[0]),

        lag2_accuracy=float(acc[1]),

        response_rmse=float(np.sqrt(
            np.mean((X[n:]-X0[n:])**2)
        ))
    )


# =====================================================
# 4. RESULT STORAGE
# =====================================================

def sha(p):
    return hashlib.sha256(
        p.read_bytes()
    ).hexdigest()


def atomic(p, v):
    t = p.with_suffix('.tmp')

    t.write_text(json.dumps(v, indent=2))
    t.replace(p)


def write(p, rows):

    if not rows:
        return

    t = p.with_suffix('.tmp')

    with t.open('w', newline='') as f:

        w = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        w.writeheader()
        w.writerows(rows)

    t.replace(p)


# =====================================================
# 5. EXPERIMENT CONFIGURATION
# =====================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--mode',
        choices=('pilot', 'standard'),
        default='pilot'
    )

    ap.add_argument(
        '--max-seconds',
        type=float,
        default=300
    )

    a = ap.parse_args()

    seeds = (
        [41] if a.mode == 'pilot'
        else list(range(42, 47))
    )

    worlds = (
        [46999] if a.mode == 'pilot'
        else list(range(47000, 47003))
    )

    budget = trinity.RuntimeBudget(
        a.max_seconds
    )

    out = HERE/'results'/a.mode
    out.mkdir(parents=True, exist_ok=True)

    sources = {
        str(p.relative_to(ROOT)): sha(p)
        for p in (ROOT/'src').rglob('*.py')
    }

    sources.update({
        str(p.relative_to(ROOT)): sha(p)
        for p in (
            Path(__file__), Path(cg.__file__)
        )
    })

    old = {
        str(p.relative_to(ROOT)): sha(p)
        for p in ROOT.rglob('*.gcp')
        if 'MORPH-0001' not in p.parts
    }

    manifest = dict(
        seeds=seeds,
        worlds=worlds,
        sources=sources,
        checkpoints=old,
        numpy=np.__version__
    )

    mp = out/'manifest.json'

    if mp.exists():

        assert json.loads(
            mp.read_text()
        ) == manifest

    else:
        atomic(mp, manifest)

    done = {}


    # =================================================
    # 6. RESUME COMPLETED SEEDS
    # =================================================

    for s in seeds:

        f = out/f'seed_{s}.json'

        if f.exists():

            d = json.loads(f.read_text())

            assert len(d['life']) == (
                len(NAMES)*len(MODES)
                *len(worlds)*4
            )

            assert len(d['probe']) == (
                len(NAMES)*(1+len(MODES))
            )

            done[s] = d


    def finish():

        assert all(
            sha(ROOT/p) == h

            for p, h in {
                **sources, **old
            }.items()
        )

        write(
            out/'life.csv',
            [
                r for s in sorted(done)
                for r in done[s]['life']
            ]
        )

        write(
            out/'probe.csv',
            [
                r for s in sorted(done)
                for r in done[s]['probe']
            ]
        )

        atomic(
            out/'decision.json',

            dict(
                experiment='MORPH-0001',
                mode=a.mode,
                requested=seeds,
                completed=sorted(done),
                complete=sorted(done) == seeds,
                elapsed_this_run=budget.elapsed(),
                **manifest
            )
        )

    finish()


    # =================================================
    # 7. PAIRED DEVELOPMENTAL EXPERIMENT
    # =================================================

    for seed in seeds:

        if seed in done:
            continue

        life, probes = [], []

        try:

            for name in NAMES:

                cal = cg.calibrate(
                    name, seed, budget
                )

                for world in worlds:

                    budget.check()

                    birth = cg.Organism(
                        name, seed, world, cal, 152
                    )

                    parent = state_digest(birth)

                    ref = None

                    if world == worlds[0]:

                        X, Y = probe_data(
                            birth, seed
                        )

                        ref = (
                            X, Y, fit_probe(X, Y)
                        )

                        probes.append(dict(
                            system=name,
                            seed=seed,
                            world=world,
                            mode='BIRTH',
                            **probe(birth, seed, ref)
                        ))

                    for mode in MODES:

                        o = deepcopy(birth)

                        p = Plasticity(
                            core(o).network, mode
                        )

                        info = dict(
                            system=name,
                            seed=seed,
                            world=world,
                            mode=mode
                        )

                        # Juvenile development.

                        r = advance(
                            o, p, 600,
                            True, False, budget
                        )

                        assert r['age'] == 600
                        assert r['survived']

                        life.append(dict(
                            **info,
                            phase='juvenile',
                            **r
                        ))

                        if ref is not None:

                            probes.append(dict(
                                **info,
                                **probe(o, seed, ref)
                            ))

                        before = state_digest(o)

                        # Independent adult branches.

                        for phase in PHASES:

                            c, q = deepcopy((o, p))

                            r = advance(
                                c, q, 300,

                                phase != 'normal_frozen',

                                phase == 'stress_adaptive',

                                budget
                            )

                            life.append(dict(
                                **info,
                                phase=phase,
                                **r
                            ))

                        assert state_digest(o) == before

                    assert state_digest(birth) == parent

                    print(
                        seed, name, world,
                        'complete', flush=True
                    )

        except trinity.p3.BudgetExceeded:

            print(
                'Budget reached; rerun to resume.',
                flush=True
            )

            break

        d = dict(
            life=life,
            probe=probes
        )

        atomic(
            out/f'seed_{seed}.json', d
        )

        done[seed] = d
        finish()

    finish()
    print(out)


if __name__ == '__main__':
    main()
