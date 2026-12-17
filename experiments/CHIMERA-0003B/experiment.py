
"""GENESIS CHIMERA-0003B — SYMBIOSIS."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import argparse, csv, hashlib, json, sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'experiments/DREAM-0003'))

from src.architectures import aeon, aeon_s, aeon_s2, trinity
from src.checkpointing import load, save
from src.checkpointing.checkpoint import state_digest

import phantasia as ph
import dream_diagnostics as dd


PATHS = {
    **ph.PATHS,
    'AEON-S': (
        ROOT/'checkpoints/aeon_s'
        /'serial_v01_seed46_world47000.gcp'
    )
}

VARIANTS = {
    'AEON-S2-K1': 1,
    'AEON-S2-K5': 5
}


# =====================================================
# 1. ARCHITECTURE AND DEVELOPMENT
# =====================================================

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def new_brain(name, seed, world, budget, calibration=None):
    if name in VARIANTS:
        return aeon_s2.create(
            seed, world,
            k=VARIANTS[name],
            budget=budget,
            calibration=calibration
        )

    if name == 'AEON-S':
        return aeon_s.create(
            seed, world,
            budget=budget,
            calibration=calibration
        )

    return aeon.AEON(
        seed, world, 'ADAM_TRINITY',
        calibration or aeon.calibrate(seed, budget)
    )


def calibrate(name, seed, budget):
    if name in VARIANTS:
        return aeon_s2.calibrate(
            seed, budget, VARIANTS[name]
        )

    return (
        aeon_s if name == 'AEON-S' else aeon
    ).calibrate(seed, budget)


def develop(name, seed, world, budget, cal=None):
    b = new_brain(
        name, seed, world, budget, deepcopy(cal)
    )

    r = b.advance(600, True, budget)

    assert r['age'] == 600 and r['survived']
    return b


# =====================================================
# 2. FROZEN SURVIVAL DIAGNOSTICS
# =====================================================

def ablate(b, mode):
    # All interventions occur on independent copies.

    if mode == 'BASE_ONLY':
        b.influence = 0.

    if mode == 'NO_FORECAST':
        b.use_prediction = False

    if mode == 'FORECAST_ONLY':
        # Retain ADAM and forecast contributions.
        b.V[:, :64] = 0.

    if mode == 'RESIDUAL_ONLY':
        # Retain residual and forecast contributions.
        b.W[:] = 0.

    return b


# =====================================================
# 3. COGNITIVE REPRESENTATIONS
# =====================================================

def features(b, name, perm, s, mask):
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

        native = cognitive = r['features'][:-1]

    else:
        obs = ph.aeon_observation(s, perm)

        b.trial.observation = obs.copy()
        b.trial.x = b.trial.adam.features(
            obs, b.world.energy
        )

        # Inject noise after encoding.
        # Only the cognitive branch is corrupted.

        code = b.code
        encode = code.encode

        code.encode = lambda x: np.where(
            mask, -encode(x), encode(x)
        )

        try:
            b.observe(False)
        finally:
            del code.encode

        C, E = b.C, b.E

        pc, pe = (
            b.feature_map.pca_c,
            b.feature_map.pca_e
        )

        native = np.r_[b.trial.x, b.z]

        cognitive = (
            b.native_cognitive
            if name in VARIANTS
            else b.z
        )

    p = np.r_[
        pc.transform(C[None])[0],
        pe.transform(E[None])[0]
    ]

    return {
        'CE_raw': np.r_[C, E],

        'CE_quadratic':
            trinity.quadratic_features(p[None])[0],

        'cognitive': cognitive.copy(),

        'native': native.copy()
    }


def collect(
    parent, name, perm, episodes,
    start, noise, seed, budget
):
    rng = np.random.default_rng(seed)
    X, Y = {}, []

    for seq in episodes:
        budget.check()
        b = deepcopy(parent)

        tag = (
            'TRINITY'
            if name == 'TRINITY'
            else 'AEON'
        )

        before = ph.protected(b, tag)

        for t, s in enumerate(seq[:-1]):
            mask = rng.random(64) < noise

            f = features(
                b, name, perm, int(s), mask
            )

            if t >= start:
                Y.append((
                    seq[t],
                    seq[t-2],
                    seq[t+1]
                ))

                for k, v in f.items():
                    X.setdefault(k, []).append(v.copy())

        ph.assert_protected(
            before, ph.protected(b, tag)
        )

    return (
        {k: np.stack(v) for k, v in X.items()},
        np.asarray(Y, int)
    )


# =====================================================
# 4. MAIN EXPERIMENT
# =====================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--mode',
        choices=['pilot', 'standard'],
        default='pilot'
    )

    ap.add_argument(
        '--suite',
        choices=['all', 'life', 'cognition'],
        default='all'
    )

    ap.add_argument(
        '--max-seconds',
        type=float,
        default=300
    )

    a = ap.parse_args()
    pilot = a.mode == 'pilot'

    budget = trinity.RuntimeBudget(a.max_seconds)

    out = (
        HERE/'results'
        /datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    )

    out.mkdir(parents=True)

    hashes = {
        k: sha(p) for k, p in PATHS.items()
    }

    modules = (
        aeon, aeon_s, aeon_s2,
        trinity, ph, dd
    )

    source = {
        m.__name__: sha(Path(m.__file__))
        for m in modules
    }

    parents = {
        k: load(p, trusted=True)
        for k, p in PATHS.items()
    }

    # Persistent new reference individuals.

    for name in VARIANTS:
        p = (
            ROOT/'checkpoints/aeon_s2'
            /f'{name}_seed46_world47000.gcp'
        )

        meta = p.with_suffix('.json')

        if p.exists():
            assert json.loads(meta.read_text()) == {
                'source': source,
                'checkpoint': sha(p)
            }

            parents[name] = load(p, trusted=True)

        else:
            assert not meta.exists()

            parents[name] = develop(
                name, 46, 47000, budget
            )

            save(parents[name], p, label=name)

            meta.write_text(json.dumps({
                'source': source,
                'checkpoint': sha(p)
            }, indent=2))

    digests = {
        k: state_digest(b)
        for k, b in parents.items()
    }

    new_paths = {
        k: (
            ROOT/'checkpoints/aeon_s2'
            /f'{k}_seed46_world47000.gcp'
        )
        for k in VARIANTS
    }

    new_hashes = {
        k: sha(p) for k, p in new_paths.items()
    }

    life, cognition, done = [], [], []

    def finish():
        assert hashes == {
            k: sha(p) for k, p in PATHS.items()
        }

        assert new_hashes == {
            k: sha(p) for k, p in new_paths.items()
        }

        assert source == {
            m.__name__: sha(Path(m.__file__))
            for m in modules
        }

        assert digests == {
            k: state_digest(b)
            for k, b in parents.items()
        }

        for file, rows in [
            ('life.csv', life),
            ('cognition.csv', cognition)
        ]:
            if rows:
                tmp = out/(file+'.tmp')

                with tmp.open('w', newline='') as f:
                    w = csv.DictWriter(
                        f, fieldnames=list(rows[0])
                    )
                    w.writeheader()
                    w.writerows(rows)

                tmp.replace(out/file)

        (out/'decision.json').write_text(
            json.dumps(dict(
                experiment='CHIMERA-0003B',
                mode=a.mode,
                suite=a.suite,
                completed=done,
                elapsed=budget.elapsed(),
                checkpoint_hashes=hashes,
                new_checkpoint_hashes=new_hashes,
                source_hashes=source,
                checkpoints_unchanged=True
            ), indent=2)
        )

    finish()

    try:

        # =============================================
        # 5. SURVIVAL AND ABLATIONS
        # =============================================

        if a.suite in ('all', 'life'):

            seeds = [46] if pilot else range(42, 47)
            worlds = [47000] if pilot else range(47000, 47003)

            for seed in seeds:
                for name in ('AEON-S', *VARIANTS):

                    cal = calibrate(name, seed, budget)

                    for world in worlds:

                        b = (
                            deepcopy(parents[name])
                            if (seed, world) == (46, 47000)
                            else develop(
                                name, seed, world,
                                budget, cal
                            )
                        )

                        modes = [
                            ('normal_frozen', 'FULL', False, False)
                        ]

                        if name in VARIANTS:
                            modes += [
                                ('normal_adaptive', 'FULL', True, False),
                                ('stress_adaptive', 'FULL', True, True)
                            ]

                        else:
                            modes += [
                                ('normal_frozen', m, False, False)

                                for m in (
                                    'BASE_ONLY',
                                    'NO_FORECAST',
                                    'FORECAST_ONLY',
                                    'RESIDUAL_ONLY'
                                )
                            ]

                        block = []
                        before = state_digest(b)

                        for phase, mode, learning, stress in modes:
                            budget.check()

                            c = ablate(deepcopy(b), mode)

                            r = c.advance(
                                300, learning, budget,
                                stress=stress
                            )

                            block.append(dict(
                                system=name,
                                seed=seed,
                                world=world,
                                phase=phase,
                                mode=mode,
                                **r
                            ))

                        assert state_digest(b) == before

                        life += block

                        done.append([
                            'life', name, seed, world
                        ])

                        finish()
                        print(done[-1], flush=True)

        # =============================================
        # 6. MEMORY AND NOISY PREDICTION
        # =============================================

        if a.suite in ('all', 'cognition'):

            for seed in ([202] if pilot else range(202, 207)):

                rng = np.random.default_rng(seed*1000+1)
                perm = rng.permutation(4)

                train = [
                    ph.episode(
                        rng,
                        24 if pilot else 32,
                        'delayed_modular',
                        .15
                    )
                    for _ in range(12 if pilot else 20)
                ]

                test = [
                    ph.prompt_episode(
                        rng, 5, 8,
                        'delayed_modular'
                    )
                    for _ in range(12 if pilot else 24)
                ]

                block = []

                for name, b in parents.items():

                    X, Y = collect(
                        b, name, perm, train,
                        2, 0.,
                        seed+80000, budget
                    )

                    for noise in (0., .1, .2):

                        T, V = collect(
                            b, name, perm, test,
                            4, noise,
                            seed+90000, budget
                        )

                        assert len(V) == 8*len(test)

                        for stage in X:

                            # Combined native features contain
                            # uncorrupted ADAM sensory inputs.
                            # Exclude them from noisy tests.

                            if noise and stage == 'native':
                                continue

                            method, pred = next(
                                dd.probes(X[stage], T[stage], Y)
                            )

                            assert method == 'linear_full'

                            for i, target in (
                                (1, 'lag2'),
                                (2, 'next')
                            ):
                                block.append(dict(
                                    system=name,
                                    seed=seed,
                                    noise=noise,
                                    stage=stage,
                                    target=target,
                                    width=X[stage].shape[1],
                                    accuracy=float(
                                        np.mean(pred[:, i] == V[:, i])
                                    )
                                ))

                cognition += block
                done.append(['cognition', seed])

                finish()
                print(done[-1], flush=True)

    except trinity.p3.BudgetExceeded:
        print('Budget reached; completed blocks saved.')

    finish()
    print(out)


if __name__ == '__main__':
    main()
