
"""
PROJECT GENESIS
CHIMERA-0003 — CONVERGENCE

AEON-S v0.1 historical benchmark runner.

Permanent neural architectures.
Matched historical experimental protocols.
No modification of previous experiments.
"""

from pathlib import Path
from copy import deepcopy
from datetime import datetime

import argparse
import csv
import hashlib
import importlib.util
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

from src.architectures import aeon, aeon_s, trinity
from src.checkpointing import load, save
from src.checkpointing.checkpoint import state_digest


# =====================================================
# 1. CONFIGURATION
# =====================================================

SUITES = (
    'life',
    'memory',
    'sequence',
    'latent',
    'decision'
)

PHASES = (
    'normal_adaptive',
    'normal_frozen',
    'stress_adaptive'
)

# Historical AEON results from EDEN-0006B.
#
# Each group of three represents:
# adaptive, frozen, stress-adaptive.
#
# Worlds: 47000, 47001, 47002.

AGES = {
    42: [300,300,300,300,197,193,300,177,300],

    43: [300,179,300,262,300,257,300,267,300],

    44: [300,121,300,185,186,185,300,300,300],

    45: [194,300,194,300,300,300,300,111,300],

    46: [300]*9
}

PATHS = {

    'AEON': (
        ROOT/'checkpoints/aeon'
        /'juvenile_seed46_world47000.gcp'
    ),

    'TRINITY': (
        ROOT/'checkpoints/trinity'
        /'synapse_seed172_train1200.gcp'
    )
}


# =====================================================
# 2. BENCHMARK REUSE AND HISTORICAL REFERENCES
# =====================================================

def sha(p):

    return hashlib.sha256(
        p.read_bytes()
    ).hexdigest()


def harness(folder, file='experiment.py', alias=None):

    p = ROOT/'experiments'/folder/file

    if not p.is_file():

        raise FileNotFoundError(p)

    name = alias or (
        'benchmark_' + folder.replace('-', '_')
    )

    spec = importlib.util.spec_from_file_location(
        name, p
    )

    m = importlib.util.module_from_spec(spec)

    sys.modules[name] = m

    spec.loader.exec_module(m)

    return m


def read(path):

    with path.open(newline='') as f:

        return list(csv.DictReader(f))


def reference(
    folder,
    decision,
    seeds,
    hashes,
    filename
):

    matches = []

    root = ROOT/'experiments'/folder/'results'

    for p in root.rglob(decision):

        j = json.loads(p.read_text())

        if (
            j.get('complete')

            and j.get('completed') == seeds

            and j.get('checkpoint_hashes') == hashes

            and (p.parent/filename).is_file()
        ):

            matches.append(p.parent)

    if not matches:

        print(
            'No exact historical reference:',
            folder,
            filename,
            flush=True
        )

        return []

    p = sorted(matches)[-1]/filename

    print(
        'Historical reference:',
        p,
        flush=True
    )

    return read(p)


def lookup(ref, system, seed, filters, column):

    def equal(a, b):

        try:

            return float(a) == float(b)

        except (TypeError, ValueError):

            return a == str(b)

    rows = [

        r for r in ref

        if r['system'] == system

        and int(r['seed']) == seed

        and all(
            equal(r.get(k), v)
            for k, v in filters.items()
        )
    ]

    if len(rows) > 1:

        raise ValueError(
            'Duplicate reference: ' + str(filters)
        )

    return (
        float(rows[0][column])
        if rows else None
    )


# =====================================================
# 3. MAIN EXPERIMENT
# =====================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--suite',
        choices=('all', *SUITES),
        default='all'
    )

    ap.add_argument(
        '--mode',
        choices=('pilot', 'standard'),
        default='pilot'
    )

    ap.add_argument(
        '--candidate',
        choices=('AEON-S', 'AEON', 'TRINITY'),
        default='AEON-S'
    )

    ap.add_argument(
        '--max-seconds',
        type=float,
        default=300
    )

    a = ap.parse_args()

    pilot = a.mode == 'pilot'

    budget = trinity.RuntimeBudget(
        a.max_seconds
    )

    hashes = {
        k: sha(p)
        for k, p in PATHS.items()
    }

    name = a.candidate

    # Existing benchmark adapters recognize
    # the AEON-compatible interface.

    tag = (
        'TRINITY'
        if name == 'TRINITY'
        else 'AEON'
    )

    codehash = sha(Path(aeon_s.__file__))

    out = (
        HERE/'results'
        /datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    )

    out.mkdir(parents=True)

    rows = []
    done = []


    # =================================================
    # 4. RESULT STORAGE
    # =================================================

    def flush():

        assert hashes == {
            k: sha(p)
            for k, p in PATHS.items()
        }

        assert codehash == sha(
            Path(aeon_s.__file__)
        )

        if rows:

            with (out/'metrics.csv').open(
                'w', newline=''
            ) as f:

                w = csv.DictWriter(
                    f,
                    fieldnames=list(rows[0])
                )

                w.writeheader()
                w.writerows(rows)

            summary = []

            groups = sorted({
                (r['suite'], r['metric'])
                for r in rows
            })

            for suite, metric in groups:

                g = [

                    r for r in rows

                    if (
                        r['suite'],
                        r['metric']
                    ) == (suite, metric)
                ]

                s = dict(
                    suite=suite,
                    metric=metric,
                    candidate=name,
                    n=len(g),

                    mean=float(np.mean([
                        r['value'] for r in g
                    ]))
                )

                for ref in ('aeon', 'trinity'):

                    pairs = [

                        r for r in g
                        if r[ref] is not None
                    ]

                    s[ref+'_n'] = len(pairs)

                    s[ref+'_mean'] = (

                        float(np.mean([
                            r[ref] for r in pairs
                        ]))

                        if pairs else None
                    )

                    s[ref+'_delta'] = (

                        float(np.mean([
                            r['value']-r[ref]
                            for r in pairs
                        ]))

                        if pairs else None
                    )

                summary.append(s)

            (out/'comparison.json').write_text(
                json.dumps(summary, indent=2)
            )

        (out/'decision.json').write_text(

            json.dumps(dict(

                candidate=name,
                mode=a.mode,
                suite=a.suite,
                completed=done,

                checkpoint_hashes=hashes,

                aeon_s_source_sha256=codehash

            ), indent=2)
        )


    def emit(
        suite, seed, metric, value,
        ref=[], filters=None, column=None,
        world='', A=None, T=None
    ):

        if filters is not None:

            A = lookup(
                ref, 'AEON',
                seed, filters, column
            )

            T = lookup(
                ref, 'TRINITY',
                seed, filters, column
            )

        rows.append(dict(

            suite=suite,
            seed=seed,
            world=world,
            metric=metric,

            value=float(value),

            aeon=A,
            trinity=T
        ))


    def completed(suite, seed, world=''):

        done.append([
            suite, seed, world
        ])

        flush()

        print(
            'Saved',
            suite,
            seed,
            world,
            flush=True
        )


    # =================================================
    # 5. PERSISTENT AEON-S INDIVIDUAL
    # =================================================

    def juvenile(seed, world):

        maker = (
            aeon_s if name == 'AEON-S'
            else aeon
        )

        b = maker.create(
            seed,
            world,
            budget=budget
        )

        r = b.advance(
            600, True, budget
        )

        assert r['age'] == 600
        assert r['survived']

        return b


    def reference_brain():

        if name != 'AEON-S':

            return load(
                PATHS[name],
                trusted=True
            )

        p = (
            ROOT/'checkpoints/aeon_s'
            /'serial_v01_seed46_world47000.gcp'
        )

        meta = p.with_suffix('.json')

        if p.exists():

            assert json.loads(
                meta.read_text()
            ) == {
                'source': codehash,
                'checkpoint': sha(p)
            }

            return load(p, trusted=True)

        if meta.exists():

            raise FileExistsError(meta)

        b = juvenile(46, 47000)

        save(
            b,
            p,
            label='AEON-S v0.1 reference juvenile'
        )

        meta.write_text(json.dumps({

            'source': codehash,
            'checkpoint': sha(p)

        }, indent=2))

        return b


    suites = (
        SUITES if a.suite == 'all'
        else (a.suite,)
    )

    try:

        brain = reference_brain()

        parent = state_digest(brain)

        for suite in suites:


            # =========================================
            # 6. EMBODIED SURVIVAL — HOMEOSTASIS
            # =========================================

            if suite == 'life':

                if tag == 'TRINITY':

                    print(
                        'TRINITY has no matched EDEN body: skipping life'
                    )

                    continue

                seeds = (
                    [46] if pilot
                    else range(42, 47)
                )

                worlds = (
                    [47000] if pilot
                    else range(47000, 47003)
                )

                for seed in seeds:

                    for world in worlds:

                        b = (

                            deepcopy(brain)

                            if (seed, world) == (46, 47000)

                            else juvenile(seed, world)
                        )

                        for i, phase in enumerate(PHASES):

                            r = deepcopy(b).advance(

                                300,

                                phase != 'normal_frozen',

                                budget,

                                stress=(
                                    phase == 'stress_adaptive'
                                )
                            )

                            old = AGES[seed][
                                3*(world-47000)+i
                            ]

                            emit(
                                suite, seed,
                                phase+'/age',
                                r['age'],
                                world=world,
                                A=old
                            )

                            emit(
                                suite, seed,
                                phase+'/survival',
                                r['survived'],
                                world=world,
                                A=int(old == 300)
                            )

                            for m in (
                                'mean_energy',
                                'sensor_mse',
                                'reward_mse',
                                'food'
                            ):

                                emit(
                                    suite, seed,
                                    phase+'/'+m,
                                    r[m],
                                    world=world
                                )

                        completed(suite, seed, world)


            # =========================================
            # 7. TEMPORAL MEMORY — PHANTASIA-B
            # =========================================

            elif suite == 'memory':

                ph = harness(
                    'DREAM-0003',
                    'phantasia.py',
                    'phantasia'
                )

                dd = harness(
                    'DREAM-0003',
                    'dream_diagnostics.py'
                )

                seeds = list(range(202, 207))

                ref = reference(

                    'DREAM-0003',
                    'temporal_decision.json',

                    seeds,
                    hashes,

                    'temporal_probes.csv'
                )

                for seed in seeds[:1] if pilot else seeds:

                    rng = np.random.default_rng(
                        seed*1000+1
                    )

                    perm = rng.permutation(4)

                    train = [

                        ph.episode(
                            rng, 32,
                            'delayed_modular',
                            .15
                        )

                        for _ in range(20)
                    ]

                    test = [

                        ph.prompt_episode(
                            rng, 5, 8,
                            'delayed_modular'
                        )

                        for _ in range(24)
                    ]

                    X, Y = dd.collect(
                        tag, brain, perm,
                        train, 2, budget
                    )

                    Z, V = dd.collect(
                        tag, brain, perm,
                        test, 4, budget
                    )

                    for stage in (

                        'CE_raw',
                        'CE_PCA',
                        'CE_quadratic',
                        'native'
                    ):

                        method, pred = next(

                            dd.probes(
                                X[stage],
                                Z[stage],
                                Y
                            )
                        )

                        assert method == 'linear_full'

                        for i, target in (
                            (1, 'lag2'),
                            (2, 'next')
                        ):

                            emit(

                                suite, seed,

                                stage+'/'+target,

                                np.mean(
                                    pred[:, i] == V[:, i]
                                ),

                                ref,

                                dict(
                                    stage=stage,
                                    method=method,
                                    target=target
                                ),

                                'accuracy'
                            )

                    completed(suite, seed)


            # =========================================
            # 8. SEQUENCE GENERATION — PHANTASIA-C
            # =========================================

            elif suite == 'sequence':

                C = harness('DREAM-0003C')

                seeds = list(range(202, 207))

                ref = reference(

                    'DREAM-0003C',
                    'decision.json',

                    seeds,
                    hashes,

                    'seed_summary.csv'
                )

                for seed in seeds[:1] if pilot else seeds:

                    perm, train, test = C.make_data(
                        seed, 24
                    )

                    heads = C.fit_heads(

                        tag,
                        brain,
                        perm,
                        train,
                        budget
                    )

                    g = [

                        dict(
                            seed=seed,
                            episode=i,
                            **r
                        )

                        for i, h in enumerate(test)

                        for r in C.neural_episode(
                            tag,
                            brain,
                            perm,
                            h,
                            heads,
                            budget
                        )
                    ]

                    for r in C.summarize(g):

                        if r['horizon'] not in (8, 32):

                            continue

                        f = dict(
                            readout=r['readout'],
                            horizon=r['horizon']
                        )

                        for m in (

                            'rollout_accuracy',
                            'teacher_accuracy',
                            'full_sequence'
                        ):

                            emit(

                                suite, seed,

                                f"{r['readout']}/{r['horizon']}/{m}",

                                r[m],
                                ref,
                                f,
                                m
                            )

                    completed(suite, seed)


            # =========================================
            # 9. LATENT TRAJECTORIES — PHANTASIA-D
            # =========================================

            elif suite == 'latent':

                D = harness('DREAM-0003D')

                seeds = list(range(302, 307))

                ref = reference(

                    'DREAM-0003D',
                    'decision.json',

                    seeds,
                    hashes,

                    'seed_summary.csv'
                )

                for seed in seeds[:1] if pilot else seeds:

                    perm, train, test = D.data(
                        seed, 24
                    )

                    models = D.train_models(
                        tag, brain, perm,
                        train, budget
                    )

                    g = []
                    d = []

                    for i, h in enumerate(test):

                        r, x = D.evaluate(

                            tag,
                            brain,
                            perm,
                            h,
                            models,
                            seed,
                            i,
                            budget
                        )

                        g += r
                        d += x

                    for r in D.summarize(g):

                        if r['horizon'] not in (8, 32):

                            continue

                        f = dict(
                            mode=r['mode'],
                            horizon=r['horizon']
                        )

                        for m in (

                            'accuracy',
                            'coherence',
                            'perfect',
                            'clipped'
                        ):

                            emit(

                                suite, seed,

                                f"{r['mode']}/{r['horizon']}/{m}",

                                r[m],
                                ref,
                                f,
                                m
                            )

                    for m in (
                        'conditional_mse',
                        'persistence_mse'
                    ):

                        emit(
                            suite, seed, m,

                            np.mean([
                                r[m] for r in d
                            ])
                        )

                    completed(suite, seed)


            # =========================================
            # 10. DECISION AND DREAM LEARNING
            #     ONEIROS-B
            # =========================================

            else:

                B = harness('DREAM-0004B')

                seeds = list(range(503, 508))

                ref = reference(

                    'DREAM-0004B',
                    'decision.json',

                    seeds,
                    hashes,

                    'seed_summary.csv'
                )

                diag = reference(

                    'DREAM-0004B',
                    'decision.json',

                    seeds,
                    hashes,

                    'diagnostics.csv'
                )

                for seed in seeds[:1] if pilot else seeds:

                    rng = np.random.default_rng(seed)

                    perm = rng.permutation(4)

                    n = 96

                    def data(k):

                        return (

                            rng.integers(
                                4, size=(k, 5)
                            ),

                            rng.integers(
                                2, size=(k, 4)
                            ),

                            rng.random((k, 4))
                        )

                    prompts, actions, noise = data(n)

                    val = data(24)

                    test = data(48)

                    ids = rng.integers(
                        n, size=4*n
                    )

                    extra_u = rng.random((4*n, 4))

                    dream_u = rng.random((4*n, 4))

                    archive = [None]*n

                    extra = [None]*(4*n)

                    for i in range(n):

                        c = B.Cache(

                            tag, brain, perm,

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

                        r for ep in archive
                        for r in ep
                    ]

                    m = B.Model(real)

                    base = B.encode(m, real)

                    validation = [

                        r

                        for h, act, u in zip(*val)

                        for r in B.Cache(
                            tag, brain, perm,
                            h, budget
                        ).real(h, act, u)
                    ]

                    m.temp = min(

                        B.TEMPS,

                        key=lambda T: B.brier(
                            m, validation, T
                        )
                    )

                    replay = [

                        B.encode(m, archive[i])

                        for i in ids
                    ]

                    extra = [

                        B.encode(m, e)

                        for e in extra
                    ]

                    raw = []
                    cal = []

                    for j, i in enumerate(ids):

                        budget.check()

                        p = archive[i][0][1]

                        if j < n:

                            raw.append(

                                B.dream(
                                    m, p,
                                    actions[i],
                                    dream_u[j],
                                    1.
                                )[0]
                            )

                        cal.append(

                            B.dream(
                                m, p,
                                actions[i],
                                dream_u[j],
                                m.temp
                            )[0]
                        )

                    plans = [

                        ('NO_OFFLINE', 0., []),

                        ('DREAM_RAW', 1., raw)
                    ]

                    # Selected historical conditions.
                    # Avoid repeating the entire dosage sweep.

                    for dose in (1., 4.):

                        for mode, eps in (

                            ('REAL_REPLAY', replay),

                            ('EXTRA_REAL', extra),

                            ('DREAM_CAL', cal)
                        ):

                            plans.append((

                                mode,

                                dose,

                                eps[:int(n*dose)]
                            ))

                    policies = {}

                    for rep in (
                        'QUAD32',
                        'QUAD_FULL'
                    ):

                        for mode, dose, eps in plans:

                            budget.check()

                            policies[rep, mode, dose] = (

                                B.fit_policy(

                                    m,

                                    base + [
                                        r for e in eps
                                        for r in e
                                    ],

                                    rep
                                )
                            )

                    for slip in (.2, .35):

                        values = {
                            k: [] for k in policies
                        }

                        observed = []

                        for h, act, u in zip(*test):

                            budget.check()

                            c = B.Cache(
                                tag, brain, perm,
                                h, budget
                            )

                            observed += c.real(
                                h, act, u, slip
                            )

                            for (rep, mode, dose), W in policies.items():

                                v, _ = B.evaluate(

                                    c, m, W, rep,

                                    h, u, slip
                                )

                                values[
                                    rep, mode, dose
                                ].append(v)

                        for (rep, mode, dose), v in values.items():

                            emit(

                                suite, seed,

                                f'{rep}/{mode}/{dose:g}/{slip:g}/return',

                                np.mean(v),

                                ref,

                                dict(
                                    rep=rep,
                                    mode=mode,
                                    dose=dose,
                                    slip=slip
                                ),

                                'return_mean'
                            )

                        for label, T in (
                            ('raw', 1.),
                            ('cal', m.temp)
                        ):

                            emit(

                                suite, seed,

                                f'brier/{label}/{slip:g}',

                                B.brier(
                                    m, observed, T
                                ),

                                diag,

                                dict(

                                    rep='QUAD32',

                                    mode='NO_OFFLINE',

                                    dose=0.,

                                    slip=slip
                                ),

                                'test_brier_'+label
                            )

                    completed(suite, seed)

            # Parent checkpoint object remains unchanged.

            assert state_digest(brain) == parent

    except trinity.p3.BudgetExceeded:

        print(
            'Budget reached. Only completed cases are retained.'
        )

    finally:

        rows[:] = [

            r for r in rows

            if [
                r['suite'],
                r['seed'],
                r['world']
            ] in done
        ]

        flush()

        print(
            'Results:',
            out
        )


if __name__ == '__main__':

    main()
