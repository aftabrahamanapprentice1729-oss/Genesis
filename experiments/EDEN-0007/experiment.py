
"""GENESIS EDEN-0007 — COMMON GROUND."""
from pathlib import Path
from copy import deepcopy
import argparse, csv, hashlib, json, platform, sys, time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

sys.path.insert(0, str(ROOT))

from src.architectures import adam, aeon, aeon_s, aeon_s2, trinity
from src.checkpointing import save, load
from src.checkpointing.checkpoint import state_digest


World = adam.old.DevelopmentalWorld

NAMES = (
    'AEON', 'TRINITY', 'AEON-S',
    'AEON-S2-K1', 'BODY_ONLY', 'HISTORY3'
)

NEURAL = NAMES[:4]

PHASES = (
    'normal_adaptive',
    'normal_frozen',
    'stress_adaptive'
)

WIDTHS = dict(zip(NAMES, (88, 128, 88, 152, 0, 18)))

J, A = 600, 300


# =====================================================
# 1. CALIBRATION AND BIRTH
# =====================================================

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unit(x):
    x = np.asarray(x, float)
    return x / max(1., np.linalg.norm(x))


def calibrate(name, seed, budget):

    if name == 'TRINITY':
        return aeon_s2.calibrate(seed, budget, 5)

    if name == 'AEON-S2-K1':
        return aeon_s2.calibrate(seed, budget, 1)

    if name == 'AEON-S':
        return aeon_s.calibrate(seed, budget)

    if name == 'AEON':
        return aeon.calibrate(seed, budget)

    return None


def new_core(name, seed, world_seed, cal):

    if name == 'AEON':

        return aeon.AEON(
            seed, world_seed,
            'ADAM_TRINITY', cal,
            learning=False
        )

    if name == 'AEON-S':

        return aeon_s.AEONS(
            seed, world_seed,
            'ADAM_TRINITY', cal,
            learning=False
        )

    if name == 'AEON-S2-K1':

        b = aeon_s2.AEONS2(
            seed, world_seed, cal, k=1
        )

        # Constructor already integrated the
        # first observation. Start memory empty.

        b.memory = trinity.AssociativeMemory()

        return b

    if name == 'TRINITY':

        W, code, enc, fm = cal

        # Original symbol predictor is unused.
        # No invented labels or pretraining.

        pred = trinity.OnlinePredictor.__new__(
            trinity.OnlinePredictor
        )

        pred.W = np.zeros((129, 4))
        pred.P = np.eye(129)
        pred.policy = 'frozen'
        pred.error_ema = 0.
        pred.cooldown = pred.resets = 0

        b = trinity.Trinity(
            W, seed, enc,
            trinity.AssociativeMemory(),
            fm.pca_c,
            fm.pca_e,
            fm.fusion,
            pred
        )

        b.code = code

        return b

    return None


# =====================================================
# 2. COMMON EMBODIED INTERFACE
# =====================================================

class Organism:

    def __init__(
        self, name, seed, world_seed, cal, width
    ):

        self.name = name

        self.brain = new_core(
            name, seed, world_seed, deepcopy(cal)
        )

        self.world = (

            self.brain.world

            if name in (
                'AEON', 'AEON-S', 'AEON-S2-K1'
            )

            else World(world_seed, J)
        )

        self.rng = np.random.default_rng(
            seed*1000000 + world_seed
        )

        self.W = np.zeros((4, 12+width))

        self.width = width
        self.recent_food = 0.
        self.history = np.zeros((2, 9))

        d = WIDTHS[name]

        self.proj = None

        # Optional parameter-matched condition.

        if d > width:

            rng = np.random.default_rng(seed+96000)

            self.proj = np.linalg.qr(
                rng.normal(size=(d, width)),
                mode='reduced'
            )[0]

        self.x = self.observe(
            self.world.observe(), True, first=True
        )

    def observe(self, obs, learning, first=False):

        obs = np.asarray(obs, float)

        b = self.brain
        energy = self.world.energy

        body = np.r_[
            adam.nav.normalize(obs),

            .5*np.array([
                energy/100.,
                float(energy < 30),
                self.recent_food
            ])
        ]

        if self.name == 'TRINITY':

            # Native serial processing.
            # No ADAM network is added.

            cue, f, _ = aeon_s2.context(
                b, b.encoder, b.memory,
                b.code.encode(obs), 5, True
            )

            C = b.chronos.observe(f)['state']
            E = b.equinox.observe(f)['raw']

            p = np.c_[
                b.pca_c.transform(C[None]),
                b.pca_e.transform(E[None])
            ]

            x = b.fusion.transform(
                trinity.quadratic_features(p)
            )[0]

            b.last_features = x.copy()
            b.last_scores = b.learner.predict(x)[1]
            b.events += 1

            if learning:
                b.memory.observe(cue)

            z = x[:-1]

        elif b is not None:

            if first:

                # Avoid stimulating the initial
                # observation twice.

                if learning:
                    b.memory.observe(b.encoded)

            else:

                b.trial.observation = obs.copy()

                b.trial.adam.recent_food = (
                    self.recent_food
                )

                b.trial.x = b.trial.adam.features(
                    obs, energy
                )

                b.observe(learning)

            # Preserve original ADAM SNN activity.

            snn = b.trial.x[9:33]

            cognitive = (

                b.native_cognitive

                if self.name == 'AEON-S2-K1'

                else b.z
            )

            z = np.r_[snn, cognitive]

        elif self.name == 'HISTORY3':

            z = self.history.ravel().copy()

        else:

            z = np.empty(0)

        self.history[:-1] = self.history[1:].copy()
        self.history[-1] = obs

        assert len(z) == WIDTHS[self.name]

        z = unit(z)

        if self.proj is not None:
            z = unit(z @ self.proj)

        pad = np.zeros(self.width)
        pad[:len(z)] = z

        # Shared scale for the cognitive contribution.

        x = np.r_[body, .5*pad]

        assert x.shape == (self.W.shape[1],)
        assert np.isfinite(x).all()

        return x


    # =================================================
    # 3. PROTECTED PARAMETERS
    # =================================================

    def fixed_state(self):

        b = self.brain

        if b is None:
            return ()

        if self.name == 'TRINITY':

            return state_digest((
                b.W,
                b.encoder.W,
                b.pca_c,
                b.pca_e,
                b.fusion,
                b.learner
            ))

        net = b.trial.adam.agent.brain.network

        return state_digest((
            b.W,
            b.V,
            b.world_model.W,
            b.world_model.P,
            b.encoder.W,
            b.feature_map,
            net.W,
            net.v_threshold
        ))

    def frozen_state(self):

        return state_digest((
            self.W,

            None if self.brain is None
            else self.brain.memory
        ))


    # =================================================
    # 4. DEVELOPMENT AND SURVIVAL
    # =================================================

    def advance(self, steps, learning, stress, budget):

        w = self.world

        age = w.age
        food = w.food_eaten
        collisions = w.collisions
        support = w.total_support

        energies = [w.energy]

        weight0 = self.W.copy()

        fixed = self.fixed_state()
        frozen = self.frozen_state()

        rew = 0.
        visible = correct = 0

        visited = {w.position}

        start = time.perf_counter()

        for i in range(steps):

            if w.done:
                break

            if i % 16 == 0:
                budget.check()

            # Original HOMEOSTASIS stress challenge.

            if stress and i >= 150:
                w.FOOD_ENERGY = 15.

            obs = w.observe()

            p = adam.policy(
                self.W @ self.x, 'softmax'
            )

            action = int(
                self.rng.choice(4, p=p)
            )

            good = np.flatnonzero(
                (obs[:4] == 1) & (obs[4:8] == 0)
            )

            visible += int(len(good) > 0)

            correct += int(
                len(good) > 0 and action in good
            )

            t = w.transition(action)

            r = adam.old.calculate_reward(
                'clipped', t
            )

            rew += r

            self.recent_food = float(t['ate'])

            nxt = (

                self.observe(
                    t['observation'], learning
                )

                if t['alive']
                else None
            )

            if learning:

                # Original Expected SARSA mechanism.

                adam.learn(
                    self.W,
                    self.x,
                    action,
                    r,
                    nxt,
                    not t['alive'],
                    'softmax'
                )

            self.x = nxt

            energies.append(w.energy)
            visited.add(w.position)

        elapsed = time.perf_counter()-start

        assert fixed == self.fixed_state(), (
            'Unexpected change in original fixed parameters'
        )

        if not learning:

            assert frozen == self.frozen_state(), (
                'Frozen learning state changed'
            )

        return dict(

            age=w.age-age,

            survived=int(
                w.alive and w.age-age == steps
            ),

            food=w.food_eaten-food,
            collisions=w.collisions-collisions,

            support=w.total_support-support,

            mean_energy=float(np.mean(energies)),
            end_energy=w.energy,

            reward=rew,
            visible=visible,
            correct=correct,

            unique_cells=len(visited),

            weight_change=float(
                np.linalg.norm(self.W-weight0)
            ),

            memory_writes=(
                self.brain.memory.writes

                if self.brain is not None

                else 0
            ),

            elapsed=elapsed
        )


    # =================================================
    # 5. PERSISTENT JUVENILE CHECKPOINT
    # =================================================

    def checkpoint(self, p):

        b = deepcopy(self.brain)

        # Store the complete common-controller state
        # alongside the original neural object.

        b.common_ground = dict(

            W=self.W.copy(),

            world=(
                b.world if self.name != 'TRINITY'
                else deepcopy(self.world)
            ),

            rng=deepcopy(self.rng),

            x=self.x.copy(),

            history=self.history.copy(),

            recent_food=self.recent_food,

            width=self.width,

            proj=deepcopy(self.proj),

            name=self.name
        )

        save(
            b, p,
            label='EDEN-0007 common-controller juvenile'
        )

        r = load(p, trusted=True)

        np.testing.assert_array_equal(
            r.common_ground['W'], self.W
        )

        assert r.common_ground['world'].age == J

        assert (
            self.name == 'TRINITY'
            or r.common_ground['world'] is r.world
        )

        return sha(p)


# =====================================================
# 6. ATOMIC RESULT STORAGE
# =====================================================

def atomic_json(p, x):

    tmp = p.with_suffix('.tmp')

    tmp.write_text(
        json.dumps(x, indent=2)
    )

    tmp.replace(p)


def write(p, rows):

    if not rows:
        return

    tmp = p.with_suffix('.tmp')

    with tmp.open('w', newline='') as f:

        w = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        w.writeheader()
        w.writerows(rows)

    tmp.replace(p)


# =====================================================
# 7. MAIN EXPERIMENT
# =====================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--mode',
        choices=('pilot', 'standard'),
        default='pilot'
    )

    ap.add_argument(
        '--representation',
        choices=('full', 'matched'),
        default='full'
    )

    ap.add_argument(
        '--max-seconds',
        type=float,
        default=300
    )

    a = ap.parse_args()

    pilot = a.mode == 'pilot'

    seeds = (
        [41] if pilot else list(range(42, 47))
    )

    worlds = (
        [46999] if pilot else list(range(47000, 47003))
    )

    width = (
        152 if a.representation == 'full' else 64
    )

    budget = trinity.RuntimeBudget(a.max_seconds)

    out = (
        HERE/'results'
        /f'{a.mode}-{a.representation}'
    )

    out.mkdir(parents=True, exist_ok=True)

    sources = {
        str(p.relative_to(ROOT)): sha(p)

        for p in sorted(
            (ROOT/'src').rglob('*.py')
        )
    }

    sources[
        str(Path(__file__).relative_to(ROOT))
    ] = sha(Path(__file__))

    old = {
        str(p.relative_to(ROOT)): sha(p)

        for p in sorted(
            (ROOT/'checkpoints').rglob('*.gcp')
        )
    }

    manifest = dict(
        experiment='EDEN-0007',
        mode=a.mode,
        representation=a.representation,
        seeds=seeds,
        worlds=worlds,
        width=width,
        python=platform.python_version(),
        numpy=np.__version__,
        sources=sources,
        original_checkpoints=old
    )

    mp = out/'manifest.json'

    if mp.exists():

        assert json.loads(mp.read_text()) == manifest, (
            'Run configuration or source changed'
        )

    else:

        atomic_json(mp, manifest)

    done = {}


    # =================================================
    # 8. SUMMARY AND CHECKPOINT INTEGRITY
    # =================================================

    def finish():

        assert all(
            sha(ROOT/p) == v
            for p, v in sources.items()
        )

        assert all(
            sha(ROOT/p) == v
            for p, v in old.items()
        )

        rows = [
            r for s in sorted(done)
            for r in done[s]['rows']
        ]

        write(out/'life.csv', rows)

        summary = []

        for name in NAMES:

            for phase in ('juvenile', *PHASES):

                g = [
                    r for r in rows

                    if r['system'] == name
                    and r['phase'] == phase
                ]

                if g:

                    summary.append(dict(

                        system=name,
                        phase=phase,
                        n=len(g),

                        **{
                            k: float(np.mean([
                                r[k] for r in g
                            ]))

                            for k in (
                                'age',
                                'survived',
                                'food',
                                'collisions',
                                'support',
                                'mean_energy',
                                'reward',
                                'elapsed',
                                'weight_change'
                            )
                        }
                    ))

        write(out/'summary.csv', summary)

        atomic_json(
            out/'decision.json',

            dict(

                requested=seeds,

                completed=sorted(done),

                complete=sorted(done) == seeds,

                worlds=worlds,
                width=width,

                mode=a.mode,

                representation=a.representation,

                elapsed_this_run=budget.elapsed(),

                original_checkpoints_checked=len(old),

                original_checkpoints_unchanged=bool(old),

                source_hashes=sources,

                original_checkpoint_hashes=old,

                new_checkpoints={
                    k: v

                    for d in done.values()

                    for k, v in d['snapshots'].items()
                }
            )
        )


    # =================================================
    # 9. RESUME COMPLETED SEEDS
    # =================================================

    for s in seeds:

        p = out/f'seed_{s}.json'

        if p.exists():

            d = json.loads(p.read_text())

            assert d['seed'] == s

            assert len(d['rows']) == (
                len(NAMES)*len(worlds)*4
            )

            assert all(
                sha(out/k) == v

                for k, v in d['snapshots'].items()
            )

            done[s] = d

    finish()


    # =================================================
    # 10. MATCHED DEVELOPMENTAL TRIALS
    # =================================================

    for seed in seeds:

        if seed in done:
            continue

        block = []
        snapshots = {}
        refs = {}

        try:

            for name in NAMES:

                cal = calibrate(
                    name, seed, budget
                )

                for world in worlds:

                    budget.check()

                    b = Organism(
                        name, seed, world,
                        cal, width
                    )

                    r = b.advance(
                        J, True, False, budget
                    )

                    assert r['age'] == J
                    assert r['survived']

                    info = dict(

                        system=name,

                        seed=seed,
                        world=world,

                        native_width=WIDTHS[name],

                        controller_parameters=b.W.size,

                        active_features=(
                            12+min(width, WIDTHS[name])
                        )
                    )

                    block.append(dict(
                        **info,
                        phase='juvenile',
                        **r
                    ))

                    parent = state_digest(b)

                    # Independent adult branches.

                    for phase in PHASES:

                        c = deepcopy(b)

                        r = c.advance(

                            A,

                            phase != 'normal_frozen',

                            phase == 'stress_adaptive',

                            budget
                        )

                        block.append(dict(
                            **info,
                            phase=phase,
                            **r
                        ))

                    assert state_digest(b) == parent

                    if (
                        not pilot
                        and seed == 46
                        and world == 47000
                        and name in NEURAL
                    ):

                        refs[name] = b

                print(
                    seed, name, 'complete',
                    flush=True
                )

        except trinity.p3.BudgetExceeded:

            print(
                'Budget reached. Rerun same command '
                'to resume at next incomplete seed.'
            )

            break

        # Preserve selected reference juveniles.

        for name, b in refs.items():

            p = (
                out/'checkpoints'
                /f'{name}_seed46_world47000.gcp'
            )

            if p.exists():

                r = load(p, trusted=True)

                assert (
                    state_digest(r.common_ground['W'])
                    == state_digest(b.W)
                )

                assert r.common_ground['world'].age == J

                h = sha(p)

            else:

                h = b.checkpoint(p)

            snapshots[
                str(p.relative_to(out))
            ] = h

        assert len(block) == (
            len(NAMES)*len(worlds)*4
        )

        d = dict(
            seed=seed,
            rows=block,
            snapshots=snapshots
        )

        atomic_json(
            out/f'seed_{seed}.json', d
        )

        done[seed] = d

        finish()

    finish()

    print(out)


if __name__ == '__main__':
    main()
