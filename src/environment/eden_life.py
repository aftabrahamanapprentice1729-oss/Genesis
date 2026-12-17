import numpy as np


class EdenLife:

    SIZE = 7
    MAX_ENERGY = 100.0
    FOOD_ENERGY = 12.0
    MAX_FOOD = 6

    DIRECTIONS = [
        (-1, 0),
        (0, 1),
        (1, 0),
        (0, -1)
    ]

    def __init__(self, seed, max_age=500):

        self.rng = np.random.default_rng(seed)

        self.max_age = max_age
        self.age = 0
        self.energy = 30.0

        cells = self.rng.choice(
            self.SIZE ** 2,
            size=10,
            replace=False
        )

        positions = [
            divmod(int(c), self.SIZE)
            for c in cells
        ]

        self.position = positions[0]
        self.walls = set(positions[1:4])
        self.food = set(positions[4:10])

        self.food_eaten = 0
        self.collisions = 0

        self.alive = True
        self.done = False

    def blocked(self, pos):

        r, c = pos

        return (
            not (
                0 <= r < self.SIZE
                and 0 <= c < self.SIZE
            )
            or pos in self.walls
        )

    def observe(self):

        sensory = np.zeros(9, dtype=int)

        r, c = self.position

        for i, (dr, dc) in enumerate(
            self.DIRECTIONS
        ):

            adjacent = (r + dr, c + dc)

            sensory[4 + i] = int(
                self.blocked(adjacent)
            )

            # Local vision: up to two cells
            # in each cardinal direction.

            for distance in (1, 2):

                nxt = (
                    r + dr * distance,
                    c + dc * distance
                )

                if self.blocked(nxt):
                    break

                if nxt in self.food:

                    sensory[i] = 1
                    break

        # Constant sensory activity
        sensory[8] = 1

        return sensory

    def regenerate_food(self):

        if len(self.food) >= self.MAX_FOOD:
            return

        if self.rng.random() >= 0.15:
            return

        available = [
            (r, c)
            for r in range(self.SIZE)
            for c in range(self.SIZE)
            if (r, c) not in self.walls
            and (r, c) not in self.food
            and (r, c) != self.position
        ]

        if available:

            i = int(
                self.rng.integers(len(available))
            )

            self.food.add(available[i])

    def step(self, action):

        if self.done:
            raise RuntimeError("Lifetime ended")

        if action not in range(4):
            raise ValueError("Invalid action")

        old_energy = self.energy

        self.age += 1

        # Metabolism
        self.energy -= 1.0

        dr, dc = self.DIRECTIONS[action]
        r, c = self.position

        nxt = (r + dr, c + dc)

        if self.blocked(nxt):

            self.collisions += 1

            # Additional collision cost
            self.energy -= 0.2

        else:

            self.position = nxt

            if nxt in self.food:

                self.food.remove(nxt)

                self.food_eaten += 1

                self.energy += self.FOOD_ENERGY

        self.energy = float(np.clip(
            self.energy,
            0.0,
            self.MAX_ENERGY
        ))

        self.alive = self.energy > 0

        self.done = (
            not self.alive
            or self.age >= self.max_age
        )

        if not self.done:
            self.regenerate_food()

        # Internally derived learning signal.
        # No reward for approaching food.
        reward = (
            self.energy - old_energy
        ) / self.FOOD_ENERGY

        return self.observe(), reward, self.done