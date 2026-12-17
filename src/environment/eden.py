
import numpy as np
from collections import deque


class Eden:

    SIZE = 7

    DIRECTIONS = [
        (-1, 0),  # North
        (0, 1),   # East
        (1, 0),   # South
        (0, -1)   # West
    ]

    def __init__(self, max_steps=30):

        self.max_steps = max_steps

    def reset(self, seed):

        rng = np.random.default_rng(seed)

        # Generate a reachable environment
        while True:

            cells = rng.choice(
                self.SIZE ** 2,
                size=6,
                replace=False
            )

            positions = [
                divmod(int(c), self.SIZE)
                for c in cells
            ]

            self.position = positions[0]
            self.food = positions[1]

            self.walls = set(positions[2:5])
            self.hazard = positions[5]

            if self.reachable():
                break

        self.steps = 0
        self.done = False
        self.success = False

        self.trajectory = [self.position]

        return self.observe()

    def inside(self, position):

        r, c = position

        return (
            0 <= r < self.SIZE
            and 0 <= c < self.SIZE
        )

    def blocked(self, position):

        return (
            not self.inside(position)
            or position in self.walls
        )

    def reachable(self):

        # Used only to validate world generation.
        # The route is never provided to ADAM.

        queue = deque([self.position])
        visited = {self.position}

        while queue:

            r, c = queue.popleft()

            if (r, c) == self.food:
                return True

            for dr, dc in self.DIRECTIONS:

                nxt = (r + dr, c + dc)

                if (
                    not self.blocked(nxt)
                    and nxt != self.hazard
                    and nxt not in visited
                ):

                    visited.add(nxt)
                    queue.append(nxt)

        return False

    def distance(self):

        r, c = self.position
        fr, fc = self.food

        return abs(r - fr) + abs(c - fc)

    def observe(self):

        r, c = self.position
        fr, fc = self.food

        sensory = np.zeros(9, dtype=int)

        # Relative food direction
        sensory[0] = int(fr < r)
        sensory[1] = int(fc > c)
        sensory[2] = int(fr > r)
        sensory[3] = int(fc < c)

        # Immediate obstacles
        for i, (dr, dc) in enumerate(
            self.DIRECTIONS
        ):

            sensory[4 + i] = int(
                self.blocked((r + dr, c + dc))
            )

        # Constant sensory feature
        sensory[8] = 1

        return sensory

    def step(self, action):

        if self.done:
            raise RuntimeError("Episode already ended")

        self.steps += 1

        old_distance = self.distance()

        if action == -1:

            # No unique action spike
            reward = -0.1

        elif action in range(4):

            dr, dc = self.DIRECTIONS[action]

            r, c = self.position

            nxt = (r + dr, c + dc)

            if self.blocked(nxt):

                reward = -0.5

            else:

                self.position = nxt

                if nxt == self.food:

                    reward = 1.0

                    self.done = True
                    self.success = True

                elif nxt == self.hazard:

                    reward = -1.0
                    self.done = True

                else:

                    new_distance = self.distance()

                    reward = 0.2 * (
                        old_distance - new_distance
                    )

        else:

            raise ValueError("Invalid action")

        if self.steps >= self.max_steps:

            self.done = True

        self.trajectory.append(self.position)

        return (
            self.observe(),
            reward,
            self.done
        )
