"""Online fruit estimates for the three-cell Forager comparison."""
from collections import Counter
from heapq import heappop, heappush

MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
CLOCKWISE = (1, 4, 2, 3)


def distance(p, q):
    return abs(p[0]-q[0]) + abs(p[1]-q[1])


def advance(p, action):
    dy, dx = MOVES[action]
    return p[0]+dy, p[1]+dx


def route(start, fruit, free):
    queue = [(0, start, 0, 5)]
    costs = {start: 0}
    while queue:
        _, pos, cost, first = heappop(queue)
        if costs[pos] != cost:
            continue
        if distance(pos, fruit) == 1:
            return cost, first
        for action in range(1, 5):
            q = advance(pos, action)
            if free(q) and cost+1 < costs.get(q, float("inf")):
                costs[q] = cost+1
                heappush(queue, (cost+distance(q, fruit), q, cost+1, first if cost else action))


class Forager:
    radius = 3

    def __init__(self, i):
        self.i = i
        self.heading = (4, 2, 3, 1)[i % 4]
        self.started = self.turning = False
        self.visits = Counter()
        self.stats = {}
        self.wait, self.last = 0, -1

    def observe(self, kind, points):
        total, count = self.stats.get(kind, (0, 0))
        self.stats[kind] = total+points, count+1

    def decide(self, size, locs, levels, blocks, fruits, types, needs, consumed):
        pos = locs[self.i]
        self.visits[pos] += 1

        def sees(p):
            return max(abs(p[0]-pos[0]), abs(p[1]-pos[1])) <= self.radius

        ability = sum(level for p, level in zip(locs, levels) if sees(p))
        visible = [i for i, p in enumerate(fruits) if not consumed[i] and sees(p)]
        blocked = {p for p in blocks+locs if sees(p)} | {fruits[i] for i in visible}

        def free(p):
            return min(p) >= 0 and max(p) < size and sees(p) and p not in blocked

        candidates = []
        for i in visible:
            if needs[i] > ability or (i == self.last and self.wait >= 5):
                continue
            path = route(pos, fruits[i], free)
            if path:
                candidates.append((path[0], i, path[1]))
        means = {t: total/n for t, (total, n) in self.stats.items()}
        known = [[t, means[t], self.stats[t][1]] for t in sorted(means)]
        preferred = None
        if candidates:
            learned = len({types[i] for _, i, _ in candidates if types[i] in means}) >= 2
            prior = sum(means.values()) / max(1, len(means))

            def rank(item):
                d, i, _ = item
                return (-means.get(types[i], prior)/(1+d) if learned else 0, d, i)

            d, i, action = min(candidates, key=rank)
            choice = dict(target=i, action=action, distance=d, known=known,
                          mode="points/step" if learned else "nearest")
            if action == 5 and not self.turning:
                self.wait = self.wait+1 if i == self.last else 1
                self.last = i
                return choice
            preferred = action
            if not self.started and action != 5:
                self.heading = action
        self.started = True
        self.wait, self.last = 0, -1
        options = []
        for turn in (0, 1, 3):
            action = CLOCKWISE[(CLOCKWISE.index(self.heading)+turn) % 4]
            q = advance(pos, action)
            if free(q):
                options.append((self.visits[q], action))
                if turn == 0:
                    break
        self.turning = not options
        if any(action == preferred for _, action in options):
            self.heading = preferred
            return choice
        if options:
            self.heading = min(options, key=lambda item: item[0])[1]
        else:
            # A dead end requires two quarter turns over successive ticks.
            self.heading = CLOCKWISE[(CLOCKWISE.index(self.heading)+1) % 4]
        return dict(target=-1, action=self.heading if options else 0, known=known,
                    mode=("straight run" if candidates else "exploring") if options else "turn in place")
