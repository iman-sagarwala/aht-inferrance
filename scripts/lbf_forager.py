"""Online fruit estimates for the full-board Forager with local teammate support."""
from collections import Counter
from lbf_paths import advance, distance, neighbors, bi_path

CLOCKWISE = (1, 4, 2, 3)


def loading_path(size, start, fruit, free):
    if distance(start, fruit) == 1:
        return 0, 5
    best = None
    for _, cell in neighbors(size, fruit):
        if best and distance(start, cell) >= best[0]:
            continue
        path = bi_path(size, start, cell, free)
        if path and (not best or path[0] < best[0]):
            best = path
    return best


class Forager:
    radius = None  # None means unrestricted sight.
    support_radius = 3

    def __init__(self, i):
        self.i = i
        self.heading = (4, 2, 3, 1)[i % 4]
        self.time, self.retry = 0, {}
        self.visits = Counter()
        self.stats = {}
        self.wait, self.last = 0, -1

    def observe(self, kind, points):
        total, count = self.stats.get(kind, (0, 0))
        self.stats[kind] = total+points, count+1

    def decide(self, size, locs, levels, blocks, fruits, types, needs, consumed):
        pos = locs[self.i]
        self.visits[pos] += 1
        self.time += 1
        if self.wait >= 5:
            self.retry[self.last] = self.time + 5

        sight = size-1 if self.radius is None else self.radius

        def sees(p):
            return max(abs(p[0]-pos[0]), abs(p[1]-pos[1])) <= sight

        ability = sum(level for (y, x), level in zip(locs, levels)
                      if max(abs(y-pos[0]), abs(x-pos[1])) <= self.support_radius)
        visible = [i for i, p in enumerate(fruits) if not consumed[i] and sees(p)]
        blocked = {p for p in blocks+locs if sees(p)} | {fruits[i] for i in visible}

        def free(p):
            return min(p) >= 0 and max(p) < size and sees(p) and p not in blocked

        candidates = []
        for i in visible:
            if needs[i] > ability or self.retry.get(i, 0) > self.time:
                continue
            path = loading_path(size, pos, fruits[i], free)
            if path:
                candidates.append((path[0], i, path[1]))
        means = {t: total/n for t, (total, n) in self.stats.items()}
        known = [[t, means[t], self.stats[t][1]] for t in sorted(means)]
        if candidates:
            def rank(item):
                d, i, _ = item
                value = means.get(types[i])
                return (value is not None, -(value or 0)/(1+d), d, i)

            candidates.sort(key=rank)
            d, i, action = candidates[0]
            self.wait = (self.wait+1 if i == self.last else 1) if action == 5 else 0
            self.last = i
            if action != 5:
                self.heading = action
            options = [[dist_i, dist, means.get(types[dist_i])] for dist, dist_i, _ in candidates]
            return dict(target=i, action=action, distance=d, known=known, options=options,
                        mode="points/step" if types[i] in means else "try new type")
        self.wait, self.last = 0, -1
        options = []
        for turn in (0, 1, 3):
            action = CLOCKWISE[(CLOCKWISE.index(self.heading)+turn) % 4]
            q = advance(pos, action)
            if free(q):
                options.append((self.visits[q], action))
                if turn == 0:
                    break
        if options:
            self.heading = min(options, key=lambda item: item[0])[1]
        else:
            # A dead end requires two quarter turns over successive ticks.
            self.heading = CLOCKWISE[(CLOCKWISE.index(self.heading)+1) % 4]
        return dict(target=-1, action=self.heading if options else 0, known=known,
                    mode="exploring" if options else "turn in place")
