"""Value-first, time-tiebroken Oracle. See docs/oracle.js for browser implementation."""
from math import inf
from lbf_paths import advance, distance, neighbors, bi_path


def dispatch(n, locs, levels, blocks, fruits, points, needs, consumed, remaining):
    tasks = sorted((i for i in range(len(fruits)) if not consumed[i]), key=lambda i:-points[i])
    blocked = set(blocks) | set(locs) | {fruits[i] for i in tasks}
    def free(cell):
        return cell not in blocked

    paths, reserved, next_cells = {}, set(), set()
    available = list(range(len(locs)))
    out = [dict(target=-1, action=0) for _ in locs]
    while available:
        best = None
        for i in tasks:
            if best and points[i] < points[best[1]]:
                break
            limit = best[0][0] if best else remaining-1
            sides = [q for _, q in neighbors(n, fruits[i]) if q not in reserved]
            options = {}
            for a in available:
                choices = []
                for cell in sides:
                    if distance(locs[a], cell) > limit:
                        continue
                    if (a,cell) not in paths:
                        paths[a,cell] = bi_path(n, locs[a], cell, free)
                    path = paths[a,cell]
                    if path and path[0] <= limit:
                        choices.append((path[0], cell, path[1]))
                options[a] = sorted(choices)

            def search(k, team, used, ability, walk, total):
                nonlocal best
                if best and walk > best[0][0]:
                    return
                if ability >= needs[i]:
                    if any(ability-levels[a] >= needs[i] for a, *_ in team):
                        return
                    rank = walk, len(team), total
                    if not best or rank < best[0]:
                        best = rank, i, ability, team
                    return
                if len(team) == len(sides):
                    return
                for j in range(k, len(available)):
                    a = available[j]
                    for d, cell, move in options[a]:
                        if cell not in used:
                            search(j+1, team+[(a,d,cell,move)], used | {cell},
                                   ability+levels[a], max(walk,d), total+d)

            search(0, [], set(), 0, 0, 0)
        if not best:
            break
        (walk, _, _), i, ability, team = best
        tasks.remove(i)
        for a, d, cell, move in team:
            available.remove(a)
            reserved.add(cell)
            dest = advance(locs[a], move) if d else locs[a]
            wait = walk > 0 if not d else dest in next_cells
            if not wait:
                next_cells.add(dest)
            out[a] = dict(target=i, action=0 if wait else move, ability=ability,
                          eta=walk+1, distance=d, cell=cell[0]*n+cell[1])
    return out
