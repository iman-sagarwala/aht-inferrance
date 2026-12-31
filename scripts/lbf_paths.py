"""Shared bidirectional A* for the full-information Oracle and local Forager."""
from heapq import heappop, heappush
from math import inf

MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


def distance(p, q):
    return abs(p[0]-q[0]) + abs(p[1]-q[1])


def advance(p, action):
    dy, dx = MOVES[action]
    return p[0]+dy, p[1]+dx


def neighbors(n, p):
    for action in range(1, 5):
        q = advance(p, action)
        if 0 <= q[0] < n and 0 <= q[1] < n:
            yield action, q


def bi_path(n, start, goal, free):
    if start == goal:
        return 0, 5
    if not free(goal):
        return None
    cost, queues, first = [{}, {}], [[], []], {}
    length, action = inf, 0

    def put(side, cell, g):
        # Balanced potentials give a lower bound from the two minimum keys.
        h = distance(cell, goal) - distance(cell, start)
        heappush(queues[side], (2*g + (-h if side else h), cell, g))
        cost[side][cell] = g

    put(0, start, 0)
    put(1, goal, 0)
    side = 0
    while queues[0] and queues[1]:
        if queues[0][0][0] + queues[1][0][0] >= 2*length:
            break
        _, cell, g = heappop(queues[side])
        if cost[side][cell] != g:
            continue
        for move, q in neighbors(n, cell):
            if not free(q) or cost[side].get(q, inf) <= g+1:
                continue
            if not side:
                first[q] = first.get(cell, move)
            put(side, q, g+1)
            candidate = g+1+cost[1-side].get(q, inf)
            if candidate < length:
                length, action = candidate, first[q]
        side = 1-side
    return None if length == inf else (length, action)
