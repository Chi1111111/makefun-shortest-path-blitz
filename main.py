#!/usr/bin/env python3
"""Shortest-path queries on a large sparse directed graph.

Input (stdin):  one line "N M Q", then M lines "u v w" (directed edge
u -> v with non-negative integer weight w), then Q lines "s t" (queries).
Node ids may be 0-based or 1-based; ids are used as given, so either
convention works as long as it is consistent within the input.
Output (stdout): one line per query, the shortest distance s -> t, or -1
if t is unreachable from s.

Method: adjacency list + heapq Dijkstra. Queries are grouped by source so
each distinct source runs Dijkstra only once, and a run stops as soon as
every target asked from that source has been settled. Distance storage is
reset via a touched-node list, so repeated runs cost O(visited), not O(N).
Only the Python standard library is used.
"""
import sys
from heapq import heappush, heappop

INF = 1 << 62


def bidirectional(adj, radj, s, t, dist_f, dist_b):
    """Bidirectional Dijkstra for a single s-t query.

    Expands whichever frontier has the smaller minimum tentative distance
    and stops once the two frontier minima sum to at least the best
    complete path found through a meeting node/edge (valid for
    non-negative weights, including zero). dist_f/dist_b are scratch
    arrays restored to INF before returning.
    """
    touched_f = [s]
    touched_b = [t]
    dist_f[s] = 0
    dist_b[t] = 0
    heap_f = [(0, s)]
    heap_b = [(0, t)]
    mu = INF
    push = heappush
    pop = heappop
    while heap_f and heap_b:
        # Discard stale heap tops so the termination test uses real minima.
        while heap_f and heap_f[0][0] != dist_f[heap_f[0][1]]:
            pop(heap_f)
        while heap_b and heap_b[0][0] != dist_b[heap_b[0][1]]:
            pop(heap_b)
        if not heap_f or not heap_b:
            break
        if heap_f[0][0] + heap_b[0][0] >= mu:
            break
        if heap_f[0][0] <= heap_b[0][0]:
            d, u = pop(heap_f)
            other = dist_b[u]
            if other != INF and d + other < mu:
                mu = d + other
            for v, w in adj[u]:
                nd = d + w
                if nd < dist_f[v]:
                    if dist_f[v] == INF:
                        touched_f.append(v)
                    dist_f[v] = nd
                    push(heap_f, (nd, v))
                    other = dist_b[v]
                    if other != INF and nd + other < mu:
                        mu = nd + other
        else:
            d, u = pop(heap_b)
            other = dist_f[u]
            if other != INF and d + other < mu:
                mu = d + other
            for v, w in radj[u]:
                nd = d + w
                if nd < dist_b[v]:
                    if dist_b[v] == INF:
                        touched_b.append(v)
                    dist_b[v] = nd
                    push(heap_b, (nd, v))
                    other = dist_f[v]
                    if other != INF and nd + other < mu:
                        mu = nd + other
    for node in touched_f:
        dist_f[node] = INF
    for node in touched_b:
        dist_b[node] = INF
    return mu if mu != INF else -1


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if len(data) < 3:
        return
    n, m, q = data[0], data[1], data[2]
    pos = 3

    # Adjacency list; size n+1 so both 0-based (0..n-1) and 1-based
    # (1..n) ids are valid indices without renumbering.
    adj = [[] for _ in range(n + 1)]
    end = pos + 3 * m
    edge_seg = data[pos:end]
    pos = end
    for u, v, w in zip(edge_seg[0::3], edge_seg[1::3], edge_seg[2::3]):
        if 0 <= u <= n and 0 <= v <= n:
            adj[u].append((v, w))

    end = pos + 2 * q
    seg = data[pos:end]
    queries = list(zip(seg[0::2], seg[1::2]))

    answers = [-1] * len(queries)

    # Group query indices by source; collect the target set per source
    # for early termination.
    by_source = {}
    for i, (s, t) in enumerate(queries):
        if s == t:
            answers[i] = 0
        else:
            entry = by_source.get(s)
            if entry is None:
                by_source[s] = entry = ([], set())
            entry[0].append(i)
            entry[1].add(t)

    dist = [INF] * (n + 1)
    dist_b = None
    radj = None
    push = heappush
    pop = heappop
    for s, (indices, targets) in by_source.items():
        if not (0 <= s <= n):
            continue  # answers stay -1
        # A source asked about a single target is usually far cheaper with
        # bidirectional search than with a full single-source run.
        if len(indices) == 1:
            i = indices[0]
            t = queries[i][1]
            if 0 <= t <= n:
                if radj is None:
                    radj = [[] for _ in range(n + 1)]
                    for u, v, w in zip(
                        edge_seg[0::3], edge_seg[1::3], edge_seg[2::3]
                    ):
                        if 0 <= u <= n and 0 <= v <= n:
                            radj[v].append((u, w))
                    dist_b = [INF] * (n + 1)
                answers[i] = bidirectional(adj, radj, s, t, dist, dist_b)
            continue
        remaining = len(targets)
        touched = [s]
        dist[s] = 0
        heap = [(0, s)]
        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if u in targets:
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    if dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    push(heap, (nd, v))
        for i in indices:
            d = dist[queries[i][1]] if 0 <= queries[i][1] <= n else INF
            answers[i] = d if d != INF else -1
        for node in touched:
            dist[node] = INF

    sys.stdout.write("\n".join(map(str, answers)))
    if answers:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
