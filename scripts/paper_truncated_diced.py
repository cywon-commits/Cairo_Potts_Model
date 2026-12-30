"""Paper Sec. IV B (independence of f_exp and b_min) and Sec. VII (triakis remark).

Exact ground states by CP-SAT (ortools) of the antiferromagnetic 3-state Potts model with
costs (0, p, q) on

  * the truncated diced lattice (every diced site replaced by a polygon with as many
    corners as its coordination; planar, coordination 3, the only odd faces are disjoint
    triangles), L x L diced cells, N = 12 L^2;
  * the triakis triangular lattice (triangular lattice + a threefold site in every
    triangle), N = 3 L^2, at zero cost, for the frustration bound 1/3.

Reported per site: energy, colour fractions, frustrated bonds.  Expected on truncated
diced: three-colour phase with f_exp = 1/6, f_mid = 5/12 for max(p, q) < 1; just outside,
a state that frustrates half of the triangles (f_exp = 1/12, 1/12 frustrated bond).
Writes data/paper_truncated_diced.json.
"""
import json, math, os, sys
import numpy as np
from ortools.sat.python import cp_model


def diced(L):
    idx = {}
    def sid(k, i, j):
        return idx.setdefault((k, i % L, j % L), len(idx))
    E = set()
    for i in range(L):
        for j in range(L):
            for c in [(i, j), (i + 1, j), (i, j + 1)]:
                E.add((sid("H", *c), sid("U", i, j)))
            for c in [(i + 1, j), (i, j + 1), (i + 1, j + 1)]:
                E.add((sid("H", *c), sid("D", i, j)))
    return idx, E


def truncated_diced(L):
    a1 = np.array([1.0, 0.0]); a2 = np.array([0.5, math.sqrt(3) / 2])
    idx, E = diced(L)
    key = {n: k for k, n in idx.items()}
    def pos(n):
        k, i, j = key[n]
        return i * a1 + j * a2 + {"H": 0, "U": 1, "D": 2}[k] * (a1 + a2) / 3
    def mi(d):
        return min((d + i * L * a1 + j * L * a2 for i in (-1, 0, 1) for j in (-1, 0, 1)), key=np.linalg.norm)
    nb = {}
    for a, b in E:
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    V = {}
    for s in nb:
        for t in nb[s]:
            V[(s, t)] = len(V)
    edges = set()
    for s in nb:
        ts = sorted(nb[s], key=lambda t: math.atan2(*mi(pos(t) - pos(s))[::-1]))
        for k, t in enumerate(ts):
            edges.add(tuple(sorted((V[(s, t)], V[(t, s)]))))            # bond inherited from diced
            edges.add(tuple(sorted((V[(s, t)], V[(s, ts[(k + 1) % len(ts)])]))))  # polygon side
    return len(V), sorted(edges)


def triakis(L):
    idx = {}
    def v(k, i, j):
        return idx.setdefault((k, i % L, j % L), len(idx))
    E = set()
    for i in range(L):
        for j in range(L):
            t = v("T", i, j)
            for o in [v("T", i + 1, j), v("T", i, j + 1), v("T", i + 1, j - 1)]:
                E.add(tuple(sorted((t, o))))
            for c in [(i, j), (i + 1, j), (i, j + 1)]:
                E.add(tuple(sorted((v("U", i, j), v("T", *c)))))
            for c in [(i + 1, j), (i, j + 1), (i + 1, j + 1)]:
                E.add(tuple(sorted((v("D", i, j), v("T", *c)))))
    return len(idx), sorted(E)


def solve(N, E, p, q, tl=120, K=1000):
    m = cp_model.CpModel()
    x = [[m.NewBoolVar("") for _ in range(3)] for _ in range(N)]
    for r in x:
        m.AddExactlyOne(r)
    m.Add(x[0][2] == 0) if p == q == 0 else None
    fr = []
    for a, b in E:
        for c in range(3):
            y = m.NewBoolVar(""); m.Add(y >= x[a][c] + x[b][c] - 1); fr.append(y)
    cost = [0, int(round(K * p)), int(round(K * q))]
    m.Minimize(K * sum(fr) + sum(cost[c] * x[n][c] for n in range(N) for c in (1, 2)))
    s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = tl; s.parameters.num_workers = 8
    st = s.Solve(m)
    col = [max(range(3), key=lambda c: s.Value(x[n][c])) for n in range(N)]
    nfr = sum(col[a] == col[b] for a, b in E)
    return {"p": p, "q": q, "E_per_site": s.ObjectiveValue() / K / N, "bound_per_site": s.BestObjectiveBound() / K / N,
            "status": s.StatusName(st), "fractions": [col.count(c) / N for c in range(3)], "frustrated_per_site": nfr / N}


def main():
    out = {"truncated_diced": [], "triakis": []}
    pts = [(0.5, 0.8), (0.2, 0.9), (0.9, 0.95), (0.5, 0.98), (0.98, 0.5), (0.5, 1.02), (1.02, 0.5), (0.3, 1.1), (0.6, 1.5), (0.0, 0.98), (0.0, 1.02)]
    for L in (4, 6):
        N, E = truncated_diced(L)
        deg = np.bincount(np.array(E).ravel())
        assert set(deg) == {3}, "truncated diced must be 3-regular"
        for p, q in pts:
            r = solve(N, E, p, q); r.update(L=L, N=N)
            cm, ce = min(p, q), max(p, q)
            r["three_colour_formula"] = 5 * cm / 12 + ce / 6
            out["truncated_diced"].append(r)
            print(f"trunc. diced N={N} p={p} q={q}: E={r['E_per_site']:.5f} ({r['status']}) 3-col formula={r['three_colour_formula']:.5f} "
                  f"fractions={[round(f, 4) for f in r['fractions']]} frustrated={r['frustrated_per_site']:.4f}")
    for L in (6,):
        N, E = triakis(L)
        r = solve(N, E, 0, 0); r.update(L=L, N=N)
        out["triakis"].append(r)
        print(f"triakis N={N} zero cost: frustrated bonds per site = {r['frustrated_per_site']:.5f} ({r['status']}); K4 bound = {1/3:.5f}")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "paper_truncated_diced.json")
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
