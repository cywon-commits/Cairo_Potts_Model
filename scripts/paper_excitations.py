"""Paper Sec. V C / Figs. 4 and 9: lowest excitations of the two zero-temperature states.

On an Lx x Ly Cairo torus (sites kept explicitly) the three-colour ground state and
the two-colour ground state are written down analytically, and ALL modifications of
one, two and three sites (every listed site changes colour) are enumerated.  The
script reports, on the T = 0 coexistence line q = 2 - p/2, the lowest gaps and their
degeneracies (the second line printed is the next level, which may be a pair of
independent lowest excitations), to be compared with

    three-colour:  p/2 (N/6),      2 - 3p/2 (N/4)
    two-colour  :  1 - p/2 (2N/3), 2 - 3p/2 (N/3)

Colours in code: 0 = free, 1 = cost p, 2 = cost q.  Writes data/paper_excitations.json.
"""
import itertools, json, os, sys
from collections import Counter
import numpy as np


def cairo_graph(Lx, Ly):
    A = lambda x, y: (x % Lx) * Ly + (y % Ly)
    NA = Lx * Ly
    h = lambda x, y: NA + 2 * A(x, y)
    v = lambda x, y: NA + 2 * A(x, y) + 1
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            bonds += [(h(x, y), A(x, y)), (h(x, y), A(x + 1, y)),
                      (v(x, y), A(x, y)), (v(x, y), A(x, y + 1))]
            bonds.append((h(x, y), h(x, y + 1)) if (x + y) % 2 == 0 else (v(x, y), v(x + 1, y)))
    return 3 * NA, bonds, A, h, v


def potts_state(Lx, Ly):
    """alpha = (x+y) even -> colour 2; beta -> x mod 2; B = other cheap colour than its beta."""
    N, bonds, A, h, v = cairo_graph(Lx, Ly)
    s = np.zeros(N, int)
    beta = lambda x, y: x % 2
    for x in range(Lx):
        for y in range(Ly):
            alpha = (x + y) % 2 == 0
            s[A(x, y)] = 2 if alpha else beta(x, y)
            s[h(x, y)] = 1 - (beta(x + 1, y) if alpha else beta(x, y))
            s[v(x, y)] = 1 - (beta(x, y + 1) if alpha else beta(x, y))
    return s


def m_state(Lx, Ly):
    N, bonds, A, h, v = cairo_graph(Lx, Ly)
    s = np.zeros(N, int)
    for x in range(Lx):
        for y in range(Ly):
            s[A(x, y)] = 1
    return s


def energy(s, bonds, cost):
    return sum(1 for i, j in bonds if s[i] == s[j]) + sum(cost[c] for c in s)


def spectrum(s0, bonds, cost, kmax=3, emax=1.2):
    """Energies (above s0) of all states differing from s0 on 1..kmax sites, each counted once."""
    N = len(s0)
    nb = [[] for _ in range(N)]
    for i, j in bonds:
        nb[i].append(j); nb[j].append(i)
    cnt = Counter()
    s = s0.copy()
    for k in range(1, kmax + 1):
        for sites in itertools.combinations(range(N), k):
            involved = set(sites)
            for i in sites:
                involved.update(nb[i])
            loc = [(i, j) for i in sites for j in nb[i] if not (j in sites and j < i)]
            e_old = sum(1 for i, j in loc if s0[i] == s0[j])
            for new in itertools.product(*[[c for c in range(3) if c != s0[i]] for i in sites]):
                for i, c in zip(sites, new):
                    s[i] = c
                de = sum(1 for i, j in loc if s[i] == s[j]) - e_old
                de += sum(cost[c] - cost[s0[i]] for i, c in zip(sites, new))
                if de < emax:
                    cnt[round(de, 9)] += 1
            for i in sites:
                s[i] = s0[i]
    return cnt


def main():
    sizes = [(4, 4), (6, 4)]
    ps = [0.6, 0.9, 1.0, 1.2]
    out = []
    for Lx, Ly in sizes:
        N, bonds, *_ = cairo_graph(Lx, Ly)
        for p in ps:
            q = 2 - p / 2
            cost = [0.0, p, q]
            sP, sM = potts_state(Lx, Ly), m_state(Lx, Ly)
            eP, eM = energy(sP, bonds, cost) / N, energy(sM, bonds, cost) / N
            assert abs(eP - (5 * p / 12 + q / 6)) < 1e-12 and abs(eM - (p / 3 + 1 / 3)) < 1e-12
            row = {"Lx": Lx, "Ly": Ly, "N": N, "p": p, "q": q, "E_Potts": eP, "E_M": eM}
            for name, s0 in (("Potts", sP), ("M", sM)):
                cnt = spectrum(s0, bonds, cost)
                assert min(cnt) > 1e-9, "state is not a local minimum"
                low = sorted(cnt)[:2]
                row[name] = [{"gap": g, "count": cnt[g], "count_over_N": cnt[g] / N} for g in low]
            fam = {"Potts": [(p / 2, 1 / 6), (2 - 1.5 * p, 1 / 4)], "M": [(1 - p / 2, 2 / 3), (2 - 1.5 * p, 1 / 3)]}
            row["predicted"] = {}
            for k, L in fam.items():
                g0 = min(g for g, _ in L)
                row["predicted"][k] = [{"gap": g0, "count_over_N": sum(w for g, w in L if abs(g - g0) < 1e-9)}]
                got = row[k][0]
                row[k + "_lowest_matches"] = bool(abs(got["gap"] - g0) < 1e-9 and abs(got["count_over_N"] - row["predicted"][k][0]["count_over_N"]) < 1e-9)
            out.append(row)
            fmt = lambda L: ", ".join(f"{d['gap']:.3f} x {d['count_over_N']:.4f}N" for d in L)
            print(f"{Lx}x{Ly} p={p} q={q:.2f} | Potts: {fmt(row['Potts'])} | M: {fmt(row['M'])}")
            print(f"{'':>10}predicted lowest | Potts: {fmt(row['predicted']['Potts'])} | M: {fmt(row['predicted']['M'])}"
                  f" | match: {row['Potts_lowest_matches']}, {row['M_lowest_matches']}")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "paper_excitations.json")
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
