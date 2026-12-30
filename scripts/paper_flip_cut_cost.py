"""Paper Sec. VI B: the period-doubled order is not topologically protected.

Reference colouring = ground state of the unpaired backbone (fourfold sites in the middle
colour, edge sites in the free colour).  In a ground state of a stripe layout the sites
that exchange the two old colours form the "flip" set; it may wind around the cylinder.
Forbidding the free colour on the fourfold sites of one row (y = 0) removes every winding
flip cycle.  The script computes, with exact min-plus (T = 0) transfer matrices along x on
cylinders of circumference L, the extra energy per structural period caused by that cut.

A cost that saturates with L means the winding can be cut locally at finite energy.
Usage: python paper_flip_cut_cost.py [Lmax]   (default 8; L = 10 takes several minutes per layout)
Writes data/paper_flip_cut_cost.json.
"""
import json, os, sys
from math import gcd
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cairo_potts.tm_family import local_energy_tables, minplus_column, parse_layout
from cairo_potts.model import Q


def rate(L, p, q, sel, n, cut, iters):
    P = 2 * n // gcd(2, n)
    em = local_energy_tables(p, q)
    states = np.array(np.unravel_index(np.arange(Q ** L), (Q,) * L)).T
    bad = states[:, 0] == 0                 # fourfold site (x, 0) in the free colour = flipped
    v = np.zeros(Q ** L)
    if cut:
        v[bad] = np.inf
    shifts = []
    for _ in range(iters):
        for x in range(P):
            v = minplus_column(v, x, L, em, sel)
            if cut:
                v[bad] = np.inf
        m = v.min(); shifts.append(m); v = v - m
    return float(np.mean(shifts[iters // 2:])), P


def main():
    Lmax = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    p = 0.1
    cases = [("(3,1)", "4:0,1,2", 0.5), ("(3,5)", "8:0,1,2", 0.5), ("(5,1)", "6:0,1,2,3,4", 1.06),
             ("(5,3)", "8:0,1,2,3,4", 0.5), ("(3,5)", "8:0,1,2", 1.04)]
    out = []
    for name, spec, q in cases:
        sel, n, x = parse_layout(spec)
        for L in range(4, Lmax + 1, 2):
            iters = 60 if L <= 8 else 30
            e0, P = rate(L, p, q, sel, n, False, iters)
            e1, _ = rate(L, p, q, sel, n, True, iters)
            row = {"layout": name, "spec": spec, "x": x, "p": p, "q": q, "L": L, "period": P,
                   "E0_per_site": e0 / (3 * P * L), "cut_cost_per_period": e1 - e0}
            out.append(row)
            print(f"{name:6s} q={q:<5} L={L:2d}  E0/N={row['E0_per_site']:.6f}  cut cost per period = {row['cut_cost_per_period']:.4f} J", flush=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "paper_flip_cut_cost.json")
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
