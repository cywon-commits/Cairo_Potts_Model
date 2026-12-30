"""Paper Sec. IV B / Fig. 5: zero-temperature phase diagram of Cairo in the (p, q) plane.

Exact T = 0 energies from the min-plus transfer matrix on cylinders (L = 4 on a
grid, L = 6 on selected points) are compared with the closed form

    E0/N = min( 5 c_mid/12 + c_exp/6 ,  c_mid/3 + 1/3 ,  5/3 ),
    c_mid = min(p, q), c_exp = max(p, q)          (p, q >= 0).

Residual entropies are counted on Lx x 4 tori in the (min, count) semiring.
Writes data/paper_t0_phase_diagram.json.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cairo_potts.tm_family import ground_energy_family, parse_layout, torus_ground_count

sel, n, _ = parse_layout("cairo")


def closed_form(p, q):
    cm, ce = min(p, q), max(p, q)
    cands = {"Potts": 5 * cm / 12 + ce / 6, "M": cm / 3 + 1 / 3, "U": 5 / 3}
    name = min(cands, key=cands.get)
    return cands[name], name


def main():
    out = {"grid_L4": [], "points_L6": [], "entropy": []}
    worst = 0.0
    grid = np.round(np.arange(0.0, 5.01, 0.25), 2)
    for p in grid:
        for q in grid:
            e = ground_energy_family(4, float(p), float(q), sel, n, iters=60)
            ef, ph = closed_form(p, q)
            worst = max(worst, abs(e - ef))
            out["grid_L4"].append({"p": float(p), "q": float(q), "E0": e, "closed": ef, "phase": ph})
    out["grid_L4_max_abs_dev"] = worst
    print(f"L=4 grid: {len(out['grid_L4'])} points, max |E_TM - E_closed| = {worst:.2e}")
    pts = [(3, 0), (1, 0), (2, 0), (2.5, 0), (1, 0.5), (1, 1.4), (1, 1.6), (1.5, 1.2),
           (1.3, 1.3), (1.4, 1.4), (5, 1), (5, 5), (4.5, 4.5), (0.3, 1.8), (0.3, 1.9)]
    worst6 = 0.0
    for p, q in pts:
        e = ground_energy_family(6, p, q, sel, n, iters=60)
        ef, ph = closed_form(p, q)
        worst6 = max(worst6, abs(e - ef))
        out["points_L6"].append({"p": p, "q": q, "E0": e, "closed": ef, "phase": ph})
        print(f"L=6  p={p:<4} q={q:<4} E0={e:.6f} closed={ef:.6f} ({ph})")
    out["points_L6_max_abs_dev"] = worst6
    # residual entropy per site, ln(#ground states)/N on Lx x 4 tori
    for p, q, label in [(1, 1.4, "Potts, off mirror"), (1, 1.6, "M, off mirror"),
                        (1, 0, "Potts, cheap pair degenerate (axis)"),
                        (1, 1, "mirror p=q (expected ln2/4 = %.5f)" % (np.log(2) / 4)),
                        (3, 0, "axis beyond the kite (Ising AF manifold)")]:
        row = {"p": p, "q": q, "label": label}
        for Lx in (4, 8):
            e, lg = torus_ground_count(Lx, 4, p, q, sel, n)
            row[f"s_{Lx}x4"] = lg / (3 * Lx * 4)
            row[f"lnW_{Lx}x4"] = lg
        out["entropy"].append(row)
        print(f"entropy p={p} q={q}: lnW(4x4)={row['lnW_4x4']:.4f} lnW(8x4)={row['lnW_8x4']:.4f}  [{label}]")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "paper_t0_phase_diagram.json")
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
