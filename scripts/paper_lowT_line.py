"""Paper Eq. (12) / Fig. 8: first-order line from zero-temperature excitation counts.

    q_c(T) = q_0 + (T / f_exp) [ sum_k g_k^Potts exp(-D_k^Potts/T) - sum_k g_k^M exp(-D_k^M/T) ],
    q_0 = 2 - p/2, f_exp = 1/6,
    three-colour: (p/2, 1/6), (2 - 3p/2, 1/4);  two-colour: (1 - p/2, 2/3), (2 - 3p/2, 1/3).

Compared with the transfer-matrix coexistence line already in data/
(first_order_line_p1.json, first_order_line_p0.3.log; largest L at each T).
Writes data/paper_lowT_line.json.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def qc_lowT(p, T):
    P = [(p / 2, 1 / 6), (2 - 1.5 * p, 1 / 4)]
    M = [(1 - p / 2, 2 / 3), (2 - 1.5 * p, 1 / 3)]
    s = sum(g * np.exp(-d / T) for d, g in P) - sum(g * np.exp(-d / T) for d, g in M)
    return 2 - p / 2 + 6 * T * s


def load(p):
    if p == 1:
        rows = json.load(open(os.path.join(DATA, "first_order_line_p1.json")))
    else:
        rows = []
        for name in ("first_order_line_p0.3.log", "first_order_line_p0.3_part1.log", "first_order_line_p0.3_part2.log"):
            for line in open(os.path.join(DATA, name)):
                line = line.strip()
                if line.startswith("{"):
                    rows.append(json.loads(line))
    best = {}
    for r in rows:
        T = round(r["T"], 6)
        if T not in best or r["L"] > best[T]["L"]:
            best[T] = r
    return [best[T] for T in sorted(best)]


def main():
    out = {}
    for p in (1, 0.3):
        tab = []
        print(f"p = {p}:   T     L   q_c(TM)      q_c(Eq.12)   difference")
        for r in load(p):
            T = r["T"]
            pred = float(qc_lowT(p, T))
            tab.append({"T": T, "L": r["L"], "qc_TM": r["qc"], "qc_lowT": pred, "diff": r["qc"] - pred,
                        "dn3": r.get("n3_lo", float("nan")) - r.get("n3_hi", float("nan"))})
            print(f"        {T:.3f} {r['L']:3d}  {r['qc']:.6f}   {pred:.6f}   {r['qc'] - pred:+.2e}")
        out[str(p)] = tab
    json.dump(out, open(os.path.join(DATA, "paper_lowT_line.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
