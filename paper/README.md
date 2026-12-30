# Manuscript

`main.tex` (REVTeX 4.2, PRE style) with the TikZ figure sources `fig_*.tex`; `mk_states.py`
regenerates `fig_states.tex`. Compile with `pdflatex main.tex` twice (needs `revtex4-2`, `tikz`, `pgfplots`).

## Which script backs which statement

| Paper | Statement | Script | Output |
|---|---|---|---|
| Sec. III, Fig. 2, Table I | zero-field entropy and correlation length | `scripts/verify.py`, `cairo_potts/tm.py` | `data/verification.json` |
| Sec. IV B, Fig. 5 | kite-shaped T = 0 phase diagram; residual entropies | `scripts/paper_t0_phase_diagram.py` | `data/paper_t0_phase_diagram.json` |
| Sec. IV B | truncated diced lattice: same composition, different boundary | `scripts/paper_truncated_diced.py` | `data/paper_truncated_diced.json` |
| Sec. V A, Fig. 6 | phase diagram at p = 1 | `scripts/tm_scan.py`, `scripts/first_order_line.py`, `scripts/mc_fss.py` | `data/phase_diagram_p1.json`, `data/first_order_line_p1.json` |
| Sec. V C, Fig. 7 | re-entrance at p = 0.3 | `scripts/first_order_line.py`, `scripts/reentrance_TI.py` | `data/phase_diagram_p0.3.json`, `data/first_order_line_p0.3*.log` |
| Sec. V C, Figs. 4 and 9 | lowest excitations: gaps and degeneracies | `scripts/paper_excitations.py` | `data/paper_excitations.json` |
| Sec. V C, Eq. (12), Fig. 8 | first-order line from zero-temperature counts | `scripts/paper_lowT_line.py` | `data/paper_lowT_line.json` |
| Sec. V C | p* = 1 and its slope in T | `scripts/p_star.py`, `scripts/p_star_bisect.py` | `data/p_star.json`, `data/p_star_T.json` |
| Sec. VI B, Table II | stripe layouts: period doubling and order | `scripts/layout_T0.py`, `scripts/layout_gap_scan.py`, `scripts/run_layout_pt.py` | `data/layout_T0.json`, `data/layout_tc_summary.json` |
| Sec. VI B | winding of the flip set is not protected | `scripts/paper_flip_cut_cost.py` | `data/paper_flip_cut_cost.json` |
| Sec. VII | triakis: one frustrated bond per K4, 1/3 per site | `scripts/paper_truncated_diced.py` | `data/paper_truncated_diced.json` |

`scripts/paper_truncated_diced.py` needs `ortools`; everything else needs `numpy` only
(the Monte Carlo modules also need `numba`).
