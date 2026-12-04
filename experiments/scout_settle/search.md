# Compiled dual lower bounds

For the fixed wheel QP, let the dynamics residual at stage k be $x_{k+1}-Ax_k-Bu_k$, fix the measured $x_0=x$, and retain the original coordinate boxes. Add the residual multiplied by any finite sequence $y_1,\ldots,y_T$ to the objective. The added term vanishes on every feasible trajectory, so minimizing the Lagrangian over the boxes gives a lower bound. The only observation-dependent terms in this minimization are the fixed initial cost and the first dynamics right-hand side. For horizon $T$ and witness $i$ this gives

$$
D_{Ti}(x)=\tfrac12 x^\top Qx+c_{Ti}-y_{Ti,1}^{\top}Ax.
$$

The constant contains the time price, the $T$ input-box minima, the $T-1$ free running-state-box minima and the terminal-state-box minimum. Every finite witness yields a valid bound, irrespective of its distance from the observation. Taking the maximum over witnesses preserves the inequality separately at each horizon. Different horizons may obtain their maximum from different witnesses. The online solver chooses the smallest current floor, recovers a feasible cost for that horizon and keeps every potentially competitive horizon, including ties. Its guarded comparison and exact wheel-command recovery are shared with the earlier screen. [Offline compilation and evaluation](affine_cuts.py) · [Horizon search](affine.py)

The stored constants include downward allowances for coefficient products, scalar box minima and their sum. Query-time evaluation includes an additional allowance for the initial quadratic term and affine product. Before using global sign reversal and exchanging the left and right wheels, the solver checks the exact corresponding symmetries of both dynamics matrices and the weights and boxes. The artifact is pinned by a SHA-256 digest and the QP model key. On a different supported wheel model it falls back to the previous transferred-dual search. Tests compare compiled bounds with exact rational evaluations and exercise the two symmetries, nonfinite lower-bound fallback and earliest tied horizons. [Numerical tests](test_affine.py)

## Preparation cost

Each of the 58 horizons has 1,609 constants with six leading-multiplier coefficients each. The offline generator reuses the earlier 80 synthetic states (4,640 QPs) and solves another 14,152 QPs on 244 approach, capture and turning states. It samples 924 witnesses from the previous interpolation grid and adds 441 interpolants from the additional approach grid, along with the 244 newly solved witnesses. All anchors and interpolants are synthetic. The packaged coefficients occupy 3,792,934 bytes (3.62 MiB). Single cold construction times on the fixed-input benchmark were 73.00 ms for the interpolated bank and 80.03 ms for compiled cuts. This setup cost is separate from measured per-request times.

```sh
python -m experiments.scout_settle.generate --out /tmp/scout_planes.npz
python -m experiments.scout_settle.fixed measure --out rerun/scout_settle/fixed
python -m experiments.scout_settle.fixed verify --data experiments/scout_settle/fixed_data --out build/scout_settle/fixed-check
```

## Fixed-input evidence

At the prior 32 starts, use recorded QP states from the combined braking-preview controller at 50 ms. The predetermined releases are 0, 2, 4, 6, 10, 14, 18, 22, 30 and 38. The two warmed solvers run from the same state in both within-input orders. Report each input's median latency over its two solves, then calculate percentiles over inputs.

| Group | Inputs | Candidate QPs, bank → cuts | P50, bank → cuts (ms) | P95, bank → cuts (ms) |
| --- | ---: | ---: | ---: | ---: |
| All | 320 | 869 → 820 | 4.18 → 2.24 | 9.14 → 6.19 |
| Approach | 150 | 502 → 410 | 5.69 → 3.97 | 9.91 → 6.40 |
| Acquire | 60 | 161 → 198 | 3.93 → 1.57 | 7.87 → 4.41 |
| Align | 110 | 206 → 212 | 0.27 → 0.28 | 7.88 → 4.81 |

Horizon, recovered objective and every wheel target matched the archived QP solution on all 320 inputs. The acquire and align groups solved more candidate QPs with the new screen but had smaller P95 latencies. Affine evaluation replaces online dual interpolation and box minimization, and the solve order can also change which horizon lengths are visited. The timing batch does not isolate these two contributions. [Measured statistics](fixed_data/summary.csv) · [Source and timing manifest](fixed_data/protocol.json)
