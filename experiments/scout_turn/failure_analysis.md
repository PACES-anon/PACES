# Archived turning failures

The three fresh 50 ms runs that failed with the screened planner each installed all 40 requests on time. Measurements below come from the archived 5 Hz pose and encoder observations, including the 8 s endpoint. The closest sampled approach is an upper bound on the minimum distance between releases.

| Seed | Direction | First sample within 35 cm (s) | Closest sample (cm) | Final body-forward error (cm) | Final signed body-lateral error (cm) | Final blended heading residual (rad) | Final absolute dock heading error (rad) |
|---|---|---:|---:|---:|---:|---:|---:|
| 10102 | right | 2.2 | 22.26 | −0.01 | +22.26 | 0.0055 | 1.255 |
| 10106 | right | 2.8 | 19.39 | +0.04 | −19.42 | 0.0065 | 0.758 |
| 10109 | left | 2.2 | 20.63 | −0.05 | +21.43 | 0.0078 | 1.076 |

With the dock at the world origin, the signed body-forward and lateral errors are $x\cos\psi+y\sin\psi$ and $-x\sin\psi+y\cos\psi$. As lateral displacement persists, the original QP receives a vanishing forward projection and an almost vanishing heading error relative to its blended reference. This explains how the vehicle can come to rest outside the 12 cm position tolerance. The final physical translation speeds are below 0.3 cm/s for all three runs.

The terminal intervention switches on acquisition within 35 cm. At each release it chooses the nominal tangent, reversing within 30° of its antipode, caps the magnitude of requested progress at 16 cm and multiplies it by the squared positive part of the cosine of the heading error. It adds $0.35(v_L+v_R)/2$ to the longitudinal error to damp incoming motion. Below or at 8 cm it tracks dock heading and the longitudinal position projection, retaining damping as the chassis turns. The 12 cm exit radius returns it to position acquisition after drift. The same rule accepts either the chord or arc approach reference. Each episode starts in approach mode and each command comes from the screened QP.

Regenerate the release-level coordinates from the archived runs:

```sh
python3 -m experiments.scout_turn.diagnose --out /tmp/scout-failure-history.csv
cmp /tmp/scout-failure-history.csv experiments/scout_turn/failure_history.csv
```
