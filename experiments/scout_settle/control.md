# Wheel-speed allocation during approach

At a 100 ms budget, historical left turns 12105 and 12141 both first entered final yaw alignment at 5.8 s, at −126.2° and −127.0°. Replay on the contact plant gave signed chassis yaw rates of −0.462 and −0.479 rad/s at the switch, increasing the angular error. In each approach there were five release observations with both measured wheels above 95% of their speed cap. The largest heading error supplied to the QP on those releases was 0.96 and 1.07 rad, respectively. The vehicles reached the 8 s position and orientation tolerances, yet their final yaw rates were 0.513 and 0.561 rad/s. In the previously archived 20 ms reverse-order repeat, both switched at 6.0 s and ended above 1.35 rad/s. [Historical physical replay](residuals.csv)

For an effective track width $b$, opposing wheel accelerations of magnitude $a$ give a nominal yaw acceleration $\alpha=2a/b$. Let $e_\psi$ be the heading error returned by the preceding braking-preview guidance. A symmetric triangular rest-to-rest turn through $|e_\psi|$ has ideal peak yaw rate $\sqrt{\alpha |e_\psi|}$. Clip that rate at the opposed-wheel speed limit and allocate the remaining common wheel speed to progress:

$$
\omega_p = \min(2V/b,\sqrt{\alpha |e_\psi|}),\qquad
v_p = \max(0,V-b\omega_p/2),\qquad
d_p = H v_p + v_p^2/(2a).
$$

The shared wheel-speed relation $|v|+b|\omega|/2\le V$ motivates the allocation. We use $H=0.90$ s, four release intervals plus nominal wheel lag, $a=1$ m/s², $V=0.75$ m/s and $b=0.98$ m. During approach the QP receives the original signed longitudinal error clipped in magnitude to $d_p$. Its heading and four wheel-state coordinates are carried over. The QP computes each command under the original hard bounds. The time profile is a steering heuristic built from nominal kinematics. Physical yaw response and contact slip are measured by MuJoCo. The prior 35 cm acquisition, 8 cm yaw alignment and 12 cm reacquisition tests still apply. [Controller](guidance.py)

In the fixed-delay development test, 32 starts from each of the two previous cohorts drive independent controllers with the original dual-bank solver. At 6 and 14 ms deterministic command installation delay, the braking-preview reference docked on 63/64; the allocation docked on 64/64 at both delays. For 6 ms, all-start median terminal distance changed from 1.14 to 0.66 cm, and median angular error at first alignment changed from 60.9° to 16.1°. For 14 ms the corresponding changes were 1.26 to 0.55 cm and 59.3° to 17.6°. The 256 development rollouts are separate from the new measured-delay cohort. [Development episodes](development.csv)

From the repository root with the pinned simulation dependencies and prepared plant:

```sh
python -m experiments.scout_settle.diagnose --model build/reviewer-dependencies/scout/plant --out rerun/scout_settle/residuals.csv
python -m experiments.scout_settle.development --model build/reviewer-dependencies/scout/plant --out rerun/scout_settle/development.csv
python -m unittest experiments.scout_settle.test_guidance
```
