# Frozen gate and holdout definition

The original 82 planning inputs and their recorded latencies are the development set. The thresholds below were chosen on that set before generating the new states, whole routes or timing results. They are empirical choices. Each pair of acceleration limits or prices stays with its physical initial state. The original return course is entirely in the development set.

The four-motor model uses ordinary PACES. For the two-wheel Scout stop predictor, enable the stronger bound when all of the following hold.

* The maximum measured absolute side speed is at most 20% of its hard speed limit.
* Translation or rotation dominates the wheel travel demand. With signed longitudinal error s, heading error θ, and effective track W, the smaller of |s| and W|θ|/2 is at most 7.5% of the larger.
* Put d=|s|+W|θ|/2, speed limit V and acceleration limit a. The rest-to-rest wheel travel time is 2√(d/a) for d≤V²/a and d/V+V/a otherwise. Enable for times between 25% and 65% of the prediction window NΔt, inclusive. This speed-profile estimate is a decision feature, independent of the mathematical stopping certificate.

No case name, seed, family, measured solver cost, stopping index, future observation, or test label enters the gate. On the development archive, 26 of 82 inputs pass. Applying the frozen selection retrospectively routes 269 of the 326 available stage savings through the stronger branch. The 26 positive gate decisions include 22 previously faster requests and four previously slower requests. This is a development diagnostic using the old implementation's times.

## Fresh inputs

* Eight independently seeded hover-transfer starts, seeds 8800–8807. The first four use the published mild ranges and the remaining four the demanding ranges. All carry both prices, 0.05 and 0.20.
* Twenty-four new Scout parking starts, seeds 8600–8623, six per existing approach family. A fresh reset on the official MuJoCo plant gives each initial observation. Both acceleration limits, 0.4 and 1.0 m/s², use the same measured observation.
* Two entire new circuits are independent of the old return-course spline. Run the official four-wheel plant from rest under the existing immediate-update course controller. Route one is a 2.5 m by 1.5 m semiaxis ellipse in 60 s. Route two adds a 0.6 m second harmonic to the x coordinate of an ellipse with semiaxes 2.4 and 1.5 m in 68 s. Each uses a smooth cubic phase, a four-second settling period, and a 0.1 s control period. For each circuit take the physical observations at 10, 30, 50, 70 and 90% of its lap. Use the known reference one second ahead as the stationary target. Include both wheel acceleration limits at every sampled observation.

The resulting 84 planning inputs comprise 16 flight, 48 parking and 20 moving observations/settings. The latter 20 come from two whole simulated trajectories. The separately timed closed-loop docking study uses seeds 9700–9707.
