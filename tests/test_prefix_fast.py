"""Check the fast forward search against direct control-space least squares."""
import unittest

import numpy as np

from reproduction.prefix_fast import search
from reproduction.prefix_lqr import Stage


def batch_costs(x0, stages):
    """Compute both minima by rolling out each control basis direction explicitly."""
    stages = list(stages)
    widths = [s.B.shape[1] for s in stages]
    offsets = np.cumsum([0] + widths)

    def residual(controls, homogeneous):
        state = np.zeros_like(x0) if homogeneous else x0.copy()
        blocks = []
        for k, stage in enumerate(stages):
            u = controls[offsets[k]:offsets[k+1]]
            output = stage.H @ state
            blocks.extend([output if homogeneous else output-stage.y, stage.Lr @ u])
            state = stage.A @ state + stage.B @ u
            if not homogeneous:
                state += stage.a
        terminal = stages[-1].C @ state
        blocks.append(terminal if homogeneous else terminal-stages[-1].d)
        return np.concatenate(blocks)

    constant = residual(np.zeros(offsets[-1]), False)
    design = np.column_stack([residual(basis, True) for basis in np.eye(offsets[-1])])
    running_rows = len(constant) - len(stages[-1].d)
    costs = []
    for end in (running_rows, len(constant)):
        matrix, b = design[:end], constant[:end]
        u = np.linalg.lstsq(matrix, -b, rcond=None)[0]
        r = matrix @ u + b
        costs.append(.5 * (r @ r))
    return costs


def oracle_decision(free, arrival, min_horizon, price, mode):
    best, horizon = np.inf, None
    for t in range(min_horizon, len(arrival)+1):
        cost = arrival[t-1] + t*price
        if cost < best:
            best, horizon = cost, t
        time_floor = (t+1)*price
        bound = free[t-1] + time_floor
        test = time_floor if mode == "time" else bound
        guard = 1e-11 * max(1., abs(best), abs(test))
        if mode != "off" and test > best+guard:
            break
    return horizon, best, t, free[t-1], bound


def rank_deficient_stages():
    rng = np.random.default_rng(13061)
    n = 5
    stages = []
    for k in range(8):
        # Three unreachable state components, including an autonomous affine drift.
        A = np.diag([.83, .91, .78, .96, .88])
        A[:2,:2] += rng.normal(scale=.07, size=(2,2))
        B = np.zeros((n,2))
        B[:2] = rng.normal(scale=.3, size=(2,2))
        H = rng.normal(size=((1,3,2)[k%3],n))
        C = rng.normal(size=((2,1,4)[k%3],n))
        if len(C) > 1:
            C[-1] = C[0]
        Lr = np.array([[.6+.08*k, .21*(-1)**k], [-.12, 1.6-.08*k]])
        stages.append(Stage(A, B, rng.normal(scale=.2,size=n), H, rng.normal(size=len(H)),
                            C, rng.normal(size=len(C)), Lr))
    return stages


def constant_stage(running_residual, terminal_residual):
    z = np.zeros((1,1))
    return Stage(np.eye(1), z, np.zeros(1), z, np.array([running_residual]),
                 z, np.array([terminal_residual]), np.eye(1))


class FastSearchTest(unittest.TestCase):
    def test_affine_rank_deficient_all_horizons_and_stopping_rules(self):
        x0 = np.array([.4,-.9,.2,.1,.7])
        stages = rank_deficient_stages()
        free, arrival = np.asarray([batch_costs(x0, stages[:t])
                                    for t in range(1,len(stages)+1)]).T
        for t in range(1,len(stages)+1):
            with self.subTest(fixed_horizon=t):
                result = search(x0, iter(stages[:t]), t, .17, "off")
                self.assertEqual((result.horizon, result.scanned), (t,t))
                np.testing.assert_allclose([result.prefix_cost,result.cost],
                                           [free[t-1],arrival[t-1]+.17*t],rtol=2e-11,atol=2e-11)
        for price in (0., .03, 5.):
            for mode in ("off","time","prefix"):
                with self.subTest(price=price,mode=mode):
                    expected = oracle_decision(free,arrival,2,price,mode)
                    result = search(x0, iter(stages), 2, price, mode)
                    self.assertEqual((result.horizon,result.scanned), (expected[0],expected[2]))
                    np.testing.assert_allclose([result.cost,result.prefix_cost,result.future_lower_bound],
                                               [expected[1],expected[3],expected[4]],rtol=2e-11,atol=2e-11)
                    for later in range(result.scanned+1,len(stages)+1):
                        self.assertLessEqual(result.future_lower_bound,arrival[later-1]+later*price+2e-11)

    def test_ill_scaled_reachable_and_unreachable_directions(self):
        x0 = np.array([.7,-.32,.2])
        stages = []
        for k in range(5):
            A = np.array([[.93,.09,0.],[-.04,.87,0.],[0.,0.,1.01]])
            B = np.array([[.25,.002],[.011,-.16],[0.,0.]])
            H = np.array([[4e-3,-.014,0.],[.015,30.,-.23]])
            C = np.array([[250.,-.03,.04],[.01,.006,1.2],[0.,0.,0.]])
            Lr = np.array([[.0005*(1+k),-.0003],[0.,100./(k+1)]])
            stages.append(Stage(A,B,np.array([.05,-.02,.04]),H,np.array([.005,-.03]),
                                C,np.array([3.+k,.1,.23]),Lr))
        for t in range(1,len(stages)+1):
            with self.subTest(t=t):
                expected = batch_costs(x0,stages[:t])
                result = search(x0,iter(stages[:t]),t,0.,"off")
                np.testing.assert_allclose([result.prefix_cost,result.cost],expected,rtol=2e-7,atol=2e-9)

    def test_nearly_singular_terminal_query_keeps_the_orthogonal_residual(self):
        # Both very large rows observe the same coordinate. Their opposite
        # targets leave an unavoidable cost of one, attained at u=0.
        x0 = np.zeros(1)
        stage = Stage(np.eye(1),np.eye(1),x0,np.zeros((1,1)),x0,
                      np.full((2,1),1e8),np.array([1.,-1.]),np.eye(1))
        first = search(x0,[stage],1,0.,"off")
        batch_free,batch_arrival = batch_costs(x0,[stage])
        self.assertAlmostEqual(batch_free,0.)
        self.assertAlmostEqual(batch_arrival,1.)
        self.assertAlmostEqual(first.cost,batch_arrival,delta=2e-7)
        # Squaring the large projection can lose the identity term in the
        # unobserved direction and obscure a subsequent genuine improvement.
        later = constant_stage(0.,np.sqrt(2*.9995))
        result = search(x0,[stage,later],1,0.,"prefix")
        self.assertEqual(result.horizon,2)
        self.assertAlmostEqual(result.cost,.9995)

    def test_zero_price_prefix_stops_without_requesting_the_next_stage(self):
        # Each step costs 1 whatever the controls. The terminal cost is 1.5.
        # With min_horizon=2 it takes four steps for the running cost to exceed 3.5.
        s = constant_stage(np.sqrt(2.), np.sqrt(3.))
        seen = []

        def guarded():
            for t in range(1,5):
                seen.append(t)
                yield s
            self.fail("Requested a stage after the suffix was excluded")

        result = search(np.zeros(1),guarded(),2,0.,"prefix")
        self.assertEqual((seen,result.horizon,result.scanned), ([1,2,3,4],2,4))
        np.testing.assert_allclose([result.cost,result.prefix_cost,result.future_lower_bound],
                                   [3.5,4.,4.],atol=1e-12)
        time_only = search(np.zeros(1),iter([s]*7),2,0.,"time")
        self.assertEqual((time_only.horizon,time_only.scanned), (2,7))

    def test_tie_policy_distinguishes_later_strict_improvement(self):
        # The second candidate is better by less than the conservative stopping
        # guard. It is still a real improvement when choosing the incumbent.
        smaller = 1.-2.**-38
        model = [constant_stage(0.,v) for v in (.1,1.,smaller,smaller,2.)]
        for mode in ("off","time","prefix"):
            with self.subTest(mode=mode):
                result = search(np.zeros(1),iter(model),2,0.,mode)
                self.assertEqual((result.horizon,result.scanned), (3,5))
                self.assertEqual(result.cost, .5*smaller**2)
        zero = constant_stage(0.,0.)
        result = search(np.zeros(1),iter([zero]*4),2,0.,"prefix")
        self.assertEqual((result.horizon,result.scanned,result.cost), (2,4,0.))

    def test_single_admissible_endpoint_and_empty_domain(self):
        model=[constant_stage(0.,2.)]*3
        terminal = search(np.zeros(1),iter(model),3,.25,"prefix")
        self.assertEqual((terminal.horizon,terminal.scanned,terminal.cost), (3,3,2.75))
        with self.assertRaises(ValueError):
            search(np.zeros(1),iter(model),4,0.,"off")
        with self.assertRaises(ValueError):
            search(np.zeros(1),iter(()),1,0.,"off")


if __name__ == "__main__":
    unittest.main()
