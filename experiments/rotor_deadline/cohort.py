"""Previously unused motor-limited hover observations and prespecified execution orders."""
from dataclasses import replace
import numpy as np
from experiments.adaptive_reach.planner import model_key
from experiments.multistep_reach import flight
from experiments.persson_ldl.problem import Input

METHODS = ("full", "window", "ordering", "fast")
PRICES = (.05, .20)
STARTS = 24
STATE_NAMESPACE = (20261111, 9173)
REPEAT_NAMESPACE = (20261111, 9174)


def inputs():
    base = flight.cases()[0]
    out = []
    for start in range(STARTS):
        gen = np.random.default_rng(np.random.SeedSequence([*STATE_NAMESPACE,start]))
        state = np.zeros(12)
        state[:2] = gen.choice([-1.,1.],2)*gen.uniform(1.1,2.2,2)
        state[2] = gen.uniform(1.1,2.2)
        state[3:6] = gen.uniform(-.3,.3,3)
        state[6:8] = gen.uniform(-.12,.12,2)
        state[8] = gen.uniform(-.12,.12)
        for price in PRICES:
            label = f"deadline-{start:02d}-w{price:g}"
            case = replace(base,name=label,x0=state.copy(),price=price)
            out.append(Input("rotor",label,"demanding",case,model_key(case)))
    return out


def schedule(repeat=False):
    out = []
    if repeat:
        gen = np.random.default_rng(np.random.SeedSequence(REPEAT_NAMESPACE))
        forward = []
        for rank, start in enumerate(gen.permutation(STARTS)):
            for price in ((0,1) if rank%2==0 else (1,0)):
                i = 2*int(start)+price
                arms = ("window","fast") if (rank+price)%2==0 else ("fast","window")
                forward.extend((i,m) for m in arms)
        for n, jobs in enumerate((forward, list(reversed(forward))),1):
            out.extend((i,m,n) for i,m in jobs)
    else:
        for block in range(2):
            forward = []
            for i in range(2*STARTS):
                offset = (i+block)%len(METHODS)
                arms = METHODS[offset:]+METHODS[:offset]
                if (i//len(METHODS)+block)%2:
                    arms = arms[::-1]
                forward.extend((i,m) for m in arms)
            out.extend((i,m,2*block+1) for i,m in forward)
            out.extend((i,m,2*block+2) for i,m in reversed(forward))
    return out
