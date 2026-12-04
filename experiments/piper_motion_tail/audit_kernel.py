"""Independent exact-arithmetic checks of the native PiPER lower and upper bounds."""
import argparse
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def rational(x):
    return Fraction.from_float(float(x))


def weight(i, terminal=False):
    return rational((10.0 if i % 12 < 6 else 0.06) if terminal else
                    (80.0 if i % 12 < 6 else 0.45))


def lower_oracle(e, s, y):
    """Exact perturbed dual value from the represented coefficients and proposed y."""
    yq = [rational(v) for v in y]
    h = [sum(rational(coef)*value for coef,value in zip(col,yq)) for col in s.T]
    dual = sum(2*rational(err)*value - value*value/weight(i) for i,(err,value) in enumerate(zip(e,yq)))
    dual -= sum(x*x for x in h)/rational(0.003)
    dual -= 2*Fraction(1,2**27)*sum(abs(x) for x in yq) + 2*Fraction(1,2**42)*sum(abs(x) for x in h)
    return max(dual, Fraction(0))


def exact_witness_cost(b, s, ref, bias, cmd, dt):
    """Accumulate the original upper witness cost and positions in rational arithmetic."""
    n = len(cmd)
    u = [rational(c)-rational(bias[j]) for row in cmd for j,c in enumerate(row)]
    running = n*rational(0.02) + rational(0.003)*sum(x*x for x in u)
    terminal = Fraction(0)
    positions = []
    for t in range(n+1):
        target = ref[t if t<n else -1]
        for j in range(12):
            x = rational(b[t,j])+sum(rational(a)*v for a,v in zip(s[t,j],u))
            if t and j < 6:
                positions.append((j,x))
            value = weight(j, terminal=t==n)*(x-rational(target[j]))**2
            if t==n:
                terminal += value
            else:
                running += value
    return rational(dt)*running+terminal, positions


def check(kernel):
    rng = np.random.default_rng(87203)
    lower_count = positive = upper_count = boundary_count = 0
    for k in (4,8):
        rows, cols = 12*k, 6*(k-1)
        for scale in (0., 2.0**-40, 0.03125, 7.9):
            # Almost cancelling columns, including near the supported coefficient boundary.
            y = rng.uniform(0.3,1.0,rows)
            y[1::2] = -y[::2]
            q = rng.uniform(-1,1,(rows,cols))*scale
            q[1::2] = np.nextafter(q[::2], np.inf)
            e = np.asarray([float(rational(v)/weight(i)) for i,v in enumerate(y)])
            for s in (np.asfortranarray(q), q[:,::-1]):
                floor = kernel.prefix(k,e,s,y)
                if not (0.0 <= floor and rational(floor) <= lower_oracle(e,s,y)):
                    raise AssertionError("Native floor exceeds exact perturbed dual")
                positive += int(floor>0.)
                lower_count += 1
        tiny = np.full(rows,np.nextafter(0.,1.))
        s = np.zeros((rows,cols))
        if kernel.prefix(k,tiny,s,tiny) != 0:
            raise AssertionError("Subnormal witness must give zero evidence here")
        boundary_count += 1
        for v in (np.nan,np.inf,np.nextafter(2.0**20,np.inf)):
            bad = np.zeros(rows); bad[0] = v
            if kernel.prefix(k,np.ones(rows),s,bad) != 0:
                raise AssertionError("Unusable proposal produced a positive bound")
            boundary_count += 1
    for n in (4,8,12):
        b = rng.uniform(-0.2,0.2,(13,12))
        s = np.asfortranarray(rng.uniform(-0.2,0.2,(13,12,72)))
        ref = rng.uniform(-0.2,0.2,(13,12))[::-1]
        bias = rng.uniform(-0.5,0.5,6)
        cmd = (bias + rng.uniform(-0.2,0.2,(n,6)))[::-1]
        joint = np.tile([-4.,4.],(6,1))
        torque = np.tile([-2.,2.],(6,1))
        dt = 0.02
        score, coords = exact_witness_cost(b,s,ref,bias,cmd,dt)
        incumbent = float(score)
        bound = kernel.upper(n,dt,incumbent,cmd,b,s,ref,bias,joint,torque)
        if not (all(rational(joint[j,0]) <= x <= rational(joint[j,1]) for j,x in coords)
                and np.isfinite(bound) and rational(bound) >= score and bound >= incumbent):
            raise AssertionError("Exact feasible witness cost not enclosed")
        upper_count += 1
        edge = max(x for j,x in coords if j==0)
        tight = joint.copy(); tight[0,1] = np.nextafter(float(edge),-np.inf)
        if not np.isposinf(kernel.upper(n,dt,incumbent,cmd,b,s,ref,bias,tight,torque)):
            raise AssertionError("Queue crosses joint bound")
        bad = cmd.copy(); bad[0,0]=np.nextafter(torque[0,1],np.inf)
        if not np.isposinf(kernel.upper(n,dt,incumbent,bad,b,s,ref,bias,joint,torque)):
            raise AssertionError("One-ULP motor violation was accepted")
        boundary_count += 2
        for period, score_to_check in ((np.nan,incumbent), (-dt,incumbent), (dt,np.nan)):
            if not np.isposinf(kernel.upper(n,period,score_to_check,cmd,b,s,ref,bias,joint,torque)):
                raise AssertionError("Invalid cost metadata produced finite evidence")
            boundary_count += 1
        if not kernel.supported(b,s,ref,bias,torque,dt):
            raise AssertionError("Valid strided numerical domain was rejected")
        for outlier in (np.nextafter(8.0,np.inf), np.nan, -np.inf):
            altered = np.asfortranarray(s.copy())
            altered[12,11,-1] = outlier
            if kernel.supported(b,altered,ref,bias,torque,dt):
                raise AssertionError("Last noncontiguous map coefficient escaped domain check")
            boundary_count += 1
    return dict(positive_nontrivial_lower_checks=positive, exact_lower_checks=lower_count,
                exact_feasible_upper_checks=upper_count, fallback_checks=boundary_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension",type=Path,help="Optional path to an existing _kernel extension")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.extension:
        spec = spec_from_file_location("_kernel",args.extension.resolve())
        kernel = module_from_spec(spec)
        spec.loader.exec_module(kernel)
    else:
        from . import second
        second.require_native()
        kernel = second._load()[0]
    report = dict(**check(kernel), binary_sha256=sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
                  oracle_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    result = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result+"\n")
    print(result)


if __name__=="__main__":
    main()
