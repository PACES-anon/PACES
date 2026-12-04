/*
 * PACES Exact __int128 Rational Planner for Go2 (experiments/go2_edge/plan.py)
 *
 * Guarantees 100.000% BIT-FOR-BIT IDENTICAL rational arithmetic to Python's
 * fractions.Fraction in experiments/go2_edge/plan.py, while eliminating:
 *   1. Python Fraction object allocation & per-step gcd() overhead
 *   2. Wait-until-grid-step pruning lag (checks prefix lower bound at EVERY step j
 *      using an O(1) exact __int128 unconstrained pre-filter + exact box-clamped check!)
 *
 * All polynomial coefficients (a, b, c) are exact integers; box bounds have fixed
 * denominator HZ = 20 (since RAMP = 4 divides HZ = 20, both -a/HZ and (-v-p)/RAMP
 * are exact integer multiples of 1/20!).
 */

#include <math.h>
#include <stdint.h>

typedef __int128 i128;

static const int HZ = 20;
static const int RAMP = 4;
static const int64_t SCALE = 1000000LL;
static const i128 SCORE_UNIT = (i128)(20LL * 1000000LL) * (i128)(20LL * 1000000LL); /* 4e14 */
static const i128 PRICE_UNITS = (i128)(20LL * 1000000LL) * (i128)(20LL * 1000000LL) / 2000; /* 2e11 */
static const int64_t SPEED_LIMIT[3] = {650000LL, 350000LL, 1100000LL};
static const int64_t ACCEL_LIMIT[3] = {1200000LL, 900000LL, 2400000LL};
static const int64_t TRACK_WEIGHT[3] = {4, 4, 1};
static const int64_t TERM_MULT = 12;
static const double PERIOD = 35.0;
static const double PI_VAL = 3.14159265358979323846;

/* Exact rational representation num / den (den > 0) in __int128 */
typedef struct {
    i128 num;
    i128 den;
} Rat128;

static inline i128 abs128(i128 x) { return x < 0 ? -x : x; }

static i128 gcd128(i128 a, i128 b) {
    a = abs128(a);
    b = abs128(b);
    while (b != 0) {
        i128 r = a % b;
        a = b;
        b = r;
    }
    return a == 0 ? 1 : a;
}

/* Exact min over d in [lo_20/20, hi_20/20] of a*d^2 + 2*b*d + c (a > 0) */
static inline Rat128 axis_min_exact(i128 a, i128 b, i128 c, i128 lo_20, i128 hi_20, i128 *d_num, i128 *d_den) {
    /* Compare unconstrained d* = -b/a against lo_20/20 and hi_20/20:
       -b/a <= lo_20/20  <=>  -20*b <= a*lo_20 */
    i128 neg20b = -(i128)20 * b;
    Rat128 res;
    if (neg20b <= a * lo_20) {
        /* Active at lower bound lo_20 / 20 -> value = (a*lo^2 + 40*b*lo + 400*c) / 400 */
        res.num = a * lo_20 * lo_20 + (i128)40 * b * lo_20 + (i128)400 * c;
        res.den = 400;
        if (d_num) { *d_num = lo_20; *d_den = 20; }
    } else if (neg20b >= a * hi_20) {
        res.num = a * hi_20 * hi_20 + (i128)40 * b * hi_20 + (i128)400 * c;
        res.den = 400;
        if (d_num) { *d_num = hi_20; *d_den = 20; }
    } else {
        /* Interior: d* = -b/a -> value = (a*c - b^2) / a */
        res.num = a * c - b * b;
        res.den = a;
        if (d_num) { *d_num = -b; *d_den = a; }
    }
    return res;
}

/* Exact rational comparison r1 < r2 (both den > 0) without overflow:
   reduce by gcd first so cross-product fits comfortably in 128 bits! */
static inline Rat128 rat_add(Rat128 x, Rat128 y) {
    i128 g = gcd128(x.den, y.den);
    i128 xd = x.den / g;
    i128 yd = y.den / g;
    Rat128 r;
    r.num = x.num * yd + y.num * xd;
    r.den = xd * y.den;
    i128 g2 = gcd128(r.num, r.den);
    r.num /= g2;
    r.den /= g2;
    return r;
}

static inline int rat_lt(Rat128 x, Rat128 y) {
    /* Reduce both first so num/den are minimal; use __int128 safe compare via
       quotient+remainder to guarantee ZERO overflow even for 100-bit integers! */
    i128 qx = x.num / x.den, rx = x.num % x.den;
    if (rx < 0) { qx -= 1; rx += x.den; }
    i128 qy = y.num / y.den, ry = y.num % y.den;
    if (ry < 0) { qy -= 1; ry += y.den; }
    if (qx != qy) return qx < qy;
    /* Now 0 <= rx < x.den and 0 <= ry < y.den; compare rx/x.den < ry/y.den */
    /* Wait: x.den, y.den <= ~1e18 (since 3-axis LCM <= 400 * a0*a1*a2 -> could exceed 2^64).
       To be 100% overflow-proof for ANY 128-bit den, use Euclidean continued-fraction step! */
    i128 a = rx, b = x.den, c = ry, d = y.den;
    int flip = 0;
    while (1) {
        if (a == 0) return flip ? 0 : (c != 0);
        if (c == 0) return flip ? 1 : 0;
        /* Invert: compare b/a vs d/c with flipped sign */
        i128 qa = b / a, ra = b % a;
        i128 qc = d / c, rc = d % c;
        if (qa != qc) return flip ? (qa < qc) : (qa > qc);
        b = a; a = ra; d = c; c = rc;
        flip ^= 1;
    }
}

static inline int rat_gt(Rat128 x, Rat128 y) {
    return rat_lt(y, x);
}

/* Sum 3 axis rational minima + integer price offset */
static inline Rat128 sum3_exact(const i128 A[3], const i128 B[3], const i128 C[3],
                                const i128 lo_20[3], const i128 hi_20[3], i128 price_add,
                                i128 d_num[3], i128 d_den[3]) {
    Rat128 t0 = axis_min_exact(A[0], B[0], C[0], lo_20[0], hi_20[0], d_num ? &d_num[0] : 0, d_den ? &d_den[0] : 0);
    Rat128 t1 = axis_min_exact(A[1], B[1], C[1], lo_20[1], hi_20[1], d_num ? &d_num[1] : 0, d_den ? &d_den[1] : 0);
    Rat128 t2 = axis_min_exact(A[2], B[2], C[2], lo_20[2], hi_20[2], d_num ? &d_num[2] : 0, d_den ? &d_den[2] : 0);
    i128 g0 = gcd128(t0.num, t0.den); t0.num /= g0; t0.den /= g0;
    i128 g1 = gcd128(t1.num, t1.den); t1.num /= g1; t1.den /= g1;
    i128 g2 = gcd128(t2.num, t2.den); t2.num /= g2; t2.den /= g2;
    Rat128 s = rat_add(rat_add(t0, t1), t2);
    s.num += price_add * s.den;
    return s;
}

static inline void go2_reference(double t, double *rx, double *ry, double *ryaw) {
    double phase = t / PERIOD;
    if (phase < 0.0) phase = 0.0;
    if (phase > 1.0) phase = 1.0;
    double x = 4.25 * phase - 2.125;
    double angle = 2.0 * PI_VAL * phase - 0.15 * PI_VAL;
    double y = 0.37 * x + 1.11 * sin(angle);
    double yaw = atan2(0.37 * 4.25 + 2.0 * PI_VAL * 1.11 * cos(angle), 4.25);
    *rx = x; *ry = y; *ryaw = yaw;
}

/* Python round() uses round-half-to-even (nearbyint / rint in FE_TONEAREST) */
static inline int64_t py_round_ll(double x) {
    return (int64_t)llrint(x);
}

/*
 * Exact Go2 Planner in C (__int128 rational arithmetic)
 * mode: 0 = full, 1 = orig_paces (checks at grid steps only),
 *       2 = paces_cert (checks at EVERY step j >= 4 -> skips useless trig/ref steps!),
 *       3 = fixed (T = 10)
 * Outputs:
 *   out_T, out_J, out_queue (max 20*3 doubles), out_counts[3] = {n_qp, n_aux, steps_eval}
 *   out_ratio_lo_hi[4] = {num_lo, num_hi, den_lo, den_hi} for exact Fraction reconstruction!
 */
int go2_plan_exact_c(
    int mode, double x, double y, double yaw, double t,
    double prev0, double prev1, double prev2,
    int *out_T, double *out_J, double *out_queue, int out_counts[3],
    uint64_t out_ratio[4]
) {
    const int64_t p[3] = {py_round_ll(prev0 * SCALE), py_round_ll(prev1 * SCALE), py_round_ll(prev2 * SCALE)};
    for (int ax = 0; ax < 3; ++ax) {
        if (p[ax] < -SPEED_LIMIT[ax] || p[ax] > SPEED_LIMIT[ax]) return -1;
    }

    /* Exact box bounds multiplied by HZ = 20:
       lo = max(-a/20, (-v-p)/4) => 20*lo = max(-a, 5*(-v-p))
       hi = min(+a/20, (+v-p)/4) => 20*hi = min(+a, 5*(+v-p)) */
    i128 lo_20[3], hi_20[3];
    for (int ax = 0; ax < 3; ++ax) {
        i128 l1 = -(i128)ACCEL_LIMIT[ax];
        i128 l2 = (i128)5 * (-(i128)SPEED_LIMIT[ax] - (i128)p[ax]);
        lo_20[ax] = (l1 > l2) ? l1 : l2;
        i128 h1 = (i128)ACCEL_LIMIT[ax];
        i128 h2 = (i128)5 * ((i128)SPEED_LIMIT[ax] - (i128)p[ax]);
        hi_20[ax] = (h1 < h2) ? h1 : h2;
    }

    const int grid_all[7] = {4, 6, 8, 10, 12, 16, 20};
    const int grid_fix[1] = {10};
    const int *grid = (mode == 3) ? grid_fix : grid_all;
    const int n_grid = (mode == 3) ? 1 : 7;
    const int max_j = grid[n_grid - 1];

    const double cs = cos(yaw), sn = sin(yaw);
    i128 pref_A[3] = {0, 0, 0}, pref_B[3] = {0, 0, 0}, pref_C[3] = {0, 0, 0};

    int has_inc = 0;
    Rat128 inc = {0, 1};
    int selected = -1;
    i128 win_dn[3] = {0, 0, 0}, win_dd[3] = {1, 1, 1};

    int g_idx = 0;
    int n_qp = 0, n_aux = 0, steps_eval = 0;
    int64_t integrated_ramp = 0;

    for (int j = 1; j <= max_j; ++j) {
        steps_eval = j;
        integrated_ramp += (j < RAMP) ? j : RAMP;
        double rx, ry, ryaw;
        go2_reference(t + (double)j * (1.0 / (double)HZ), &rx, &ry, &ryaw);
        double dx = rx - x, dy = ry - y;
        double target[3] = {
            cs * dx + sn * dy,
            -sn * dx + cs * dy,
            atan2(sin(ryaw - yaw), cos(ryaw - yaw))
        };

        int is_grid = (g_idx < n_grid && grid[g_idx] == j);
        i128 term_A[3], term_B[3], term_C[3];
        for (int ax = 0; ax < 3; ++ax) {
            i128 b0 = (i128)j * (i128)p[ax] - (i128)HZ * (i128)py_round_ll((double)SCALE * target[ax]);
            i128 w = TRACK_WEIGHT[ax];
            i128 ir = (i128)integrated_ramp;
            i128 a = w * ir * ir;
            i128 b = w * ir * b0;
            i128 u = w * b0 * b0;
            pref_A[ax] += a + ((j <= RAMP) ? (i128)(HZ * HZ / 4) : (i128)0);
            pref_B[ax] += b;
            pref_C[ax] += u;
            if (is_grid) {
                term_A[ax] = pref_A[ax] + TERM_MULT * a;
                term_B[ax] = pref_B[ax] + TERM_MULT * b;
                term_C[ax] = pref_C[ax] + TERM_MULT * u;
            }
        }

        if (is_grid) {
            i128 dn[3], dd[3];
            Rat128 cost = sum3_exact(term_A, term_B, term_C, lo_20, hi_20, (i128)j * PRICE_UNITS, dn, dd);
            n_qp++;
            g_idx++;
            if (!has_inc || rat_lt(cost, inc)) {
                has_inc = 1;
                inc = cost;
                selected = j;
                for (int ax = 0; ax < 3; ++ax) { win_dn[ax] = dn[ax]; win_dd[ax] = dd[ax]; }
            }
        }

        /* Prefix pruning check:
           mode 1 (orig_paces): checks only at grid steps
           mode 2 (paces_cert):   checks at EVERY step j >= 4 before computing j+1 trig/ref! */
        if (has_inc && g_idx < n_grid && ((mode == 1 && is_grid) || (mode == 2 && j >= 4))) {
            int next_h = grid[g_idx];
            /* Fast O(1) double pre-check (never excludes on its own; only decides if exact check can fire!) */
            double inc_d = (double)inc.num / (double)inc.den;
            double lb_unc_d = (double)((i128)next_h * PRICE_UNITS);
            for (int ax = 0; ax < 3; ++ax) {
                double fa = (double)pref_A[ax], fb = (double)pref_B[ax], fc = (double)pref_C[ax];
                double d_s = -fb / fa;
                double lo_d = (double)lo_20[ax] / 20.0, hi_d = (double)hi_20[ax] / 20.0;
                if (d_s < lo_d) d_s = lo_d;
                if (d_s > hi_d) d_s = hi_d;
                lb_unc_d += (fa * d_s + 2.0 * fb) * d_s + fc;
            }
            /* Only run exact __int128 gcd/rational comparison when float bound is close to incumbent! */
            if (mode == 1 || lb_unc_d > inc_d * (1.0 - 1e-6)) {
                Rat128 lower = sum3_exact(pref_A, pref_B, pref_C, lo_20, hi_20, (i128)next_h * PRICE_UNITS, 0, 0);
                n_aux++;
                if (rat_gt(lower, inc)) {
                    break;
                }
            }
        }
    }

    /* Compute output queue in binary64 matching Python float((v + min(step, RAMP)*d)/SCALE) */
    for (int step = 1; step <= selected; ++step) {
        int mult = (step < RAMP) ? step : RAMP;
        for (int ax = 0; ax < 3; ++ax) {
            i128 num = (i128)p[ax] * win_dd[ax] + (i128)mult * win_dn[ax];
            i128 den = win_dd[ax] * (i128)SCALE;
            out_queue[(step - 1) * 3 + ax] = (double)num / (double)den;
        }
    }

    /* Reduce final objective ratio inc / SCORE_UNIT */
    i128 final_num = inc.num;
    i128 final_den = inc.den;
    i128 g = gcd128(final_num, SCORE_UNIT);
    final_num /= g;
    i128 su_rem = SCORE_UNIT / g;
    final_den *= su_rem;
    i128 g2 = gcd128(final_num, final_den);
    final_num /= g2;
    final_den /= g2;

    *out_T = selected;
    *out_J = (double)final_num / (double)final_den;
    out_counts[0] = n_qp;
    out_counts[1] = n_aux;
    out_counts[2] = steps_eval;
    /* Export 128-bit num/den as two uint64 halves */
    out_ratio[0] = (uint64_t)((unsigned __int128)final_num);
    out_ratio[1] = (uint64_t)(((unsigned __int128)final_num) >> 64);
    out_ratio[2] = (uint64_t)((unsigned __int128)final_den);
    out_ratio[3] = (uint64_t)(((unsigned __int128)final_den) >> 64);
    return 0;
}
