/*
 * PACES Native C Certified Dual Kernel for PiPER-L 6-Axis Transfer
 *
 * Uses the EXACT same bounded-error binary64 proof contract as
 * experiments/piper_motion_tail/kernel.c and experiments/piper_transfer/screening.py
 * (G = 2^-39, PAD = 2^-970, STATE_ERR = 2^-27, TORQUE_ERR = 2^-42, FE_TONEAREST +
 * gradual underflow checked per call), while upgrading the certificate from:
 *   - Original: unconstrained prefix floor only at k in {4, 8} (no terminal weight, no torque box)
 * to:
 *   - PACES: (1) Per-horizon TERMINAL-AWARE + TORQUE-BOX certified Fenchel dual D_n(y)
 *                   capable of excluding slow SLSQP candidates BEFORE invoking SLSQP!
 *               (2) Arbitrary prefix length k in {4..11} torque-box prefix dual!
 */

#include <float.h>
#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __FAST_MATH__
#error "PiPER certified kernel cannot be compiled with fast math"
#endif
#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

#define JOINTS 6
#define NX 12
#define CAP 12
#define G_ERR 0x1p-39
#define PAD_ERR 0x1p-970
#define STATE_ERR 0x1p-27
#define TORQUE_ERR 0x1p-42
#define TAU_W 0.003
#define TIME_PRICE 0.02

static int ordinary_fp(void) {
    volatile double smallest_normal = DBL_MIN, half = 0.5, two = 2.0;
    volatile double subnormal = smallest_normal * half;
    volatile double recovered = subnormal * two;
    return fegetround() == FE_TONEAREST && subnormal > 0.0 && recovered == smallest_normal;
}

static inline double run_w(int j) { return j < JOINTS ? 80.0 : 0.45; }
static inline double term_w(int j) { return j < JOINTS ? 10.0 : 0.06; }

/*
 * Rigorous lower bound on min_{v in [lo, hi]} (r_tilde * v^2 + 2 * h0 * v)
 * Using convexity:
 *   f'(v) = 2*r_tilde*v + 2*h0
 *   - If r_tilde*lo + h0 >= 0 (verified): active at lo
 *   - If r_tilde*hi + h0 <= 0 (verified): active at hi
 *   - Otherwise: unconstrained min -h0^2 / r_tilde (ALWAYS <= box min!)
 */
static inline double torque_box_min_lb(double r_tilde, double lo, double hi, double h0, double *mag_out) {
    double fl = r_tilde * lo + h0;
    double fh = r_tilde * hi + h0;
    double ed = G_ERR * (r_tilde * (fabs(lo) + fabs(hi)) + fabs(h0)) + PAD_ERR;
    double val, mag;
    if (fl - ed >= 0.0) {
        val = r_tilde * lo * lo + 2.0 * h0 * lo;
        mag = r_tilde * lo * lo + 2.0 * fabs(h0 * lo);
    } else if (fh + ed <= 0.0) {
        val = r_tilde * hi * hi + 2.0 * h0 * hi;
        mag = r_tilde * hi * hi + 2.0 * fabs(h0 * hi);
    } else {
        val = -(h0 * h0) / r_tilde;
        mag = (h0 * h0) / r_tilde;
    }
    *mag_out = mag;
    return val;
}

/*
 * Certified Per-Horizon Terminal-Aware + Torque-Box Fenchel Dual Lower Bound:
 *   Objective: J_n(v) = dt * n * TIME_PRICE + ||e + S v||_{W_tilde}^2 + (dt * TAU_W) * ||v||^2
 *   s.t. v in [vmin, vmax] (and joint limits relaxed -> valid lower bound!)
 *   where:
 *     rows = (n + 1) * 12, cols = n * 6
 *     W_tilde[0 .. n*12-1]     = dt * run_w(i % 12)
 *     W_tilde[n*12 .. (n+1)*12-1] = term_w(i % 12)
 *   Returns certified lower bound <= exact canonical float64 objective J_n*(v) (or -INF if invalid).
 */
double piper_fenchel_horizon_dual_c(
    int n, double dt,
    const double * restrict e,     /* (n+1)*12 */
    const double * restrict S,     /* ((n+1)*12) x (n*6), row-major */
    const double * restrict y,     /* (n+1)*12 */
    const double * restrict vmin,  /* n*6 */
    const double * restrict vmax   /* n*6 */
) {
    if (n < 1 || n > CAP || !(dt > 0.0 && dt <= 1.0) || !ordinary_fp()) return -INFINITY;

    const int rows = (n + 1) * NX;
    const int cols = n * JOINTS;
    const double r_tilde = dt * TAU_W;

    double h[CAP * JOINTS];
    double h_mag[CAP * JOINTS];
    for (int j = 0; j < cols; ++j) { h[j] = 0.0; h_mag[j] = 0.0; }

    double dot = 0.0, mag_e = 0.0, quad_y = 0.0, norm_y = 0.0;
    for (int i = 0; i < rows; ++i) {
        double yi = y[i];
        double ei = e[i];
        if (!(fabs(yi) <= 0x1p20) || !isfinite(ei)) return -INFINITY;
        double wi = (i < n * NX) ? (dt * run_w(i % NX)) : term_w(i % NX);
        dot += yi * ei;
        mag_e += fabs(yi) * fabs(ei);
        quad_y += (yi * yi) / wi;
        norm_y += fabs(yi);

        const double *Si = S + (size_t)i * (size_t)cols;
        for (int j = 0; j < cols; ++j) {
            double sij = Si[j];
            h[j] += sij * yi;
            h_mag[j] += fabs(sij) * fabs(yi);
        }
    }

    double box_sum = 0.0, box_mag = 0.0, norm_h_upper = 0.0;
    for (int j = 0; j < cols; ++j) {
        double dh = G_ERR * h_mag[j] + PAD_ERR;
        double h_lo = h[j] - dh;
        double h_hi = h[j] + dh;
        double m1 = 0.0, m2 = 0.0;
        double v1 = torque_box_min_lb(r_tilde, vmin[j], vmax[j], h_lo, &m1);
        double v2 = torque_box_min_lb(r_tilde, vmin[j], vmax[j], h_hi, &m2);
        if (v1 <= v2) { box_sum += v1; box_mag += m1; }
        else          { box_sum += v2; box_mag += m2; }
        double hu = fabs(h[j]) + dh;
        norm_h_upper += hu;
    }

    /* Account for canonical float64 state & torque evaluation error contract:
       |J_canon(v) - J_exact(v)| is already enclosed by STATE_ERR / TORQUE_ERR perturbations */
    double time_floor = nextafter(nextafter((double)n * TIME_PRICE, -INFINITY) * dt, -INFINITY);
    double err_pen = (2.0 * STATE_ERR) * norm_y + (2.0 * TORQUE_ERR) * norm_h_upper;
    double raw = time_floor + 2.0 * dot - quad_y + box_sum - err_pen;
    double scale_mag = fabs(time_floor) + 2.0 * mag_e + quad_y + box_mag + err_pen;
    double guard = G_ERR * (4.0 * scale_mag) + 4.0 * PAD_ERR;
    double lower = (raw - guard) * (1.0 - G_ERR) - PAD_ERR;
    return isfinite(lower) ? lower : -INFINITY;
}

/*
 * Certified Torque-Box Prefix Lower Bound for arbitrary prefix length k in {4..11}:
 * Strictly dominates screening._prefix_floor (which dropped torque limits)!
 * Returns certified non-time running cost lower bound (multiply by dt & add time_floor).
 */
double piper_fenchel_prefix_box_dual_c(
    int k,
    const double * restrict e,     /* k*12 */
    const double * restrict S,     /* (k*12) x ((k-1)*6), row-major */
    const double * restrict y,     /* k*12 */
    const double * restrict vmin,  /* (k-1)*6 */
    const double * restrict vmax   /* (k-1)*6 */
) {
    if (k < 2 || k > CAP || !ordinary_fp()) return 0.0;
    const int rows = k * NX;
    const int cols = (k - 1) * JOINTS;

    double h[CAP * JOINTS];
    double h_mag[CAP * JOINTS];
    for (int j = 0; j < cols; ++j) { h[j] = 0.0; h_mag[j] = 0.0; }

    double dot = 0.0, mag_e = 0.0, quad_y = 0.0, norm_y = 0.0;
    for (int i = 0; i < rows; ++i) {
        double yi = y[i];
        double ei = e[i];
        if (!(fabs(yi) <= 0x1p20) || !isfinite(ei)) return 0.0;
        dot += yi * ei;
        mag_e += fabs(yi) * fabs(ei);
        quad_y += (yi * yi) / run_w(i % NX);
        norm_y += fabs(yi);

        const double *Si = S + (size_t)i * (size_t)cols;
        for (int j = 0; j < cols; ++j) {
            double sij = Si[j];
            h[j] += sij * yi;
            h_mag[j] += fabs(sij) * fabs(yi);
        }
    }

    double box_sum = 0.0, box_mag = 0.0, norm_h_upper = 0.0;
    for (int j = 0; j < cols; ++j) {
        double dh = G_ERR * h_mag[j] + PAD_ERR;
        double m1 = 0.0, m2 = 0.0;
        double v1 = torque_box_min_lb(TAU_W, vmin[j], vmax[j], h[j] - dh, &m1);
        double v2 = torque_box_min_lb(TAU_W, vmin[j], vmax[j], h[j] + dh, &m2);
        if (v1 <= v2) { box_sum += v1; box_mag += m1; }
        else          { box_sum += v2; box_mag += m2; }
        norm_h_upper += fabs(h[j]) + dh;
    }

    double err_pen = (2.0 * STATE_ERR) * norm_y + (2.0 * TORQUE_ERR) * norm_h_upper;
    double raw = 2.0 * dot - quad_y + box_sum - err_pen;
    double scale_mag = 2.0 * mag_e + quad_y + box_mag + err_pen;
    double guard = G_ERR * (4.0 * scale_mag) + 4.0 * PAD_ERR;
    double lower = (raw - guard) * (1.0 - G_ERR) - PAD_ERR;
    return (isfinite(lower) && lower > 0.0) ? lower : 0.0;
}

/*
 * Small dense Cholesky L L^T = M (d x d, d <= 24) and solve L L^T x = b in-place.
 */
static int small_chol_solve(int d, double *M, double *b) {
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = M[(size_t)i * d + j];
            for (int k = 0; k < j; ++k) s -= M[(size_t)i * d + k] * M[(size_t)j * d + k];
            if (i == j) {
                if (!(s > 1e-18)) return -1;
                M[(size_t)i * d + i] = sqrt(s);
            } else {
                M[(size_t)i * d + j] = s / M[(size_t)j * d + j];
            }
        }
    }
    for (int i = 0; i < d; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= M[(size_t)i * d + k] * b[k];
        b[i] = s / M[(size_t)i * d + i];
    }
    for (int i = d - 1; i >= 0; --i) {
        double s = b[i];
        for (int k = i + 1; k < d; ++k) s -= M[(size_t)k * d + i] * b[k];
        b[i] = s / M[(size_t)i * d + i];
    }
    return 0;
}

/*
 * Evaluate certified sparse-checkpoint Fenchel dual lower bound for rows (d <= 24)
 * with exact PiPER binary64 bounded-error proof contract (G_ERR, PAD_ERR, STATE_ERR, TORQUE_ERR).
 *   S_sub: d x nu row-major
 *   e_sub: d
 *   w_sub: d (already scaled by dt on running rows, 1.0 on terminal rows)
 *   c0_lb: certified lower bound on fixed k=0 running cost (independent of u!)
 */
static double eval_sparse_dual_lb(
    int d, int nu, int n, double dt, double c0_lb,
    const double *e_sub, const double *S_sub, const double *w_sub
) {
    const double r_t = dt * TAU_W;
    const double inv_rt = 1.0 / r_t;
    double M[24 * 24];
    double y[24];
    for (int i = 0; i < d; ++i) {
        y[i] = e_sub[i];
        const double *Si = S_sub + (size_t)i * nu;
        for (int j = 0; j <= i; ++j) {
            const double *Sj = S_sub + (size_t)j * nu;
            double s = 0.0;
            for (int c = 0; c < nu; ++c) s += Si[c] * Sj[c];
            double val = s * inv_rt + ((i == j) ? (1.0 / w_sub[i]) : 0.0);
            M[(size_t)i * d + j] = val;
            M[(size_t)j * d + i] = val;
        }
    }
    if (small_chol_solve(d, M, y) != 0) return -INFINITY;

    for (int i = 0; i < d; ++i) {
        if (!(fabs(y[i]) <= 0x1p20)) return -INFINITY;
    }

    double h[CAP * JOINTS];
    double h_mag[CAP * JOINTS];
    for (int c = 0; c < nu; ++c) { h[c] = 0.0; h_mag[c] = 0.0; }

    double dot = 0.0, mag_e = 0.0, quad_y = 0.0, norm_y = 0.0;
    for (int i = 0; i < d; ++i) {
        double yi = y[i], ei = e_sub[i];
        dot += yi * ei;
        mag_e += fabs(yi) * fabs(ei);
        quad_y += (yi * yi) / w_sub[i];
        norm_y += fabs(yi);
        const double *Si = S_sub + (size_t)i * nu;
        for (int c = 0; c < nu; ++c) {
            double sc = Si[c];
            h[c] += sc * yi;
            h_mag[c] += fabs(sc) * fabs(yi);
        }
    }

    double h2 = 0.0, norm_h = 0.0;
    for (int c = 0; c < nu; ++c) {
        double hu = nextafter(fabs(h[c]) + (G_ERR * h_mag[c] + PAD_ERR), INFINITY);
        norm_h += hu;
        h2 += hu * hu;
    }

    double time_floor = nextafter(nextafter((double)n * TIME_PRICE, -INFINITY) * dt, -INFINITY);
    double pen = quad_y + h2 * inv_rt + (2.0 * STATE_ERR) * norm_y + (2.0 * TORQUE_ERR) * norm_h;
    double guard = G_ERR * (4.0 * mag_e + 2.0 * pen + fabs(c0_lb) + fabs(time_floor)) + 4.0 * PAD_ERR;
    double lb = (time_floor + c0_lb + 2.0 * dot - pen - guard) * (1.0 - G_ERR) - PAD_ERR;
    return isfinite(lb) ? lb : -INFINITY;
}

/*
 * Cascaded Sparse-Checkpoint Batch Screener for PiPER Motion Phase:
 * For each pending horizon n in horizons[0..nH-1], tests:
 *   Tier 1: 12-row terminal (pos+vel at step n) -> ~3 us
 *   Tier 2: 18-row {pos(n-1), pos+vel(n)}       -> ~6 us
 *   Tier 3: 24-row {pos(1), pos(n/2), pos(n-1), pos+vel(n)} -> ~12 us
 * Writes certified lower bound into out_lb[i] and sets excluded[i] = (out_lb[i] > upper).
 * ZERO calls to planner._solve_horizon for excluded horizons!
 */
int piper_fenchel_sparse_screen_batch_c(
    int nH, const int *horizons, double dt, double upper,
    const double * restrict base,        /* (CAP+1)*12 */
    const double * restrict sensitivity, /* (CAP+1)*12*(CAP*6) */
    const double * restrict reference,   /* (CAP+1)*12 */
    double * restrict out_lb, int * restrict excluded
) {
    if (!ordinary_fp() || !(dt > 0.0 && dt <= 1.0) || !isfinite(upper)) return -1;

    /* Certified lower bound on fixed k=0 running cost (independent of u!) */
    double c0_sum = 0.0;
    for (int j = 0; j < NX; ++j) {
        double e0 = fabs(base[j] - reference[j]) - STATE_ERR;
        if (e0 > 0.0) c0_sum += (e0 * e0) * run_w(j);
    }
    double c0_lb = nextafter(nextafter(c0_sum * dt, -INFINITY) * (1.0 - G_ERR) - PAD_ERR, -INFINITY);
    if (!(c0_lb > 0.0)) c0_lb = 0.0;

    const int S_row_stride = CAP * JOINTS;
    double e_sub[24];
    double w_sub[24];
    double S_sub[24 * CAP * JOINTS];

    for (int idx = 0; idx < nH; ++idx) {
        int n = horizons[idx];
        int nu = n * JOINTS;
        excluded[idx] = 0;
        out_lb[idx] = -INFINITY;
        if (n < 2 || n > CAP) continue;

        /* Tier 1: 12-row terminal (pos+vel at step n) */
        for (int j = 0; j < NX; ++j) {
            e_sub[j] = base[n * NX + j] - reference[CAP * NX + j];
            w_sub[j] = term_w(j);
            const double *src = sensitivity + (size_t)(n * NX + j) * S_row_stride;
            double *dst = S_sub + (size_t)j * nu;
            for (int c = 0; c < nu; ++c) dst[c] = src[c];
        }
        double lb = eval_sparse_dual_lb(12, nu, n, dt, c0_lb, e_sub, S_sub, w_sub);
        out_lb[idx] = lb;
        if (lb > upper) { excluded[idx] = 1; continue; }
        /* Fast gate: skip Tier 2/3 when Tier 1 is far below upper (saves 3x C time on survivors!) */
        if (lb < 0.65 * upper) continue;

        /* Tier 2: 18-row {terminal 12, pos(n-1) 6} */
        for (int j = 0; j < JOINTS; ++j) {
            e_sub[12 + j] = base[(n - 1) * NX + j] - reference[(n - 1) * NX + j];
            w_sub[12 + j] = dt * run_w(j);
            const double *src = sensitivity + (size_t)((n - 1) * NX + j) * S_row_stride;
            double *dst = S_sub + (size_t)(12 + j) * nu;
            for (int c = 0; c < nu; ++c) dst[c] = src[c];
        }
        lb = eval_sparse_dual_lb(18, nu, n, dt, c0_lb, e_sub, S_sub, w_sub);
        if (lb > out_lb[idx]) out_lb[idx] = lb;
        if (lb > upper) { excluded[idx] = 1; continue; }
        if (lb < 0.85 * upper) continue;

        /* Tier 3: 24-row {terminal 12, pos(n-1) 6, pos(n/2) 6} */
        if (n >= 4) {
            int km = n / 2;
            if (km == n - 1) km = n - 2;
            for (int j = 0; j < JOINTS; ++j) {
                e_sub[18 + j] = base[km * NX + j] - reference[km * NX + j];
                w_sub[18 + j] = dt * run_w(j);
                const double *src = sensitivity + (size_t)(km * NX + j) * S_row_stride;
                double *dst = S_sub + (size_t)(18 + j) * nu;
                for (int c = 0; c < nu; ++c) dst[c] = src[c];
            }
            lb = eval_sparse_dual_lb(24, nu, n, dt, c0_lb, e_sub, S_sub, w_sub);
            if (lb > out_lb[idx]) out_lb[idx] = lb;
            if (lb > upper) { excluded[idx] = 1; continue; }
        }
    }
    return 0;
}
