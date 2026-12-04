/* Outward enclosures for a frozen binary64 affine, input-box quadratic model.
 * Every elementary operation is rounded to binary64, then widened one adjacent
 * representable number in each direction. Compilation must disable contraction
 * and fast math. A nonfinite intermediate makes the certificate unusable.
 * This validates the represented model, not the original nonlinear dynamics.
 * Additive experiment: binary64 neighbors replace finite nextafter calls.
 * Point operands use one/two products instead of four duplicate products.
 * Reductions, outward neighbors, zero handling and failure rules retain the
 * frozen reference's expression order and bitwise finite interval endpoints.
 */
#include <float.h>
#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#ifdef __FAST_MATH__
#error "Verified interval arithmetic cannot be compiled with fast math"
#endif
#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

/* Optional finite min/max dispatch. Unequal finite operands have a unique
 * numerical minimum/maximum. Ordered comparisons return that SAME operand
 * without rounding. Ties (including both signed zeros) and nonfinite inputs
 * use the same libc function as the reference, preserving host tie behavior.
 * Every original nested reduction/clamp call remains in its original order.
 */
#ifndef PACES_FINITE_MINMAX
#define PACES_FINITE_MINMAX 0
#endif
#if PACES_FINITE_MINMAX != 0 && PACES_FINITE_MINMAX != 1
#error "PACES_FINITE_MINMAX must be zero or one"
#endif
static double selected_min(double a, double b) {
#if PACES_FINITE_MINMAX
    if (isfinite(a) && isfinite(b)) {
        if (a < b) return a;
        if (b < a) return b;
    }
#endif
    return fmin(a,b);
}
static double selected_max(double a, double b) {
#if PACES_FINITE_MINMAX
    if (isfinite(a) && isfinite(b)) {
        if (a > b) return a;
        if (b > a) return b;
    }
#endif
    return fmax(a,b);
}

typedef struct { double lo, hi; } iv;
static iv bad(void) { iv a = {NAN, NAN}; return a; }
static iv point(double x) { iv a = {x, x}; return isfinite(x) ? a : bad(); }
static int good(iv a) { return isfinite(a.lo) && isfinite(a.hi) && a.lo <= a.hi; }
static int zero(iv a) { return a.lo == 0.0 && a.hi == 0.0; }
/* For an IEEE binary64 encoding, finite positive values have increasing
 * uint64 encodings; finite negative values have decreasing encodings.
 * Consequently one integer step yields exactly nextafter(x, +/-infinity).
 * Both signed zeros are handled explicitly, and +/-max maps to infinity.
 * memcpy avoids aliasing, alignment and effective-type assumptions.
 *
 * This replaces only nextafter's returned value, not an arithmetic operation:
 * every preceding volatile operation, expression order and widening site is
 * unchanged. nextafter's errno/exception-flag side effects are not certificate
 * outputs or inputs to the interval formulas. They are not reproduced.
 * Nonfinite arguments retain libc nextafter semantics. Unsupported binary64
 * layout is rejected before any evaluator can reach this primitive.
 */
static double adjacent(double x, int up) {
    if (!isfinite(x)) return nextafter(x, up ? INFINITY : -INFINITY);
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    if (x == 0.0) {
        bits = up ? UINT64_C(1) : UINT64_C(0x8000000000000001);
    } else if (bits & UINT64_C(0x8000000000000000)) {
        bits = up ? bits-UINT64_C(1) : bits+UINT64_C(1);
    } else {
        bits = up ? bits+UINT64_C(1) : bits-UINT64_C(1);
    }
    double result;
    memcpy(&result, &bits, sizeof result);
    return result;
}
static iv widen(double lo, double hi) {
    iv z = {adjacent(lo, 0), adjacent(hi, 1)};
    return good(z) ? z : bad();
}
static iv add(iv a, iv b) {
    if (!good(a) || !good(b)) return bad();
    if (zero(a)) return b;
    if (zero(b)) return a;
    volatile double lo = a.lo + b.lo, hi = a.hi + b.hi;
    return widen(lo, hi);
}
static iv neg(iv a) { iv z = {-a.hi, -a.lo}; return z; }
static iv sub(iv a, iv b) { return add(a, neg(b)); }
static iv mul(iv a, iv b) {
    if (!good(a) || !good(b)) return bad();
    if (zero(a) || zero(b)) return point(0.0);
    volatile double p0 = a.lo*b.lo, p1 = a.lo*b.hi;
    volatile double p2 = a.hi*b.lo, p3 = a.hi*b.hi;
    if (!isfinite(p0) || !isfinite(p1) || !isfinite(p2) || !isfinite(p3)) return bad();
    return widen(selected_min(selected_min(p0,p1),selected_min(p2,p3)), selected_max(selected_max(p0,p1),selected_max(p2,p3)));
}
/* These are specializations of mul(point(a), point(b)) and
 * mul(point(a), b), respectively. Do not remove widening even for powers of
 * two: the reference widens those operations, and scores must remain equal. */
static iv mul_points(double a, double b) {
    if (!isfinite(a) || !isfinite(b)) return bad();
    if (a == 0.0 || b == 0.0) return point(0.0);
    volatile double p = a*b;
    if (!isfinite(p)) return bad();
    return widen(p,p);
}
static iv mul_point(double a, iv b) {
    if (!isfinite(a) || !good(b)) return bad();
    if (a == 0.0 || zero(b)) return point(0.0);
    volatile double p0 = a*b.lo, p1 = a*b.hi;
    if (!isfinite(p0) || !isfinite(p1)) return bad();
    return widen(selected_min(p0,p1),selected_max(p0,p1));
}
static iv square(iv a) {
    if (!good(a)) return bad();
    if (zero(a)) return point(0.0);
    volatile double p0 = a.lo*a.lo, p1 = a.hi*a.hi;
    if (!isfinite(p0) || !isfinite(p1)) return bad();
    iv z = widen(selected_min(p0,p1), selected_max(p0,p1));
    if (a.lo <= 0.0 && a.hi >= 0.0) z.lo = 0.0;
    else z.lo = selected_max(0.0,z.lo);
    return good(z) ? z : bad();
}
static iv divide_positive(iv a, double q) {
    if (!good(a) || !(q > 0.0) || !isfinite(q)) return bad();
    if (zero(a)) return point(0.0);
    volatile double lo = a.lo/q, hi = a.hi/q;
    return widen(lo,hi);
}
static iv weighted_square(iv a, double q) {
    return mul_point(0.5, mul_point(q,square(a)));
}
static iv state_infimum(iv c, double g, double q) {
    return sub(mul_point(g,c), mul_point(0.5,divide_positive(square(c),q)));
}
static iv input_infimum(iv c, double r, double low, double high) {
    if (!good(c) || low > high) return bad();
    iv u = divide_positive(neg(c),r);
    if (!good(u)) return bad();
    /* Clamping is monotone. This interval contains the minimizer for the exact
     * (unknown within c) coefficient. Evaluating its objective encloses the
     * minimum; no rounded comparison is used to choose a single active face. */
    u.lo = selected_min(high,selected_max(low,u.lo));
    u.hi = selected_min(high,selected_max(low,u.hi));
    return add(weighted_square(u,r),mul(c,u));
}

/* FE_TONEAREST and gradual underflow are part of the numerical contract.
 * This is checked on the calling thread on every evaluation. */
static int binary64_layout(void) {
    if (CHAR_BIT != 8 || sizeof(double) != 8 || sizeof(uint64_t) != 8 ||
        FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 ||
        DBL_MIN_EXP != -1021) return 0;
    const double values[] = {0.0, -0.0, 1.0, -1.0, DBL_MIN, DBL_MAX,
                             0x0.0000000000001p-1022, INFINITY, -INFINITY};
    const uint64_t expected[] = {
        UINT64_C(0), UINT64_C(0x8000000000000000),
        UINT64_C(0x3ff0000000000000), UINT64_C(0xbff0000000000000),
        UINT64_C(0x0010000000000000), UINT64_C(0x7fefffffffffffff),
        UINT64_C(1), UINT64_C(0x7ff0000000000000),
        UINT64_C(0xfff0000000000000)};
    for (size_t i=0; i<sizeof(values)/sizeof(values[0]); ++i) {
        uint64_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        if (bits != expected[i]) return 0;
    }
    return 1;
}
int paces_interval_environment(void) {
    if (!binary64_layout() || fegetround() != FE_TONEAREST)
        return 0;
    volatile double normal = DBL_MIN, half = 0.5, one = 1.0;
    volatile double small = 0x0.0000000000001p-1022;
    volatile double a = normal*half, b = small*one, c = small+small;
    return a > 0.0 && a < DBL_MIN && b == small && c > small;
}

/* Diagnostic entry point for exhaustive edge/random differential tests.
 * Evaluators do not call it; it exposes the same guarded primitive. */
int paces_interval_neighbors(int count, const double *values, double *out) {
    if (count < 0 || !paces_interval_environment()) return 1;
    for (int i=0; i<count; ++i) {
        out[2*i] = adjacent(values[i],0);
        out[2*i+1] = adjacent(values[i],1);
    }
    return 0;
}

/* Diagnostic comparison against this compiler/libc's own tie semantics. */
int paces_interval_minmax(int count, const double *a, const double *b,
                          double *out, double *reference) {
    if (count < 0 || !paces_interval_environment()) return 1;
    for (int i=0; i<count; ++i) {
        out[2*i] = selected_min(a[i],b[i]);
        out[2*i+1] = selected_max(a[i],b[i]);
        reference[2*i] = fmin(a[i],b[i]);
        reference[2*i+1] = fmax(a[i],b[i]);
    }
    return 0;
}

static int output(iv value, double *out) {
    if (!good(value)) { out[0] = -INFINITY; out[1] = INFINITY; return 2; }
    out[0] = value.lo; out[1] = value.hi; return 0;
}

/* Zero-witness dual, without any dynamics work. */
int paces_interval_floor(int h, int n, int m,
    const double *A, const double *B, const double *d,
    const double *x0, const double *goal, const double *q, const double *r,
    const double *qf, const double *umin, const double *umax,
    double price, const double *unused, double *out) {
    (void)A; (void)B; (void)d; (void)qf; (void)unused;
    out[0] = -INFINITY; out[1] = INFINITY;
    if (!paces_interval_environment()) return 1;
    iv total = mul_points(price,(double)h);
    for (int i=0;i<n;i++)
        total = add(total,weighted_square(sub(point(x0[i]),point(goal[i])),q[i]));
    iv stage = point(0.0);
    for (int j=0;j<m;j++) {
        double closest = selected_min(umax[j],selected_max(umin[j],0.0));
        stage = add(stage,weighted_square(point(closest),r[j]));
    }
    return output(add(total,mul_point((double)h,stage)),out);
}

/* Return 0=usable, 1=unsupported environment, 2=invalid arithmetic,
 * 3=input-infeasible controls, 4=allocation failure. Arrays are validated by the
 * Python wrapper, and all values are the exact real values of stored doubles. */
int paces_interval_lower(int h, int n, int m,
    const double *A, const double *B, const double *d,
    const double *x0, const double *goal, const double *q, const double *r,
    const double *qf, const double *umin, const double *umax,
    double price, const double *y, double *out) {
    out[0] = -INFINITY; out[1] = INFINITY;
    if (!paces_interval_environment()) return 1;
    iv total = mul_points(price,(double)h);
    for (int i=0;i<n;i++) {
        total = add(total,weighted_square(sub(point(x0[i]),point(goal[i])),q[i]));
        iv ax = point(0.0);
        for (int j=0;j<n;j++) ax = add(ax,mul_points(A[i*n+j],x0[j]));
        total = add(total,mul_point(y[i],ax));
    }
    for (int k=0;k<h;k++) {
        for (int i=0;i<n;i++)
            total = add(total,mul_points(y[k*n+i],d[k*n+i]));
        for (int j=0;j<m;j++) {
            iv c = point(0.0);
            for (int i=0;i<n;i++)
                c = add(c,mul_points(B[(k*n+i)*m+j],y[k*n+i]));
            total = add(total,input_infimum(c,r[j],umin[j],umax[j]));
        }
        if (k > 0) {
            for (int j=0;j<n;j++) {
                iv c = point(-y[(k-1)*n+j]);
                for (int i=0;i<n;i++)
                    c = add(c,mul_points(A[(k*n+i)*n+j],y[k*n+i]));
                total = add(total,state_infimum(c,goal[j],q[j]));
            }
        }
    }
    for (int j=0;j<n;j++)
        total = add(total,state_infimum(point(-y[(h-1)*n+j]),goal[j],qf[j]));
    return output(total,out);
}

int paces_interval_upper(int h, int n, int m,
    const double *A, const double *B, const double *d,
    const double *x0, const double *goal, const double *q, const double *r,
    const double *qf, const double *umin, const double *umax,
    double price, const double *u, double *out) {
    out[0] = -INFINITY; out[1] = INFINITY;
    if (!paces_interval_environment()) return 1;
    for (int k=0;k<h;k++) for (int j=0;j<m;j++)
        if (!isfinite(u[k*m+j]) || u[k*m+j] < umin[j] || u[k*m+j] > umax[j]) return 3;
    iv *memory = (iv*)malloc(2*(size_t)n*sizeof(iv));
    if (!memory) return 4;
    iv *x=memory, *next=memory+n;
    for (int i=0;i<n;i++) x[i] = point(x0[i]);
    iv total = mul_points(price,(double)h);
    for (int k=0;k<h;k++) {
        for (int i=0;i<n;i++)
            total = add(total,weighted_square(sub(x[i],point(goal[i])),q[i]));
        for (int j=0;j<m;j++) total = add(total,weighted_square(point(u[k*m+j]),r[j]));
        for (int i=0;i<n;i++) {
            iv value = point(d[k*n+i]);
            for (int j=0;j<n;j++) value = add(value,mul_point(A[(k*n+i)*n+j],x[j]));
            for (int j=0;j<m;j++) value = add(value,mul_points(B[(k*n+i)*m+j],u[k*m+j]));
            next[i] = value;
        }
        iv *swap=x; x=next; next=swap;
    }
    for (int i=0;i<n;i++)
        total = add(total,weighted_square(sub(x[i],point(goal[i])),qf[i]));
    int status = output(total,out);
    free(memory);
    return status;
}
