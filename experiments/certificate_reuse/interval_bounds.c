/* Outward enclosures for a frozen binary64 affine, input-box quadratic model.
 * Every elementary operation is rounded to binary64, then widened one adjacent
 * representable number in each direction. Compilation must disable contraction
 * and fast math. A nonfinite intermediate makes the certificate unusable.
 * This validates the represented model, not the original nonlinear dynamics.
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

#ifdef __FAST_MATH__
#error "Verified interval arithmetic cannot be compiled with fast math"
#endif
#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

typedef struct { double lo, hi; } iv;
static iv bad(void) { iv a = {NAN, NAN}; return a; }
static iv point(double x) { iv a = {x, x}; return isfinite(x) ? a : bad(); }
static int good(iv a) { return isfinite(a.lo) && isfinite(a.hi) && a.lo <= a.hi; }
static int zero(iv a) { return a.lo == 0.0 && a.hi == 0.0; }
static iv widen(double lo, double hi) {
    iv z = {nextafter(lo, -INFINITY), nextafter(hi, INFINITY)};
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
    return widen(fmin(fmin(p0,p1),fmin(p2,p3)), fmax(fmax(p0,p1),fmax(p2,p3)));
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
    return widen(fmin(p0,p1),fmax(p0,p1));
}
static iv square(iv a) {
    if (!good(a)) return bad();
    if (zero(a)) return point(0.0);
    volatile double p0 = a.lo*a.lo, p1 = a.hi*a.hi;
    if (!isfinite(p0) || !isfinite(p1)) return bad();
    iv z = widen(fmin(p0,p1), fmax(p0,p1));
    if (a.lo <= 0.0 && a.hi >= 0.0) z.lo = 0.0;
    else z.lo = fmax(0.0,z.lo);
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
    u.lo = fmin(high,fmax(low,u.lo));
    u.hi = fmin(high,fmax(low,u.hi));
    return add(weighted_square(u,r),mul(c,u));
}

/* FE_TONEAREST and gradual underflow are part of the numerical contract.
 * This is checked on the calling thread on every evaluation. */
int paces_interval_environment(void) {
    if (CHAR_BIT != 8 || sizeof(double) != 8 || FLT_RADIX != 2 ||
        DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || fegetround() != FE_TONEAREST)
        return 0;
    volatile double normal = DBL_MIN, half = 0.5, one = 1.0;
    volatile double small = 0x0.0000000000001p-1022;
    volatile double a = normal*half, b = small*one, c = small+small;
    return a > 0.0 && a < DBL_MIN && b == small && c > small;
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
        double closest = fmin(umax[j],fmax(umin[j],0.0));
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
