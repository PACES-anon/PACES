/* AArch64 two-coordinate feasible-upper evaluation. Each lane retains the
 * original expression, reduction order, zero shortcut and outward neighbour.
 * The original paired lower, scalar floor and scalar fallback are included
 * without edits. Only independent state coordinates execute in parallel. */
#include "../strict_runtime/paired_lower.c"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define PACES_ARM_UPPER_LANES 2
typedef struct { float64x2_t lo, hi; } arm_iv;

static float64x2_t arm_fill(double a) { return vdupq_n_f64(a); }
static float64x2_t arm_choose(uint64x2_t mask, float64x2_t a, float64x2_t b) {
    return vbslq_f64(mask, a, b);
}
static uint64x2_t arm_zero(arm_iv a) {
    return vandq_u64(vceqq_f64(a.lo, arm_fill(0.)), vceqq_f64(a.hi, arm_fill(0.)));
}
static arm_iv arm_point(float64x2_t a) { return (arm_iv){a,a}; }
static float64x2_t arm_adjacent(float64x2_t a, int up) {
    uint64x2_t u = vreinterpretq_u64_f64(a);
    uint64x2_t one = vdupq_n_u64(1), sign = vshrq_n_u64(u,63);
    uint64x2_t step = vsubq_u64(one,vshlq_n_u64(sign,1));
    uint64x2_t changed = up ? vaddq_u64(u,step) : vsubq_u64(u,step);
    uint64x2_t zeros = vceqq_f64(a,arm_fill(0.));
    uint64x2_t edge = vdupq_n_u64(up ? UINT64_C(1) : UINT64_C(0x8000000000000001));
    return vreinterpretq_f64_u64(vbslq_u64(zeros,edge,changed));
}
static arm_iv arm_widen(float64x2_t lo, float64x2_t hi) {
    return (arm_iv){arm_adjacent(lo,0),arm_adjacent(hi,1)};
}
/* Finite unequal inputs select an original operand. Equal binary encodings
 * are interchangeable; unlike signed-zero encodings delegate to the same libc
 * operation as the scalar reference, never to a different NEON tie rule. */
static float64x2_t arm_extreme(float64x2_t a, float64x2_t b, int maximum) {
    uint64x2_t ordered = maximum ? vcgtq_f64(a,b) : vcltq_f64(a,b);
    float64x2_t result = arm_choose(ordered,a,b);
    uint64x2_t unequal_bits = veorq_u64(vceqq_u64(vreinterpretq_u64_f64(a),vreinterpretq_u64_f64(b)),vdupq_n_u64(UINT64_MAX));
    uint64x2_t ties = vandq_u64(vceqq_f64(a,b),unequal_bits);
    if (vgetq_lane_u64(ties,0) || vgetq_lane_u64(ties,1)) {
        double aa[2],bb[2],rr[2]; uint64_t tt[2];
        vst1q_f64(aa,a); vst1q_f64(bb,b); vst1q_f64(rr,result); vst1q_u64(tt,ties);
        for(int lane=0;lane<2;lane++) if(tt[lane])
            rr[lane]=maximum ? selected_max(aa[lane],bb[lane]) : selected_min(aa[lane],bb[lane]);
        result=vld1q_f64(rr);
    }
    return result;
}
static arm_iv arm_add(arm_iv a, arm_iv b) {
    arm_iv sum=arm_widen(vaddq_f64(a.lo,b.lo),vaddq_f64(a.hi,b.hi));
    uint64x2_t za=arm_zero(a),zb=arm_zero(b);
    sum.lo=arm_choose(za,b.lo,arm_choose(zb,a.lo,sum.lo));
    sum.hi=arm_choose(za,b.hi,arm_choose(zb,a.hi,sum.hi));
    return sum;
}
static arm_iv arm_sub(arm_iv a, float64x2_t b) {
    return arm_add(a,arm_point(vnegq_f64(b)));
}
static arm_iv arm_mul_point(float64x2_t a, arm_iv b) {
    float64x2_t p=vmulq_f64(a,b.lo),q=vmulq_f64(a,b.hi);
    arm_iv result=arm_widen(arm_extreme(p,q,0),arm_extreme(p,q,1));
    uint64x2_t zero_mask=vorrq_u64(vceqq_f64(a,arm_fill(0.)),arm_zero(b));
    result.lo=arm_choose(zero_mask,arm_fill(0.),result.lo);
    result.hi=arm_choose(zero_mask,arm_fill(0.),result.hi);
    return result;
}
static arm_iv arm_mul_points(float64x2_t a, float64x2_t b) {
    float64x2_t p=vmulq_f64(a,b);
    arm_iv result=arm_widen(p,p);
    uint64x2_t z=vorrq_u64(vceqq_f64(a,arm_fill(0.)),vceqq_f64(b,arm_fill(0.)));
    result.lo=arm_choose(z,arm_fill(0.),result.lo);
    result.hi=arm_choose(z,arm_fill(0.),result.hi);
    return result;
}
static arm_iv arm_square(arm_iv a) {
    float64x2_t p=vmulq_f64(a.lo,a.lo),q=vmulq_f64(a.hi,a.hi);
    arm_iv result=arm_widen(arm_extreme(p,q,0),arm_extreme(p,q,1));
    uint64x2_t crosses=vandq_u64(vcleq_f64(a.lo,arm_fill(0.)),vcgeq_f64(a.hi,arm_fill(0.)));
    result.lo=arm_choose(crosses,arm_fill(0.),arm_extreme(arm_fill(0.),result.lo,1));
    uint64x2_t z=arm_zero(a);
    result.lo=arm_choose(z,arm_fill(0.),result.lo);
    result.hi=arm_choose(z,arm_fill(0.),result.hi);
    return result;
}
static arm_iv arm_weighted(arm_iv a, float64x2_t q) {
    return arm_mul_point(arm_fill(.5),arm_mul_point(q,arm_square(a)));
}
static iv arm_fold(iv total, arm_iv a) {
    double lo[2],hi[2]; vst1q_f64(lo,a.lo); vst1q_f64(hi,a.hi);
    for(int i=0;i<2;i++) total=add(total,(iv){lo[i],hi[i]});
    return total;
}
static int arm_bounded(const double *x,int count,double limit) {
    for(int i=0;i<count;i++) if(!(fabs(x[i])<=limit)) return 0;
    return 1;
}
#else
#define PACES_ARM_UPPER_LANES 1
#endif

#define ARM_PARAMS int h,int n,int m,const double *A,const double *B,const double *d, \
    const double *x0,const double *goal,const double *q,const double *r, \
    const double *qf,const double *umin,const double *umax,double price,const double *u,double *out
#define ARM_ARGS h,n,m,A,B,d,x0,goal,q,r,qf,umin,umax,price,u,out

int paces_arm_upper_lane_count(void) { return PACES_ARM_UPPER_LANES; }
/* Public diagnostic admission predicate: no counters or mutable state in the
 * timed dispatcher. Upper |A|<=2 implies <32x growth per stage; all supported
 * interval products, squares and total sums remain finite through stage 64.
 * The bounded path retains gradual underflow and every widening operation. */
int paces_arm_upper_supported(ARM_PARAMS) {
    (void)out;
#if PACES_ARM_UPPER_LANES == 2
    if(h<1||h>64||n!=12||m!=4||!paces_interval_environment()||
       !arm_bounded(A,h*144,2.)||!arm_bounded(B,h*48,0x1p20)||
       !arm_bounded(d,h*12,0x1p20)||!arm_bounded(x0,12,0x1p20)||
       !arm_bounded(goal,12,0x1p20)||!arm_bounded(umin,4,0x1p20)||
       !arm_bounded(umax,4,0x1p20)||!(fabs(price)<=0x1p20)||
       !arm_bounded(u,h*4,0x1p20)) return 0;
    for(int i=0;i<12;i++)
        if(!(q[i]>=0x1p-20&&q[i]<=0x1p20&&qf[i]>=0x1p-20&&qf[i]<=0x1p20)) return 0;
    for(int j=0;j<4;j++) if(!(r[j]>=0x1p-20&&r[j]<=0x1p20)) return 0;
    return 1;
#else
    (void)h;(void)n;(void)m;(void)A;(void)B;(void)d;(void)x0;(void)goal;
    (void)q;(void)r;(void)qf;(void)umin;(void)umax;(void)price;(void)u;
    return 0;
#endif
}

int paces_arm_reference_upper(ARM_PARAMS) {
    return paces_interval_upper(ARM_ARGS);
}

int paces_arm_upper(ARM_PARAMS) {
    if(!paces_arm_upper_supported(ARM_ARGS)) return paces_interval_upper(ARM_ARGS);
#if PACES_ARM_UPPER_LANES == 2
    out[0]=-INFINITY;out[1]=INFINITY;
    for(int k=0;k<h;k++) for(int j=0;j<4;j++)
        if(u[k*4+j]<umin[j]||u[k*4+j]>umax[j]) return 3;
    double lo[12],hi[12],nextlo[12],nexthi[12];
    memcpy(lo,x0,sizeof lo);memcpy(hi,x0,sizeof hi);
    iv total=mul_points(price,(double)h);
    for(int k=0;k<h;k++) {
        for(int i=0;i<12;i+=2) {
            arm_iv x={vld1q_f64(lo+i),vld1q_f64(hi+i)};
            total=arm_fold(total,arm_weighted(arm_sub(x,vld1q_f64(goal+i)),vld1q_f64(q+i)));
        }
        for(int j=0;j<4;j+=2)
            total=arm_fold(total,arm_weighted(arm_point(vld1q_f64(u+k*4+j)),vld1q_f64(r+j)));
        for(int i=0;i<12;i+=2) {
            arm_iv value=arm_point(vld1q_f64(d+k*12+i));
            const double *aa=A+(k*12+i)*12,*bb=B+(k*12+i)*4;
            for(int j=0;j<12;j++) {
                float64x2_t a={aa[j],aa[j+12]};
                arm_iv xj={arm_fill(lo[j]),arm_fill(hi[j])};
                value=arm_add(value,arm_mul_point(a,xj));
            }
            for(int j=0;j<4;j++) {
                float64x2_t b={bb[j],bb[j+4]};
                value=arm_add(value,arm_mul_points(b,arm_fill(u[k*4+j])));
            }
            vst1q_f64(nextlo+i,value.lo);vst1q_f64(nexthi+i,value.hi);
        }
        memcpy(lo,nextlo,sizeof lo);memcpy(hi,nexthi,sizeof hi);
    }
    for(int i=0;i<12;i+=2) {
        arm_iv x={vld1q_f64(lo+i),vld1q_f64(hi+i)};
        total=arm_fold(total,arm_weighted(arm_sub(x,vld1q_f64(goal+i)),vld1q_f64(qf+i)));
    }
    return output(total,out);
#else
    return paces_interval_upper(ARM_ARGS);
#endif
}
