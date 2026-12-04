/* Two independent lower-cost coordinates with the original scalar fold.
 * All previous scalar/paired and upper implementations are included verbatim.
 * The admitted domain proves finite intermediates; unsupported inputs use the
 * original paired lower, including its calling-thread fenv rejection.
 */
#include "../agx_arm_cert_20261122/arm_interval.c"

#if PACES_ARM_UPPER_LANES == 2
static arm_iv restore_neg(arm_iv a) {
    return (arm_iv){vnegq_f64(a.hi),vnegq_f64(a.lo)};
}
static arm_iv restore_sub(arm_iv a, arm_iv b) {
    return arm_add(a,restore_neg(b));
}
static arm_iv restore_divide(arm_iv a,float64x2_t q) {
    arm_iv result=arm_widen(vdivq_f64(a.lo,q),vdivq_f64(a.hi,q));
    uint64x2_t z=arm_zero(a);
    result.lo=arm_choose(z,arm_fill(0.),result.lo);
    result.hi=arm_choose(z,arm_fill(0.),result.hi);
    return result;
}
static arm_iv restore_mul(arm_iv a,arm_iv b) {
    float64x2_t p0=vmulq_f64(a.lo,b.lo),p1=vmulq_f64(a.lo,b.hi);
    float64x2_t p2=vmulq_f64(a.hi,b.lo),p3=vmulq_f64(a.hi,b.hi);
    arm_iv result=arm_widen(
        arm_extreme(arm_extreme(p0,p1,0),arm_extreme(p2,p3,0),0),
        arm_extreme(arm_extreme(p0,p1,1),arm_extreme(p2,p3,1),1));
    uint64x2_t z=vorrq_u64(arm_zero(a),arm_zero(b));
    result.lo=arm_choose(z,arm_fill(0.),result.lo);
    result.hi=arm_choose(z,arm_fill(0.),result.hi);
    return result;
}
static arm_iv restore_state(arm_iv c,float64x2_t g,float64x2_t q) {
    return restore_sub(arm_mul_point(g,c),
        arm_mul_point(arm_fill(.5),restore_divide(arm_square(c),q)));
}
static arm_iv restore_input(arm_iv c,float64x2_t r,float64x2_t low,float64x2_t high) {
    arm_iv u=restore_divide(restore_neg(c),r);
    u.lo=arm_extreme(high,arm_extreme(low,u.lo,1),0);
    u.hi=arm_extreme(high,arm_extreme(low,u.hi,1),0);
    return arm_add(arm_weighted(u,r),restore_mul(c,u));
}
static arm_iv restore_columns(const double *matrix,int stride,const double *y,int n,float64x2_t initial) {
    /* Existing paired coefficient helper already preserves reference row order
     * and its signed-zero normalization. No column sum is reassociated. */
    vd init; memcpy(&init,&initial,sizeof init);
    pair c=columns(matrix,stride,y,n,init);
    arm_iv result;
    memcpy(&result.lo,&c.lo,sizeof result.lo);
    memcpy(&result.hi,&c.hi,sizeof result.hi);
    return result;
}
#endif

int paces_restore_lower_lane_count(void) { return PACES_ARM_UPPER_LANES; }

int paces_restore_lower_supported(ARM_PARAMS) {
    (void)out;
#if PACES_ARM_UPPER_LANES == 2
    if(h<1||h>256||n!=12||m!=4||!paces_interval_environment()||
       !arm_bounded(A,h*144,0x1p128)||!arm_bounded(B,h*48,0x1p128)||
       !arm_bounded(d,h*12,0x1p128)||!arm_bounded(x0,12,0x1p128)||
       !arm_bounded(goal,12,0x1p128)||!arm_bounded(umin,4,0x1p128)||
       !arm_bounded(umax,4,0x1p128)||!(fabs(price)<=0x1p128)||
       !arm_bounded(u,h*12,0x1p128)) return 0;
    for(int i=0;i<12;i++)
        if(!(q[i]>=0x1p-20&&q[i]<=0x1p20&&qf[i]>=0x1p-20&&qf[i]<=0x1p20)) return 0;
    for(int j=0;j<4;j++)
        if(!(r[j]>=0x1p-20&&r[j]<=0x1p20&&umin[j]<=umax[j])) return 0;
    return 1;
#else
    (void)h;(void)n;(void)m;(void)A;(void)B;(void)d;(void)x0;(void)goal;
    (void)q;(void)r;(void)qf;(void)umin;(void)umax;(void)price;(void)u;
    return 0;
#endif
}

int paces_restore_reference_lower(ARM_PARAMS) {
    return paces_paired_lower(ARM_ARGS);
}

int paces_restore_lower(ARM_PARAMS) {
    if(!paces_restore_lower_supported(ARM_ARGS)) return paces_paired_lower(ARM_ARGS);
#if PACES_ARM_UPPER_LANES == 2
    const double *y=u;
    iv total=mul_points(price,(double)h);
    for(int i=0;i<12;i+=2) {
        arm_iv cost=arm_weighted(arm_sub(arm_point(vld1q_f64(x0+i)),vld1q_f64(goal+i)),vld1q_f64(q+i));
        arm_iv ax=arm_point(arm_fill(0.));
        for(int j=0;j<12;j++) {
            float64x2_t a={A[i*12+j],A[(i+1)*12+j]};
            ax=arm_add(ax,arm_mul_points(a,arm_fill(x0[j])));
        }
        arm_iv term=arm_mul_point(vld1q_f64(y+i),ax);
        double cl[2],ch[2],tl[2],th[2];
        vst1q_f64(cl,cost.lo);vst1q_f64(ch,cost.hi);
        vst1q_f64(tl,term.lo);vst1q_f64(th,term.hi);
        for(int lane=0;lane<2;lane++) {
            total=add(total,(iv){cl[lane],ch[lane]});
            total=add(total,(iv){tl[lane],th[lane]});
        }
    }
    for(int k=0;k<h;k++) {
        const double *yk=y+k*12;
        for(int i=0;i<12;i+=2)
            total=arm_fold(total,arm_mul_points(vld1q_f64(yk+i),vld1q_f64(d+k*12+i)));
        for(int j=0;j<4;j+=2) {
            arm_iv c=restore_columns(B+k*48+j,4,yk,12,arm_fill(0.));
            total=arm_fold(total,restore_input(c,vld1q_f64(r+j),vld1q_f64(umin+j),vld1q_f64(umax+j)));
        }
        if(k>0) for(int j=0;j<12;j+=2) {
            arm_iv c=restore_columns(A+k*144+j,12,yk,12,vnegq_f64(vld1q_f64(yk+j-12)));
            total=arm_fold(total,restore_state(c,vld1q_f64(goal+j),vld1q_f64(q+j)));
        }
    }
    for(int j=0;j<12;j+=2) {
        arm_iv c=arm_point(vnegq_f64(vld1q_f64(y+(h-1)*12+j)));
        total=arm_fold(total,restore_state(c,vld1q_f64(goal+j),vld1q_f64(qf+j)));
    }
    return output(total,out);
#else
    return paces_paired_lower(ARM_ARGS);
#endif
}
