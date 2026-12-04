/* The old interval implementation supplies its environment checks, scalar
 * reductions, input-box minimizations and portable fallback. No target-specific
 * instruction set or fast-math flag is required. */
#include "../strict_latency/interval_bounds.c"

#if defined(__GNUC__) || defined(__clang__)
typedef double vd __attribute__((vector_size(16)));
typedef uint64_t vu __attribute__((vector_size(16)));
typedef struct { vd lo, hi; } pair;

static vu bits(vd x) { vu v; memcpy(&v,&x,sizeof v); return v; }
static vd floats(vu x) { vd v; memcpy(&v,&x,sizeof v); return v; }
static vu pick(vu mask,vu a,vu b) { return (a&mask)|(b&~mask); }

/* Every operand reaching this helper is finite. The precondition below
 * leaves more than 700 exponent bits of headroom for each dot product. */
static vd nearby(vd v, int up) {
    const vu sign = {UINT64_C(1)<<63,UINT64_C(1)<<63};
    const vu one = {1,1};
    const vu u = bits(v);
    const vu is_zero = (u & ~sign) == (vu){0,0};
    const vu positive_step = one - ((u >> 63) << 1);
    const vu adj = up ? u + positive_step : u - positive_step;
    return floats(pick(is_zero,up ? one : sign|one,adj));
}

/* Columns of B^T y and A^T y are independent. Each lane consumes rows in
 * the reference order. Only an exact zero operand produces a point zero:
 * a rounded underflow product of nonzero operands must still be widened.
 * A zero incoming coefficient may be normalized to +0: once the first row
 * is consumed, add(point(-0), point(+0)) returns point(+0), and adding a
 * nonzero interval to either signed point zero returns that interval. */
static pair columns(const double *matrix,int stride,const double *y,int n,vd initial) {
    const vu mag = (vu){UINT64_MAX>>1,UINT64_MAX>>1};
    const vu nil = {0,0};
    vu empty = (bits(initial)&mag)==nil;
    pair a = {floats(pick(empty,nil,bits(initial))),floats(pick(empty,nil,bits(initial)))};
    for(int i=0;i<n;i++) {
        if(y[i]==0.0) continue;
        vd coeff;
        memcpy(&coeff,matrix+(size_t)i*stride,sizeof coeff);
        vu cz = (bits(coeff)&mag)==nil;
        if((cz[0]&cz[1])==UINT64_MAX) continue;
        vd product = coeff * (vd){y[i],y[i]};
        vd lo = nearby(product,0), hi=nearby(product,1);
        vd summed_lo = nearby(a.lo + lo,0);
        vd summed_hi = nearby(a.hi + hi,1);
        a.lo=floats(pick(cz,bits(a.lo),pick(empty,bits(lo),bits(summed_lo))));
        a.hi=floats(pick(cz,bits(a.hi),pick(empty,bits(hi),bits(summed_hi))));
        empty &= cz;
    }
    return a;
}

static int magnitude_ok(const double *x,int count) {
    for(int i=0;i<count;i++) if(!(fabs(x[i])<=0x1p128)) return 0;
    return 1;
}
#endif

int paces_paired_lane_count(void) {
#if defined(__GNUC__) || defined(__clang__)
    return 2;
#else
    return 1;
#endif
}

int paces_paired_lower(int h,int n,int m,const double *A,const double *B,
    const double *d,const double *x0,const double *goal,const double *q,
    const double *r,const double *qf,const double *umin,const double *umax,
    double price,const double *y,double *out) {
#if defined(__GNUC__) || defined(__clang__)
    /* This path targets the hover model. Restricting the dimension bounds
     * also makes the native counts above and the headroom proof explicit. */
    if(n==12 && m==4 && h>0 && h<=256 && paces_interval_environment() &&
       magnitude_ok(A,h*n*n) && magnitude_ok(B,h*n*m) && magnitude_ok(y,h*n)) {
        iv total=mul_points(price,(double)h);
        for(int i=0;i<n;i++) {
            total=add(total,weighted_square(sub(point(x0[i]),point(goal[i])),q[i]));
            iv ax=point(0.0);
            for(int j=0;j<n;j++) ax=add(ax,mul_points(A[i*n+j],x0[j]));
            total=add(total,mul_point(y[i],ax));
        }
        for(int k=0;k<h;k++) {
            const double *yk=y+k*n;
            for(int i=0;i<n;i++) total=add(total,mul_points(yk[i],d[k*n+i]));
            for(int j=0;j<m;j+=2) {
                pair c=columns(B+k*n*m+j,m,yk,n,(vd){0.,0.});
                for(int l=0;l<2;l++) {
                    int col=j+l;
                    total=add(total,input_infimum((iv){c.lo[l],c.hi[l]},r[col],umin[col],umax[col]));
                }
            }
            if(k>0) for(int j=0;j<n;j+=2) {
                pair c=columns(A+k*n*n+j,n,yk,n,(vd){-yk[j-n],-yk[j+1-n]});
                for(int l=0;l<2;l++)
                    total=add(total,state_infimum((iv){c.lo[l],c.hi[l]},goal[j+l],q[j+l]));
            }
        }
        for(int j=0;j<n;j++)
            total=add(total,state_infimum(point(-y[(h-1)*n+j]),goal[j],qf[j]));
        return output(total,out);
    }
#endif
    return paces_interval_lower(h,n,m,A,B,d,x0,goal,q,r,qf,umin,umax,price,y,out);
}
