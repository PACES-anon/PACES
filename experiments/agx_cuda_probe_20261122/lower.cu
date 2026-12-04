/* Diagnostic CUDA lower prototype. Not installed in any CPU comparison.
 * Host admission is exactly the registered ARM-lower finite/fenv guard.
 * All expressions use binary64 round-to-nearest intrinsics; no fused multiply
 * add and no horizontal/tree reduction. Each generated term has one lane;
 * a second single-thread kernel folds terms in the original scalar order.
 */
struct Interval { double lo,hi; };

__device__ __forceinline__ unsigned long long bits(double x) {
    return (unsigned long long)__double_as_longlong(x);
}
__device__ __forceinline__ double value(unsigned long long x) {
    return __longlong_as_double((long long)x);
}
__device__ __forceinline__ bool finite(double x) {
    return (bits(x)&0x7fffffffffffffffULL)<0x7ff0000000000000ULL;
}
__device__ __forceinline__ Interval point(double x) { return {x,x}; }
__device__ __forceinline__ bool zero(Interval x) { return x.lo==0.&&x.hi==0.; }
__device__ __forceinline__ double adjacent(double x,bool up) {
    unsigned long long b=bits(x);
    if(x==0.) return value(up?1ULL:0x8000000000000001ULL);
    return value((b>>63)?(up?b-1:b+1):(up?b+1:b-1));
}
__device__ __forceinline__ Interval widen(double lo,double hi) {
    return {adjacent(lo,false),adjacent(hi,true)};
}
__device__ __forceinline__ Interval add(Interval a,Interval b) {
    if(zero(a))return b;
    if(zero(b))return a;
    return widen(__dadd_rn(a.lo,b.lo),__dadd_rn(a.hi,b.hi));
}
__device__ __forceinline__ Interval neg(Interval a) { return {-a.hi,-a.lo}; }
__device__ __forceinline__ Interval sub(Interval a,Interval b) { return add(a,neg(b)); }
/* Equal finite nonzero operands have the same binary encoding. Opposite
 * signed-zero ties are resolved using the original CPU/libc calibration.
 * ties[maximum*4 + sign(a)*2 + sign(b)] holds the returned zero sign bit. */
__device__ __forceinline__ double extreme(double a,double b,bool maximum,const unsigned char *ties) {
    if(a<b)return maximum?b:a;
    if(a>b)return maximum?a:b;
    if(a==0.&&b==0.) {
        unsigned int index=(maximum?4:0)+(unsigned int)(bits(a)>>63)*2+(unsigned int)(bits(b)>>63);
        return value(((unsigned long long)ties[index])<<63);
    }
    return a;
}
__device__ __forceinline__ Interval mul_points(double a,double b) {
    if(a==0.||b==0.)return point(0.);
    double p=__dmul_rn(a,b);
    return widen(p,p);
}
__device__ __forceinline__ Interval mul_point(double a,Interval b,const unsigned char *ties) {
    if(a==0.||zero(b))return point(0.);
    double p0=__dmul_rn(a,b.lo),p1=__dmul_rn(a,b.hi);
    return widen(extreme(p0,p1,false,ties),extreme(p0,p1,true,ties));
}
__device__ __forceinline__ Interval mul(Interval a,Interval b,const unsigned char *ties) {
    if(zero(a)||zero(b))return point(0.);
    double p0=__dmul_rn(a.lo,b.lo),p1=__dmul_rn(a.lo,b.hi);
    double p2=__dmul_rn(a.hi,b.lo),p3=__dmul_rn(a.hi,b.hi);
    return widen(extreme(extreme(p0,p1,false,ties),extreme(p2,p3,false,ties),false,ties),
                 extreme(extreme(p0,p1,true,ties),extreme(p2,p3,true,ties),true,ties));
}
__device__ __forceinline__ Interval square(Interval a,const unsigned char *ties) {
    if(zero(a))return point(0.);
    double p0=__dmul_rn(a.lo,a.lo),p1=__dmul_rn(a.hi,a.hi);
    Interval z=widen(extreme(p0,p1,false,ties),extreme(p0,p1,true,ties));
    z.lo=(a.lo<=0.&&a.hi>=0.)?0.:extreme(0.,z.lo,true,ties);
    return z;
}
__device__ __forceinline__ Interval divide(Interval a,double q) {
    if(zero(a))return point(0.);
    return widen(__ddiv_rn(a.lo,q),__ddiv_rn(a.hi,q));
}
__device__ __forceinline__ Interval weighted(Interval a,double q,const unsigned char *ties) {
    return mul_point(.5,mul_point(q,square(a,ties),ties),ties);
}
__device__ __forceinline__ Interval state_cost(Interval c,double g,double q,const unsigned char *ties) {
    return sub(mul_point(g,c,ties),mul_point(.5,divide(square(c,ties),q),ties));
}
__device__ __forceinline__ Interval input_cost(Interval c,double r,double low,double high,const unsigned char *ties) {
    Interval u=divide(neg(c),r);
    u.lo=extreme(high,extreme(low,u.lo,true,ties),false,ties);
    u.hi=extreme(high,extreme(low,u.hi,true,ties),false,ties);
    return add(weighted(u,r,ties),mul(c,u,ties));
}

/* packed order: A,B,d,x0,goal,q,r,qf,umin,umax,price,y. Their lengths are
 * model_h*144,model_h*48,model_h*12,12,12,12,4,12,4,4,1,model_h*12.
 * This fixed model stride permits same-request immutable model residency;
 * h chooses a validated prefix. No model is reused across requests. */
extern "C" __global__ void paces_cuda_lower_terms(const double *packed,int h,int model_h,
        const unsigned char *zero_ties,double *terms) {
    unsigned int index=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned int count=28U*(unsigned int)h+24U;
    if(h<1||h>model_h||model_h>256||index>=count)return;
    const double *A=packed,*B=A+model_h*144,*d=B+model_h*48;
    const double *x0=d+model_h*12,*goal=x0+12,*q=goal+12,*r=q+12;
    const double *qf=r+4,*umin=qf+12,*umax=umin+4,*price=umax+4,*y=price+1;
    Interval term;
    if(index<24) {
        int i=index/2;
        if(!(index&1)) term=weighted(sub(point(x0[i]),point(goal[i])),q[i],zero_ties);
        else {
            Interval ax=point(0.);
            for(int j=0;j<12;j++)ax=add(ax,mul_points(A[i*12+j],x0[j]));
            term=mul_point(y[i],ax,zero_ties);
        }
    } else {
        unsigned int local=index-24;
        unsigned int running=28U*(unsigned int)h-12U;
        if(local<running) {
            int k=local<16?0:1+(local-16)/28;
            int slot=local<16?(int)local:(int)((local-16)%28);
            const double *yk=y+k*12;
            if(slot<12) term=mul_points(yk[slot],d[k*12+slot]);
            else if(slot<16) {
                int j=slot-12;Interval c=point(0.);
                for(int i=0;i<12;i++)c=add(c,mul_points(B[(k*12+i)*4+j],yk[i]));
                term=input_cost(c,r[j],umin[j],umax[j],zero_ties);
            } else {
                int j=slot-16;Interval c=point(-y[(k-1)*12+j]);
                for(int i=0;i<12;i++)c=add(c,mul_points(A[(k*12+i)*12+j],yk[i]));
                term=state_cost(c,goal[j],q[j],zero_ties);
            }
        } else {
            int j=(int)(local-running);
            term=state_cost(point(-y[(h-1)*12+j]),goal[j],qf[j],zero_ties);
        }
    }
    terms[2*index]=term.lo;terms[2*index+1]=term.hi;
}

extern "C" __global__ void paces_cuda_lower_fold(const double *packed,int h,int model_h,
        const double *terms,double *out,int *status) {
    if(blockIdx.x||threadIdx.x)return;
    if(h<1||h>model_h||model_h>256) {out[0]=value(0xfff0000000000000ULL);out[1]=value(0x7ff0000000000000ULL);*status=2;return;}
    const double *price=packed+model_h*204+60;
    Interval total=mul_points(*price,(double)h);
    unsigned int count=28U*(unsigned int)h+24U;
    for(unsigned int index=0;index<count;index++)
        total=add(total,Interval{terms[2*index],terms[2*index+1]});
    if(!finite(total.lo)||!finite(total.hi)||total.lo>total.hi) {
        out[0]=value(0xfff0000000000000ULL);out[1]=value(0x7ff0000000000000ULL);*status=2;
    } else {out[0]=total.lo;out[1]=total.hi;*status=0;}
}
