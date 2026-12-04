/* Four independent coefficients per SIMD group. Each coefficient retains the
 * registered operation order, zero shortcuts and binary64 outward neighbours.
 * The final scalar sum keeps the original coordinate and stage order. */
#include "../strict_runtime/paired_lower.c"

#if defined(__GNUC__) || defined(__clang__)
typedef double lanes __attribute__((vector_size(32)));
typedef uint64_t masks __attribute__((vector_size(32)));
typedef struct { lanes lo, hi; } enclosure;

static inline lanes fill(double x) { return (lanes){x,x,x,x}; }
static inline lanes read4(const double *x) { lanes a; memcpy(&a,x,sizeof a); return a; }
static inline masks raw(lanes a) { masks u; memcpy(&u,&a,sizeof u); return u; }
static inline lanes dec(masks u) { lanes a; memcpy(&a,&u,sizeof a); return a; }
static inline lanes choose(masks m,lanes a,lanes b) { return dec((m&raw(a))|(~m&raw(b))); }
static inline lanes downup(lanes x,int up) {
    masks u=raw(x), sign=u>>63, step=1-(sign<<1);
    masks z=(masks)(x==0.);
    masks tozero = up ? (masks){1,1,1,1} : raw(fill(-0.))|1;
    return dec((z&tozero)|(~z&(up?u+step:u-step)));
}
static inline enclosure exact(lanes x) { return (enclosure){x,x}; }
static inline masks zeros(enclosure x) { return (masks)(x.lo==0.) & (masks)(x.hi==0.); }
static inline enclosure vchoose(masks m,enclosure a,enclosure b) {
    return (enclosure){choose(m,a.lo,b.lo),choose(m,a.hi,b.hi)};
}
static inline enclosure wider(lanes l,lanes h) { return (enclosure){downup(l,0),downup(h,1)}; }
static inline enclosure vneg(enclosure a) { return (enclosure){-a.hi,-a.lo}; }
static inline enclosure vadd(enclosure a,enclosure b) {
    return vchoose(zeros(a),b,vchoose(zeros(b),a,wider(a.lo+b.lo,a.hi+b.hi)));
}
static inline lanes lmin(lanes a,lanes b) { return choose((masks)(a<b),a,b); }
static inline lanes lmax(lanes a,lanes b) { return choose((masks)(a>b),a,b); }
static inline enclosure times_point(lanes a,enclosure b) {
    lanes p=a*b.lo,q=a*b.hi;
    return vchoose((masks)(a==0.)|zeros(b),exact(fill(0.)),wider(lmin(p,q),lmax(p,q)));
}
static inline enclosure points(lanes a,lanes b) {
    lanes p=a*b;
    return vchoose((masks)(a==0.)|(masks)(b==0.),exact(fill(0.)),wider(p,p));
}
static inline enclosure vproduct(enclosure a,enclosure b) {
    lanes p=a.lo*b.lo,q=a.lo*b.hi,r=a.hi*b.lo,s=a.hi*b.hi;
    return vchoose(zeros(a)|zeros(b),exact(fill(0.)),
                   wider(lmin(lmin(p,q),lmin(r,s)),lmax(lmax(p,q),lmax(r,s))));
}
static inline enclosure vsquare(enclosure a) {
    lanes p=a.lo*a.lo,q=a.hi*a.hi;
    enclosure b=wider(lmin(p,q),lmax(p,q));
    b.lo=choose((masks)(a.lo<=0.)&(masks)(a.hi>=0.),fill(0.),lmax(fill(0.),b.lo));
    return vchoose(zeros(a),exact(fill(0.)),b);
}
static inline enclosure halfsquare(enclosure a,lanes q) {
    return times_point(fill(.5),times_point(q,vsquare(a)));
}
static inline enclosure vdivide(enclosure a,lanes q) {
    return vchoose(zeros(a),exact(fill(0.)),wider(a.lo/q,a.hi/q));
}
static inline enclosure state_cost(enclosure a,lanes goal,lanes q) {
    return vadd(times_point(goal,a),vneg(times_point(fill(.5),vdivide(vsquare(a),q))));
}
static inline enclosure input_cost(enclosure a,lanes r,lanes lo,lanes hi) {
    enclosure u=vdivide(vneg(a),r);
    u.lo=lmin(hi,lmax(lo,u.lo)); u.hi=lmin(hi,lmax(lo,u.hi));
    return vadd(halfsquare(u,r),vproduct(a,u));
}
static inline iv fold4(iv a,enclosure b) {
    for(int j=0;j<4;j++) {
        iv c={b.lo[j],b.hi[j]};
        if(zero(a)) a=c;
        else if(!zero(c)) a=(iv){adjacent(a.lo+c.lo,0),adjacent(a.hi+c.hi,1)};
    }
    return a;
}
static inline enclosure dot_columns(const double *cols,int stride,const double *y,lanes seed) {
    enclosure a=exact(seed);
    for(int i=0;i<12;i++) {
        if(y[i]==0.) continue;
        lanes c=read4(cols+i*stride);
        if((raw(c)[0]|raw(c)[1]|raw(c)[2]|raw(c)[3])==0) continue;
        a=vadd(a,points(c,fill(y[i])));
    }
    return a;
}
static inline int bounded(const double *p,int size,double cap) {
    for(int i=0;i<size;i++) if(!(fabs(p[i])<=cap)) return 0;
    return 1;
}
/* Upper: |A_ij|<=2 gives |x[k+1]| < 32*max(|x[k]|,2^42)
 * including all outward rounding. Even at stage 64 the square and sum are
 * far below DBL_MAX. Lower: the coefficient, cost and reciprocal bounds
 * below leave over 800 exponent bits. Underflow retains every widening. */
static int supported(int h,int n,int m,const double *A,const double *B,const double *d,
    const double *x,const double *g,const double *q,const double *r,const double *qf,
    const double *lo,const double *hi,double price,const double *v,int lower) {
    if(h<1||h>64||n!=12||m!=4||!paces_interval_environment()||
       !bounded(A,h*144,lower?0x1p20:2.)||!bounded(B,h*48,0x1p20)||
       !bounded(d,h*12,0x1p20)||!bounded(x,12,0x1p20)||!bounded(g,12,0x1p20)||
       !bounded(lo,4,0x1p20)||!bounded(hi,4,0x1p20)||!(fabs(price)<=0x1p20)||
       !bounded(v,h*(lower?12:4),0x1p20)) return 0;
    for(int i=0;i<n;i++)
        if(!(q[i]>=0x1p-20&&q[i]<=0x1p20&&qf[i]>=0x1p-20&&qf[i]<=0x1p20)) return 0;
    for(int j=0;j<m;j++) if(!(r[j]>=0x1p-20&&r[j]<=0x1p20)) return 0;
    return 1;
}
#endif

#define PARAMS int h,int n,int m,const double *A,const double *B,const double *d, \
    const double *x0,const double *goal,const double *q,const double *r, \
    const double *qf,const double *umin,const double *umax,double price,const double *v,double *out
#define MODEL h,n,m,A,B,d,x0,goal,q,r,qf,umin,umax,price,v

int paces_four_lower(PARAMS) {
#if defined(__GNUC__) || defined(__clang__)
    if(supported(MODEL,1)) {
        iv total=mul_points(price,(double)h);
        for(int i=0;i<n;i++) {
            total=add(total,weighted_square(sub(point(x0[i]),point(goal[i])),q[i]));
            iv ax=point(0.);
            for(int j=0;j<n;j++) ax=add(ax,mul_points(A[i*n+j],x0[j]));
            total=add(total,mul_point(v[i],ax));
        }
        const lanes rv=read4(r),lov=read4(umin),hiv=read4(umax);
        for(int k=0;k<h;k++) {
            const double *y=v+k*n;
            for(int i=0;i<n;i+=4) total=fold4(total,points(read4(y+i),read4(d+k*n+i)));
            enclosure c=dot_columns(B+k*n*m,m,y,fill(0.));
            total=fold4(total,input_cost(c,rv,lov,hiv));
            if(k) for(int j=0;j<n;j+=4) {
                c=dot_columns(A+k*n*n+j,n,y,-read4(y+j-n));
                total=fold4(total,state_cost(c,read4(goal+j),read4(q+j)));
            }
        }
        for(int j=0;j<n;j+=4)
            total=fold4(total,state_cost(exact(-read4(v+(h-1)*n+j)),read4(goal+j),read4(qf+j)));
        return output(total,out);
    }
#endif
    return paces_paired_lower(MODEL,out);
}

int paces_four_upper(PARAMS) {
#if defined(__GNUC__) || defined(__clang__)
    if(supported(MODEL,0)) {
        for(int k=0;k<h;k++) for(int j=0;j<m;j++)
            if(v[k*m+j]<umin[j]||v[k*m+j]>umax[j]) {
                out[0]=-INFINITY;out[1]=INFINITY;return 3;
            }
        double lo[12],hi[12],nextlo[12],nexthi[12];
        memcpy(lo,x0,sizeof lo); memcpy(hi,x0,sizeof hi);
        iv total=mul_points(price,(double)h);
        for(int k=0;k<h;k++) {
            for(int i=0;i<n;i+=4) {
                enclosure xi={read4(lo+i),read4(hi+i)};
                total=fold4(total,halfsquare(vadd(xi,exact(-read4(goal+i))),read4(q+i)));
            }
            total=fold4(total,halfsquare(exact(read4(v+k*m)),read4(r)));
            for(int i=0;i<n;i+=4) {
                enclosure xnext=exact(read4(d+k*n+i));
                const double *ar=A+(k*n+i)*n,*br=B+(k*n+i)*m;
                for(int j=0;j<n;j++) {
                    lanes a={ar[j],ar[j+n],ar[j+2*n],ar[j+3*n]};
                    enclosure xj={fill(lo[j]),fill(hi[j])};
                    xnext=vadd(xnext,times_point(a,xj));
                }
                for(int j=0;j<m;j++) {
                    lanes b={br[j],br[j+m],br[j+2*m],br[j+3*m]};
                    xnext=vadd(xnext,points(b,fill(v[k*m+j])));
                }
                memcpy(nextlo+i,&xnext.lo,sizeof(lanes)); memcpy(nexthi+i,&xnext.hi,sizeof(lanes));
            }
            memcpy(lo,nextlo,sizeof lo); memcpy(hi,nexthi,sizeof hi);
        }
        for(int i=0;i<n;i+=4) {
            enclosure xi={read4(lo+i),read4(hi+i)};
            total=fold4(total,halfsquare(vadd(xi,exact(-read4(goal+i))),read4(qf+i)));
        }
        return output(total,out);
    }
#endif
    return paces_interval_upper(MODEL,out);
}
