/* Shared prior_forward Gaussian minimum-cost messages, then per-horizon adjoints.
 * Messages propose multipliers only. Both returned bounds explicitly evaluate
 * the original affine Lagrangian; the boxed one minimizes over original boxes.
 * Row-major double arrays, caller-owned workspace, no online allocation. */
#include <math.h>
#include <stddef.h>
#include <string.h>

static int prior_factor(double *a,int n) {
    for(int i=0;i<n;i++) for(int j=0;j<=i;j++) {
        double v=a[i*n+j];
        for(int k=0;k<j;k++) v-=a[i*n+k]*a[j*n+k];
        if(i==j) {if(!(v>0.)||!isfinite(v))return 1;a[i*n+j]=sqrt(v);}
        else a[i*n+j]=v/a[j*n+j];
    }
    return 0;
}
static void prior_solve(const double *a,double *v,int n) {
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)v[i]-=a[i*n+j]*v[j];
        v[i]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)v[i]-=a[j*n+i]*v[j];
        v[i]/=a[i*n+i];
    }
}

/* Each matrix entry keeps the scalar prior_solve's j order; independent columns
 * provide a contiguous SIMD dimension. a and V are disjoint workspace blocks. */
static void prior_solve_columns(const double *restrict a,double *restrict V,int n) {
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)
            for(int c=0;c<n;c++)V[i*n+c]-=a[i*n+j]*V[j*n+c];
        for(int c=0;c<n;c++)V[i*n+c]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)
            for(int c=0;c<n;c++)V[i*n+c]-=a[j*n+i]*V[j*n+c];
        for(int c=0;c<n;c++)V[i*n+c]/=a[i*n+i];
    }
}

size_t prior_ns_forward_workspace_size(int cap,int n,int m) {
    if(cap<1||n<1||m<1)return 0;
    return (size_t)(2*cap+5)*n*n+(size_t)(cap+9)*n+2*(size_t)m;
}

/* One prior_factor and message update per stage shared by all target horizons. */
static int prior_forward(int cap,int n,int m,const double *A,const double *B,const double *d,
    const double *x0,const double *goal,const double *q,const double *r,
    double *C,double *mu,double *L,double *work) {
    double *P=work,*PA=P+n*n,*W=PA+n*n,*H=W+n*n;
    double *qh=H+n*n,*rhs=qh+n,*mean=rhs+n,*v=mean+n;
    memset(C,0,n*n*sizeof(double));memcpy(mu,x0,n*sizeof(double));
    for(int i=0;i<n;i++)qh[i]=sqrt(q[i]);
    for(int k=0;k<cap;k++) {
        const double *ck=C+k*n*n,*Ak=A+k*n*n,*Bk=B+k*n*m,*mk=mu+k*n;
        double *lk=L+k*n*n,*next=C+(k+1)*n*n,*mn=mu+(k+1)*n;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)lk[i*n+j]=(i==j?1.:0.)+qh[i]*ck[i*n+j]*qh[j];
        if(prior_factor(lk,n))return 1;
        for(int i=0;i<n;i++)rhs[i]=qh[i]*(goal[i]-mk[i]);
        prior_solve(lk,rhs,n);
        /* With L L' = I + Q^.5 C Q^.5, the conditioned mean is
         * goal - Q^(-.5) (L L')^-1 Q^.5 (goal-mu).
         * Its covariance is Q^(-.5) [I-(L L')^-1] Q^(-.5).
         * This identity avoids the former C Q^.5 W matrix product. */
        for(int i=0;i<n;i++) mean[i]=goal[i]-rhs[i]/qh[i];
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)W[i*n+j]=(i==j?1.:0.);
        prior_solve_columns(lk,W,n);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)
            P[i*n+j]=((i==j?1.:0.)-W[i*n+j])/(qh[i]*qh[j]);
        /* Symmetrization does not claim an interval enclosure; all witnesses
         * are repriced independently below and bad factors return no bound. */
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)H[i*n+j]=.5*(P[i*n+j]+P[j*n+i]);
        memset(PA,0,n*n*sizeof(double));
        for(int z=0;z<n;z++)for(int i=0;i<n;i++)if(Ak[i*n+z]!=0.)
            for(int j=0;j<n;j++)PA[i*n+j]+=Ak[i*n+z]*H[z*n+j];
        memset(next,0,n*n*sizeof(double));
        for(int z=0;z<n;z++)for(int j=0;j<n;j++)if(Ak[j*n+z]!=0.)
            for(int i=0;i<n;i++)next[i*n+j]+=PA[i*n+z]*Ak[j*n+z];
        for(int i=0;i<n;i++)for(int j=0;j<n;j++) {
            for(int a=0;a<m;a++)next[i*n+j]+=Bk[i*m+a]*Bk[j*m+a]/r[a];
            if(!isfinite(next[i*n+j]))return 1;
        }
        for(int i=0;i<n;i++)for(int j=0;j<i;j++) {
            double value=.5*(next[i*n+j]+next[j*n+i]);next[i*n+j]=next[j*n+i]=value;
        }
        for(int i=0;i<n;i++) {
            mn[i]=d[k*n+i];
            for(int j=0;j<n;j++)mn[i]+=Ak[i*n+j]*mean[j];
            if(!isfinite(mn[i]))return 1;
        }
    }
    return 0;
}

static void prior_dual_pair(int h,int n,int m,const double *A,const double *B,const double *d,
    const double *x0,const double *goal,const double *q,const double *r,const double *qf,
    const double *lo,const double *hi,double price,const double *y,double *U,double *free,double *boxed) {
    double common=price*h,ufree=0.,ubox=0.;
    for(int j=0;j<n;j++) {
        double error=x0[j]-goal[j],ax=0.;common+=.5*q[j]*error*error;
        for(int i=0;i<n;i++)ax+=A[j*n+i]*x0[i];
        common+=y[j]*ax;
    }
    for(int k=0;k<h;k++) {
        for(int i=0;i<n;i++)common+=y[k*n+i]*d[k*n+i];
        for(int a=0;a<m;a++) {
            double c=0.;for(int i=0;i<n;i++)c+=B[(k*n+i)*m+a]*y[k*n+i];
            double u=-c/r[a],v=u<lo[a]?lo[a]:(u>hi[a]?hi[a]:u);
            U[k*m+a]=u;
            ufree+=.5*r[a]*u*u+c*u;ubox+=.5*r[a]*v*v+c*v;
        }
        if(k)for(int j=0;j<n;j++) {
            double c=-y[(k-1)*n+j];
            for(int i=0;i<n;i++)c+=A[(k*n+i)*n+j]*y[k*n+i];
            common+=c*goal[j]-.5*c*c/q[j];
        }
    }
    for(int j=0;j<n;j++) {
        double c=-y[(h-1)*n+j];common+=c*goal[j]-.5*c*c/qf[j];
    }
    *free=isfinite(common+ufree)?common+ufree:-INFINITY;
    *boxed=isfinite(common+ubox)?common+ubox:-INFINITY;
}

int prior_ns_forward_bounds(int cap,int n,int m,int count,const int *horizons,
    const double *A,const double *B,const double *d,const double *x0,const double *goal,
    const double *q,const double *r,const double *qf,const double *lo,const double *hi,double price,
    double *free_lower,double *box_lower,double *controls,double *multipliers,int *status,
    double *workspace,size_t workspace_size) {
    size_t required=prior_ns_forward_workspace_size(cap,n,m);
    if(!required||count<1||workspace_size<required)return 1;
    int stop=0;
    for(int t=0;t<count;t++) {
        if(horizons[t]<1||horizons[t]>cap)return 2;
        if(horizons[t]>stop)stop=horizons[t];
        free_lower[t]=box_lower[t]=-INFINITY;status[t]=1;
    }
    memset(controls,0,(size_t)count*cap*m*sizeof(double));
    memset(multipliers,0,(size_t)count*cap*n*sizeof(double));
    double *C=workspace,*mu=C+(cap+1)*n*n,*L=mu+(cap+1)*n,*work=L+cap*n*n;
    if(prior_forward(stop,n,m,A,B,d,x0,goal,q,r,C,mu,L,work))return 0;
    double *H=work,*rhs=H+n*n,*qh=rhs+n;
    for(int i=0;i<n;i++)qh[i]=sqrt(q[i]);
    for(int t=0;t<count;t++) {
        int h=horizons[t];double *y=multipliers+(size_t)t*cap*n,*U=controls+(size_t)t*cap*m;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)H[i*n+j]=C[(h*n+i)*n+j]+(i==j?1./qf[i]:0.);
        if(prior_factor(H,n)) {status[t]=2;continue;}
        for(int i=0;i<n;i++)rhs[i]=mu[h*n+i]-goal[i];
        prior_solve(H,rhs,n);memcpy(y+(h-1)*n,rhs,n*sizeof(double));
        int failed=0;
        for(int k=h-1;k>0;k--) {
            for(int j=0;j<n;j++) {
                double value=0.;for(int i=0;i<n;i++)value+=A[(k*n+i)*n+j]*y[k*n+i];
                rhs[j]=qh[j]*(mu[k*n+j]-goal[j])+value/qh[j];
            }
            prior_solve(L+k*n*n,rhs,n);
            for(int j=0;j<n;j++)y[(k-1)*n+j]=qh[j]*rhs[j];
        }
        for(int k=0;k<h*n;k++)if(!isfinite(y[k]))failed=1;
        if(failed) {status[t]=3;continue;}
        prior_dual_pair(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,U,free_lower+t,box_lower+t);
        status[t]=0;
        for(int k=0;k<h*m;k++)if(!isfinite(U[k]))status[t]=3;
        if(status[t])free_lower[t]=box_lower[t]=-INFINITY;
    }
    return 0;
}

/* Shared fast_forward Gaussian minimum-cost messages, then per-horizon adjoints.
 * Messages propose multipliers only. Both returned bounds explicitly evaluate
 * the original affine Lagrangian; the boxed one minimizes over original boxes.
 * Row-major double arrays, caller-owned workspace, no online allocation. */
#include <math.h>
#include <stddef.h>
#include <string.h>

/* The inverse of L L' and the propagated covariance are symmetric in real
 * arithmetic. These routines compute a triangle and reflect it for proposals
 * only. Canonical costs, feasible upper endpoints and verified dual lower
 * endpoints never use a covariance entry as proof. */
static void proposal_inverse(const double *restrict a,double *restrict v) {
    const int n=12;
    double inverse[12], lower[144];
    for(int i=0;i<n;i++)inverse[i]=1./a[i*n+i];
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)
            for(int c=0;c<=j;c++) v[i*n+c]-=a[i*n+j]*v[j*n+c];
        for(int c=0;c<=i;c++) v[i*n+c]*=inverse[i];
    }
    memcpy(lower,v,sizeof lower);
    for(int i=0;i<n;i++)for(int j=0;j<=i;j++) {
        double value=0.;
        for(int k=i;k<n;k++) value+=lower[k*n+i]*lower[k*n+j];
        v[i*n+j]=v[j*n+i]=value;
    }
}

static int proposal_covariance(double *next,const double *pa,const double *a,
                               const double *b,const double *r) {
    const int n=12,m=4;
    for(int i=0;i<n;i++) for(int j=0;j<=i;j++) {
        double value=0.;
        for(int z=0;z<n;z++) value+=pa[i*n+z]*a[j*n+z];
        for(int motor=0;motor<m;motor++) value+=b[i*m+motor]*b[j*m+motor]/r[motor];
        if(!isfinite(value)) return 1;
        next[i*n+j]=next[j*n+i]=value;
    }
    return 0;
}

static int fast_factor(double *a,int n_argument) {const int n=12;
    for(int i=0;i<n;i++) for(int j=0;j<=i;j++) {
        double v=a[i*n+j];
        for(int k=0;k<j;k++) v-=a[i*n+k]*a[j*n+k];
        if(i==j) {if(!(v>0.)||!isfinite(v))return 1;a[i*n+j]=sqrt(v);}
        else a[i*n+j]=v/a[j*n+j];
    }
    return 0;
}
static void fast_solve(const double *a,double *v,int n_argument) {const int n=12;
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)v[i]-=a[i*n+j]*v[j];
        v[i]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)v[i]-=a[j*n+i]*v[j];
        v[i]/=a[i*n+i];
    }
}

/* Each matrix entry keeps the scalar fast_solve's j order; independent columns
 * provide a contiguous SIMD dimension. a and V are disjoint workspace blocks. */
static void fast_solve_columns(const double *restrict a,double *restrict V,int n_argument) {const int n=12;
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)
            for(int c=0;c<n;c++)V[i*n+c]-=a[i*n+j]*V[j*n+c];
        for(int c=0;c<n;c++)V[i*n+c]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)
            for(int c=0;c<n;c++)V[i*n+c]-=a[j*n+i]*V[j*n+c];
        for(int c=0;c<n;c++)V[i*n+c]/=a[i*n+i];
    }
}

size_t fast_ns_forward_workspace_size(int cap,int n,int m) {
    if(cap<1||n<1||m<1)return 0;
    return (size_t)(2*cap+5)*n*n+(size_t)(cap+9)*n+2*(size_t)m;
}

/* One fast_factor and message update per stage shared by all target horizons. */
static int fast_forward(int cap,int n_argument,int m_argument,const double *A,const double *B,const double *d,
    const double *x0,const double *goal,const double *q,const double *r,
    double *C,double *mu,double *L,double *work) {const int n=12;const int m=4;
    double *P=work,*PA=P+n*n,*W=PA+n*n,*H=W+n*n;
    double *qh=H+n*n,*rhs=qh+n,*mean=rhs+n,*v=mean+n;
    memset(C,0,n*n*sizeof(double));memcpy(mu,x0,n*sizeof(double));
    double inverse_qh[12];for(int i=0;i<n;i++){qh[i]=sqrt(q[i]);inverse_qh[i]=1./qh[i];}
    for(int k=0;k<cap;k++) {
        const double *ck=C+k*n*n,*Ak=A+k*n*n,*Bk=B+k*n*m,*mk=mu+k*n;
        double *lk=L+k*n*n,*next=C+(k+1)*n*n,*mn=mu+(k+1)*n;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)lk[i*n+j]=(i==j?1.:0.)+qh[i]*ck[i*n+j]*qh[j];
        if(fast_factor(lk,n))return 1;
        for(int i=0;i<n;i++)rhs[i]=qh[i]*(goal[i]-mk[i]);
        fast_solve(lk,rhs,n);
        /* With L L' = I + Q^.5 C Q^.5, the conditioned mean is
         * goal - Q^(-.5) (L L')^-1 Q^.5 (goal-mu).
         * Its covariance is Q^(-.5) [I-(L L')^-1] Q^(-.5).
         * This identity avoids the former C Q^.5 W matrix product. */
        for(int i=0;i<n;i++) mean[i]=goal[i]-rhs[i]/qh[i];
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)W[i*n+j]=(i==j?1.:0.);
        proposal_inverse(lk,W);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)
            P[i*n+j]=((i==j?1.:0.)-W[i*n+j])*inverse_qh[i]*inverse_qh[j];
        /* Symmetrization does not claim an interval enclosure; all witnesses
         * are repriced independently below and bad factors return no bound. */
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)H[i*n+j]=.5*(P[i*n+j]+P[j*n+i]);
        memset(PA,0,n*n*sizeof(double));
        for(int z=0;z<n;z++)for(int i=0;i<n;i++)if(Ak[i*n+z]!=0.)
            for(int j=0;j<n;j++)PA[i*n+j]+=Ak[i*n+z]*H[z*n+j];
        if(proposal_covariance(next,PA,Ak,Bk,r))return 1;
        for(int i=0;i<n;i++) {
            mn[i]=d[k*n+i];
            for(int j=0;j<n;j++)mn[i]+=Ak[i*n+j]*mean[j];
            if(!isfinite(mn[i]))return 1;
        }
    }
    return 0;
}

static void fast_dual_pair(int h,int n_argument,int m_argument,const double *A,const double *B,const double *d,
    const double *x0,const double *goal,const double *q,const double *r,const double *qf,
    const double *lo,const double *hi,double price,const double *y,double *U,double *free,double *boxed) {const int n=12;const int m=4;
    double common=price*h,ufree=0.,ubox=0.;
    for(int j=0;j<n;j++) {
        double error=x0[j]-goal[j],ax=0.;common+=.5*q[j]*error*error;
        for(int i=0;i<n;i++)ax+=A[j*n+i]*x0[i];
        common+=y[j]*ax;
    }
    for(int k=0;k<h;k++) {
        for(int i=0;i<n;i++)common+=y[k*n+i]*d[k*n+i];
        for(int a=0;a<m;a++) {
            double c=0.;for(int i=0;i<n;i++)c+=B[(k*n+i)*m+a]*y[k*n+i];
            double u=-c/r[a],v=u<lo[a]?lo[a]:(u>hi[a]?hi[a]:u);
            U[k*m+a]=u;
            ufree+=.5*r[a]*u*u+c*u;ubox+=.5*r[a]*v*v+c*v;
        }
        if(k)for(int j=0;j<n;j++) {
            double c=-y[(k-1)*n+j];
            for(int i=0;i<n;i++)c+=A[(k*n+i)*n+j]*y[k*n+i];
            common+=c*goal[j]-.5*c*c/q[j];
        }
    }
    for(int j=0;j<n;j++) {
        double c=-y[(h-1)*n+j];common+=c*goal[j]-.5*c*c/qf[j];
    }
    *free=isfinite(common+ufree)?common+ufree:-INFINITY;
    *boxed=isfinite(common+ubox)?common+ubox:-INFINITY;
}

int fast_ns_forward_bounds(int cap,int n_argument,int m_argument,int count,const int *horizons,
    const double *A,const double *B,const double *d,const double *x0,const double *goal,
    const double *q,const double *r,const double *qf,const double *lo,const double *hi,double price,
    double *free_lower,double *box_lower,double *controls,double *multipliers,int *status,
    double *workspace,size_t workspace_size) {const int n=12;const int m=4;
    size_t required=fast_ns_forward_workspace_size(cap,n,m);
    if(!required||count<1||workspace_size<required)return 1;
    int stop=0;
    for(int t=0;t<count;t++) {
        if(horizons[t]<1||horizons[t]>cap)return 2;
        if(horizons[t]>stop)stop=horizons[t];
        free_lower[t]=box_lower[t]=-INFINITY;status[t]=1;
    }
    memset(controls,0,(size_t)count*cap*m*sizeof(double));
    memset(multipliers,0,(size_t)count*cap*n*sizeof(double));
    double *C=workspace,*mu=C+(cap+1)*n*n,*L=mu+(cap+1)*n,*work=L+cap*n*n;
    if(fast_forward(stop,n,m,A,B,d,x0,goal,q,r,C,mu,L,work))return 0;
    double *H=work,*rhs=H+n*n,*qh=rhs+n;
    for(int i=0;i<n;i++)qh[i]=sqrt(q[i]);
    /* At each stage compact the live horizon targets before solving their
     * independent adjoints. Every column keeps its original row and ordered
     * subtraction/division sequence. Ended columns require no arithmetic. */
    double batch[12][8];
    int target[8];
    for(int t=0;t<count;t++) {
        int h=horizons[t];
        double *y=multipliers+(size_t)t*cap*n;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)
            H[i*n+j]=C[(h*n+i)*n+j]+(i==j?1./qf[i]:0.);
        if(fast_factor(H,n)) {status[t]=2;continue;}
        for(int i=0;i<n;i++)rhs[i]=mu[h*n+i]-goal[i];
        fast_solve(H,rhs,n);
        memcpy(y+(h-1)*n,rhs,n*sizeof(double));
        status[t]=0;
    }
    for(int k=stop-1;k>0;k--) {
        int active=0;
        for(int t=0;t<count;t++)
            if(status[t]==0 && k<horizons[t]) target[active++]=t;
        if(!active) continue;
        memset(batch,0,sizeof batch);
        for(int j=0;j<n;j++) {
            for(int i=0;i<n;i++) {
                const double a=A[(k*n+i)*n+j];
                for(int column=0;column<active;column++)
                    batch[j][column]+=a*multipliers[((size_t)target[column]*cap+k)*n+i];
            }
            for(int column=0;column<active;column++)
                batch[j][column]=qh[j]*(mu[k*n+j]-goal[j])+batch[j][column]/qh[j];
        }
        const double *lk=L+k*n*n;
        for(int i=0;i<n;i++) {
            for(int j=0;j<i;j++)
                for(int column=0;column<active;column++)
                    batch[i][column]-=lk[i*n+j]*batch[j][column];
            for(int column=0;column<active;column++) batch[i][column]/=lk[i*n+i];
        }
        for(int i=n-1;i>=0;i--) {
            for(int j=i+1;j<n;j++)
                for(int column=0;column<active;column++)
                    batch[i][column]-=lk[j*n+i]*batch[j][column];
            for(int column=0;column<active;column++) batch[i][column]/=lk[i*n+i];
        }
        for(int j=0;j<n;j++)for(int column=0;column<active;column++)
            multipliers[((size_t)target[column]*cap+k-1)*n+j]=qh[j]*batch[j][column];
    }
    for(int t=0;t<count;t++) {
        if(status[t]) continue;
        int h=horizons[t];
        double *y=multipliers+(size_t)t*cap*n,*U=controls+(size_t)t*cap*m;
        int failed=0;
        for(int k=0;k<h*n;k++) if(!isfinite(y[k])) failed=1;
        if(failed) {status[t]=3;continue;}
        fast_dual_pair(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,U,free_lower+t,box_lower+t);
        for(int k=0;k<h*m;k++) if(!isfinite(U[k])) status[t]=3;
        if(status[t]) free_lower[t]=box_lower[t]=-INFINITY;
    }
    return 0;
}

int ns_forward_bounds(int cap,int n,int m,int count,const int *horizons,
    const double *A,const double *B,const double *d,const double *x0,const double *goal,
    const double *q,const double *r,const double *qf,const double *lo,const double *hi,double price,
    double *free_lower,double *box_lower,double *controls,double *multipliers,int *status,
    double *workspace,size_t workspace_size) {
    if(n!=12 || m!=4 || count>8) return prior_ns_forward_bounds(cap,n,m,count,horizons,A,B,d,x0,goal,q,r,qf,lo,hi,price,free_lower,box_lower,controls,multipliers,status,workspace,workspace_size);
    int result=fast_ns_forward_bounds(cap,n,m,count,horizons,A,B,d,x0,goal,q,r,qf,lo,hi,price,free_lower,box_lower,controls,multipliers,status,workspace,workspace_size);
    if(result) return prior_ns_forward_bounds(cap,n,m,count,horizons,A,B,d,x0,goal,q,r,qf,lo,hi,price,free_lower,box_lower,controls,multipliers,status,workspace,workspace_size);
    for(int t=0;t<count;t++) if(status[t]) return prior_ns_forward_bounds(cap,n,m,count,horizons,A,B,d,x0,goal,q,r,qf,lo,hi,price,free_lower,box_lower,controls,multipliers,status,workspace,workspace_size);
    return 0;
}
