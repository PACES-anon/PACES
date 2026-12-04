/* Shared forward Gaussian minimum-cost messages, then per-horizon adjoints.
 * Messages propose multipliers only. Both returned bounds explicitly evaluate
 * the original affine Lagrangian; the boxed one minimizes over original boxes.
 * Row-major double arrays, caller-owned workspace, no online allocation. */
#include <math.h>
#include <stddef.h>
#include <string.h>

static int factor(double *a,int n) {
    for(int i=0;i<n;i++) for(int j=0;j<=i;j++) {
        double v=a[i*n+j];
        for(int k=0;k<j;k++) v-=a[i*n+k]*a[j*n+k];
        if(i==j) {if(!(v>0.)||!isfinite(v))return 1;a[i*n+j]=sqrt(v);}
        else a[i*n+j]=v/a[j*n+j];
    }
    return 0;
}
static void solve(const double *a,double *v,int n) {
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)v[i]-=a[i*n+j]*v[j];
        v[i]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)v[i]-=a[j*n+i]*v[j];
        v[i]/=a[i*n+i];
    }
}
size_t ns_forward_workspace_size(int cap,int n,int m) {
    if(cap<1||n<1||m<1)return 0;
    return (size_t)(2*cap+5)*n*n+(size_t)(cap+9)*n+2*(size_t)m;
}

/* One factor and message update per stage shared by all target horizons. */
static int forward(int cap,int n,int m,const double *A,const double *B,const double *d,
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
        if(factor(lk,n))return 1;
        for(int i=0;i<n;i++)rhs[i]=qh[i]*(goal[i]-mk[i]);
        solve(lk,rhs,n);
        for(int i=0;i<n;i++) {
            mean[i]=mk[i];
            for(int j=0;j<n;j++)mean[i]+=ck[i*n+j]*qh[j]*rhs[j];
        }
        /* W = (I + Q^.5 C Q^.5)^-1 Q^.5 C. */
        for(int j=0;j<n;j++) {
            for(int i=0;i<n;i++)v[i]=qh[i]*ck[i*n+j];
            solve(lk,v,n);
            for(int i=0;i<n;i++)W[i*n+j]=v[i];
        }
        for(int i=0;i<n;i++)for(int j=0;j<n;j++) {
            double value=ck[i*n+j];
            for(int z=0;z<n;z++)value-=ck[i*n+z]*qh[z]*W[z*n+j];
            P[i*n+j]=value;
        }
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

static void dual_pair(int h,int n,int m,const double *A,const double *B,const double *d,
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

int ns_forward_bounds(int cap,int n,int m,int count,const int *horizons,
    const double *A,const double *B,const double *d,const double *x0,const double *goal,
    const double *q,const double *r,const double *qf,const double *lo,const double *hi,double price,
    double *free_lower,double *box_lower,double *controls,double *multipliers,int *status,
    double *workspace,size_t workspace_size) {
    size_t required=ns_forward_workspace_size(cap,n,m);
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
    if(forward(stop,n,m,A,B,d,x0,goal,q,r,C,mu,L,work))return 0;
    double *H=work,*rhs=H+n*n,*qh=rhs+n;
    for(int i=0;i<n;i++)qh[i]=sqrt(q[i]);
    for(int t=0;t<count;t++) {
        int h=horizons[t];double *y=multipliers+(size_t)t*cap*n,*U=controls+(size_t)t*cap*m;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)H[i*n+j]=C[(h*n+i)*n+j]+(i==j?1./qf[i]:0.);
        if(factor(H,n)) {status[t]=2;continue;}
        for(int i=0;i<n;i++)rhs[i]=mu[h*n+i]-goal[i];
        solve(H,rhs,n);memcpy(y+(h-1)*n,rhs,n*sizeof(double));
        int failed=0;
        for(int k=h-1;k>0;k--) {
            for(int j=0;j<n;j++) {
                double value=0.;for(int i=0;i<n;i++)value+=A[(k*n+i)*n+j]*y[k*n+i];
                rhs[j]=qh[j]*(mu[k*n+j]-goal[j])+value/qh[j];
            }
            solve(L+k*n*n,rhs,n);
            for(int j=0;j<n;j++)y[(k-1)*n+j]=qh[j]*rhs[j];
        }
        for(int k=0;k<h*n;k++)if(!isfinite(y[k]))failed=1;
        if(failed) {status[t]=3;continue;}
        dual_pair(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,U,free_lower+t,box_lower+t);
        status[t]=0;
        for(int k=0;k<h*m;k++)if(!isfinite(U[k]))status[t]=3;
        if(status[t])free_lower[t]=box_lower[t]=-INFINITY;
    }
    return 0;
}
