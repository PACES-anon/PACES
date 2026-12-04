/* Small dense Riccati proposals; all reported bounds reprice a Lagrangian.
 * No nonlinear relaxation is asserted. Arrays are row-major double precision.
 * A failed proposal never supplies an exclusion certificate. */
#include <math.h>
#include <stddef.h>
#include <string.h>

static double dot(const double *a, const double *b, int n) {
    double out=0.; for (int i=0;i<n;i++) out+=a[i]*b[i]; return out;
}
static double clip(double v, double lo, double hi) {
    return v<lo?lo:(v>hi?hi:v);
}

/* Cholesky solve of a small positive-definite input Hessian. */
static int factor(double *a, int n) {
    for (int i=0;i<n;i++) for (int j=0;j<=i;j++) {
        double v=a[i*n+j];
        for (int k=0;k<j;k++) v-=a[i*n+k]*a[j*n+k];
        if (i==j) {
            if (!(v>0.) || !isfinite(v)) return 1;
            a[i*n+j]=sqrt(v);
        } else a[i*n+j]=v/a[j*n+j];
    }
    return 0;
}
static void triangular(const double *a, double *b, int n) {
    for (int i=0;i<n;i++) {
        for (int j=0;j<i;j++) b[i]-=a[i*n+j]*b[j];
        b[i]/=a[i*n+i];
    }
    for (int i=n-1;i>=0;i--) {
        for (int j=i+1;j<n;j++) b[i]-=a[j*n+i]*b[j];
        b[i]/=a[i*n+i];
    }
}

/* Equality-face LQR. face=-1/0/+1 fixes lower/free/upper input components.
 * Work and output buffers are provided by the caller; no per-horizon malloc. */
static int riccati(int h,int n,int m,const double *A,const double *B,const double *d,
    const double *x0,const double *goal,const double *q,const double *r,const double *qf,
    const double *lo,const double *hi,const int *face,
    double *X,double *U,double *K,double *offset,double *work,int *free_ids) {
    double *P=work, *Pnew=P+n*n, *PA=Pnew+n*n, *G=PA+n*n;
    double *H=G+m*n, *p=H+m*m, *pnew=p+n, *e=pnew+n;
    double *v=e+n, *rhs=v+n, *l=rhs+m, *Bfree=l+m,*PB=Bfree+n*m;
    memset(P,0,n*n*sizeof(double)); memset(p,0,n*sizeof(double));
    for(int i=0;i<n;i++) P[i*n+i]=qf[i];
    for(int k=h-1;k>=0;k--) {
        const double *Ak=A+k*n*n,*Bk=B+k*n*m;
        double *Kk=K+k*m*n,*ok=offset+k*m;
        memset(Kk,0,m*n*sizeof(double)); memset(ok,0,m*sizeof(double));
        int nf=0;
        for(int a=0;a<m;a++) {
            if(face && face[k*m+a]) ok[a]=face[k*m+a]<0?lo[a]:hi[a];
            else free_ids[nf++]=a;
        }
        for(int i=0;i<n;i++) {
            e[i]=d[k*n+i]-goal[i];
            for(int j=0;j<n;j++) e[i]+=Ak[i*n+j]*goal[j];
            for(int a=0;a<m;a++) e[i]+=Bk[i*m+a]*ok[a];
            for(int a=0;a<nf;a++) Bfree[i*nf+a]=Bk[i*m+free_ids[a]];
        }
        memset(PA,0,n*n*sizeof(double));
        memset(PB,0,n*nf*sizeof(double));
        /* The exact 12-state Euler Jacobian is sparse. Skipping actual zeros
         * changes no mathematical model; no thresholding is used here. */
        for(int z=0;z<n;z++) {
            for(int j=0;j<n;j++) if(Ak[z*n+j]!=0.)
                for(int i=0;i<n;i++) PA[i*n+j]+=P[i*n+z]*Ak[z*n+j];
            for(int a=0;a<nf;a++) if(Bfree[z*nf+a]!=0.)
                for(int i=0;i<n;i++) PB[i*nf+a]+=P[i*n+z]*Bfree[z*nf+a];
        }
        for(int i=0;i<n;i++) {
            v[i]=p[i];
            for(int j=0;j<n;j++) v[i]+=P[i*n+j]*e[j];
        }
        for(int a=0;a<nf;a++) {
            l[a]=0.;
            for(int i=0;i<n;i++) l[a]+=Bfree[i*nf+a]*v[i];
            for(int j=0;j<n;j++) {
                G[a*n+j]=0.;
                for(int i=0;i<n;i++) G[a*n+j]+=Bfree[i*nf+a]*PA[i*n+j];
            }
            for(int b=0;b<nf;b++) {
                double s=(a==b?r[free_ids[a]]:0.);
                for(int i=0;i<n;i++) s+=Bfree[i*nf+a]*PB[i*nf+b];
                H[a*nf+b]=s;
            }
        }
        if(nf && factor(H,nf)) return 1;
        for(int j=0;j<n;j++) {
            for(int a=0;a<nf;a++) rhs[a]=G[a*n+j];
            triangular(H,rhs,nf);
            for(int a=0;a<nf;a++) Kk[free_ids[a]*n+j]=-rhs[a];
        }
        for(int a=0;a<nf;a++) rhs[a]=l[a];
        triangular(H,rhs,nf);
        for(int a=0;a<nf;a++) ok[free_ids[a]]=-rhs[a];
        memset(Pnew,0,n*n*sizeof(double));
        for(int i=0;i<n;i++) Pnew[i*n+i]=q[i];
        for(int z=0;z<n;z++) for(int i=0;i<n;i++) if(Ak[z*n+i]!=0.)
            for(int j=0;j<n;j++) Pnew[i*n+j]+=Ak[z*n+i]*PA[z*n+j];
        for(int i=0;i<n;i++) {
            pnew[i]=0.;
            for(int z=0;z<n;z++) pnew[i]+=Ak[z*n+i]*v[z];
            for(int a=0;a<nf;a++) pnew[i]+=G[a*n+i]*ok[free_ids[a]];
            for(int j=0;j<n;j++) {
                double value=Pnew[i*n+j];
                for(int a=0;a<nf;a++) value+=G[a*n+i]*Kk[free_ids[a]*n+j];
                if(!isfinite(value)) return 1;
                Pnew[i*n+j]=value;
            }
        }
        for(int i=0;i<n;i++) for(int j=0;j<n;j++)
            P[i*n+j]=.5*(Pnew[i*n+j]+Pnew[j*n+i]);
        memcpy(p,pnew,n*sizeof(double));
    }
    memcpy(X,x0,n*sizeof(double));
    for(int k=0;k<h;k++) {
        for(int a=0;a<m;a++) {
            double value=offset[k*m+a];
            for(int j=0;j<n;j++) value+=K[(k*m+a)*n+j]*(X[k*n+j]-goal[j]);
            if(!isfinite(value)) return 1;
            U[k*m+a]=value;
        }
        for(int i=0;i<n;i++) {
            double value=d[k*n+i];
            for(int j=0;j<n;j++) value+=A[(k*n+i)*n+j]*X[k*n+j];
            for(int a=0;a<m;a++) value+=B[(k*n+i)*m+a]*U[k*m+a];
            if(!isfinite(value)) return 1;
            X[(k+1)*n+i]=value;
        }
    }
    return 0;
}

static void adjoint(int h,int n,const double *A,const double *X,const double *goal,
                    const double *q,const double *qf,double *y) {
    for(int j=0;j<n;j++) y[(h-1)*n+j]=qf[j]*(X[h*n+j]-goal[j]);
    for(int k=h-1;k>0;k--) for(int j=0;j<n;j++) {
        double value=q[j]*(X[k*n+j]-goal[j]);
        for(int i=0;i<n;i++) value+=A[(k*n+i)*n+j]*y[k*n+i];
        y[(k-1)*n+j]=value;
    }
}

static double dual(int h,int n,int m,const double *A,const double *B,const double *d,
    const double *x0,const double *goal,const double *q,const double *r,const double *qf,
    const double *lo,const double *hi,double price,const double *y,int boxed) {
    double value=price*h;
    for(int j=0;j<n;j++) {
        double error=x0[j]-goal[j],ax=0.;
        value+=.5*q[j]*error*error;
        for(int i=0;i<n;i++) ax+=A[j*n+i]*x0[i];
        value+=y[j]*ax;
    }
    for(int k=0;k<h;k++) {
        value+=dot(y+k*n,d+k*n,n);
        for(int a=0;a<m;a++) {
            double c=0.; for(int i=0;i<n;i++) c+=B[(k*n+i)*m+a]*y[k*n+i];
            double u=-c/r[a]; if(boxed) u=clip(u,lo[a],hi[a]);
            value+=.5*r[a]*u*u+c*u;
        }
        if(k) for(int j=0;j<n;j++) {
            double c=-y[(k-1)*n+j];
            for(int i=0;i<n;i++) c+=A[(k*n+i)*n+j]*y[k*n+i];
            value+=c*goal[j]-.5*c*c/q[j];
        }
    }
    for(int j=0;j<n;j++) {
        double c=-y[(h-1)*n+j]; value+=c*goal[j]-.5*c*c/qf[j];
    }
    return isfinite(value)?value:-INFINITY;
}

/* Status bit 1: unconstrained proposal failed; bit 2: a face proposal failed.
 * Both lower-bound outputs then retain only successfully evaluated witnesses. */
int ns_riccati_bounds(int cap,int n,int m,int count,const int *horizons,
    const double *A,const double *B,const double *d,const double *x0,const double *goal,
    const double *q,const double *r,const double *qf,const double *lo,const double *hi,
    double price,int seed_len,const double *seed,int passes,double face_tol,double cutoff,
    const int *free_cached,double *free_controls,
    double *free_lower,double *box_lower,double *face_lower,int *status,int *face_count,
    int *riccati_solves,int *riccati_stages,
    double *workspace,size_t workspace_size,int *iworkspace,size_t iworkspace_size) {
    size_t required=(size_t)(cap+1)*n+(size_t)cap*m+(size_t)cap*m*n+
        (size_t)cap*m+(size_t)cap*n+3*n*n+3*m*n+m*m+4*n+3*m;
    if(cap<1||n<1||m<1||count<1||passes<0||workspace_size<required||
        iworkspace_size<(size_t)cap*m+m) return 1;
    double *X=workspace,*U=X+(cap+1)*n,*K=U+cap*m,*offset=K+cap*m*n;
    double *y=offset+cap*m,*work=y+cap*n;
    int *faces=iworkspace,*free_ids=faces+cap*m;
    for(int target=0;target<count;target++) {
        int h=horizons[target];
        face_lower[target]=-INFINITY;
        status[target]=face_count[target]=0;
        riccati_solves[target]=riccati_stages[target]=0;
        if(h<1||h>cap) return 2;
        if(free_cached[target]) {
            memcpy(U,free_controls+(size_t)target*cap*m,h*m*sizeof(double));
        } else {
            free_lower[target]=box_lower[target]=-INFINITY;
            riccati_solves[target]++; riccati_stages[target]+=h;
            if(riccati(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,NULL,X,U,K,offset,work,free_ids)) {
                status[target]|=1; continue;
            }
            adjoint(h,n,A,X,goal,q,qf,y);
            free_lower[target]=dual(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,0);
            box_lower[target]=dual(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,1);
            memcpy(free_controls+(size_t)target*cap*m,U,h*m*sizeof(double));
        }
        for(int k=0;k<h;k++) for(int a=0;a<m;a++) {
            int face=U[k*m+a]<lo[a]?-1:(U[k*m+a]>hi[a]?1:0);
            if(k<seed_len) {
                double u=seed[k*m+a];
                /* A solved source's interior motor is an explicit free-face
                 * proposal. Do not union it with a conflicting free-LQR face;
                 * new target violations can be added in the refinement pass. */
                face=0;
                if(u>=hi[a]-face_tol) face=1;
                else if(u<=lo[a]+face_tol) face=-1;
            }
            faces[k*m+a]=face;
        }
        for(int pass=0;pass<passes;pass++) {
            int active=0;
            for(int k=0;k<h*m;k++) active+=(faces[k]!=0);
            if(!active) break;
            if(active>face_count[target]) face_count[target]=active;
            riccati_solves[target]++; riccati_stages[target]+=h;
            if(riccati(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,faces,X,U,K,offset,work,free_ids)) {
                status[target]|=2; break;
            }
            adjoint(h,n,A,X,goal,q,qf,y);
            double value=dual(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,1);
            if(value>face_lower[target]) face_lower[target]=value;
            /* A stronger witness is unnecessary once this target is already
             * excluded by the same guarded scalar used by the caller.  Infinity
             * is only an OFF switch, never an infeasibility certificate. */
            if(isfinite(value) && isfinite(cutoff) &&
               value-1e-10*fmax(1.,fabs(value))>cutoff) break;
            int changed=0;
            for(int k=0;k<h;k++) for(int a=0;a<m;a++) {
                int old=faces[k*m+a],now=old;
                double u=U[k*m+a],gradient=r[a]*u;
                for(int i=0;i<n;i++) gradient+=B[(k*n+i)*m+a]*y[k*n+i];
                if((old>0&&gradient>1e-9)||(old<0&&gradient< -1e-9)) now=0;
                if(!old) now=u<lo[a]?-1:(u>hi[a]?1:0);
                changed+=(old!=now); faces[k*m+a]=now;
            }
            if(!changed) break;
        }
    }
    return 0;
}
