/* Arbitrary trajectory adjoints, repriced on the original affine motor-box QP.
 * The proposed X need not be feasible.  No Cholesky/Riccati factors are built.
 * All arithmetic is double precision; the Python wrapper applies the empirical
 * downward guard also used by the previous certificate, not interval rounding.
 */
#include <stddef.h>
#include <math.h>
#include <string.h>

size_t hp_adjoint_workspace_size(int cap, int n, int m) {
    if (cap < 1 || n < 1 || m < 1) return 0;
    return (size_t)(2*cap+1)*n + m;
}

int hp_adjoint_bounds(int cap, int n, int m, int count, const int *hs,
    const double *A, const double *B, const double *d, const double *x0,
    const double *goal, const double *q, const double *r, const double *qf,
    const double *umin, const double *umax, double price, int source_horizon,
    const double *source_states, const double *gain, double *values,
    int *status, double *work, size_t work_size) {
    if (cap < 1 || n < 1 || m < 1 || count < 1 || source_horizon < 0 ||
        source_horizon > cap || work_size < hp_adjoint_workspace_size(cap,n,m)) return 1;
    int end = 0;
    for (int a=0; a<count; ++a) {
        if (hs[a] < 1 || hs[a] > cap) return 2;
        if (hs[a] > end) end = hs[a];
    }
    double *X=work, *Y=X+(size_t)(cap+1)*n, *u=Y+(size_t)cap*n;
    int copied = source_horizon < end ? source_horizon : end;
    memcpy(X,source_states,(size_t)(copied+1)*n*sizeof(double));
    for (int k=copied; k<end; ++k) {
        for (int j=0; j<m; ++j) {
            double v=0.;
            for (int i=0; i<n; ++i) v-=gain[j*n+i]*(X[k*n+i]-goal[i]);
            u[j]=fmax(umin[j],fmin(umax[j],v));
        }
        for (int i=0; i<n; ++i) {
            double v=d[k*n+i];
            for (int j=0; j<n; ++j) v+=A[((size_t)k*n+i)*n+j]*X[k*n+j];
            for (int j=0; j<m; ++j) v+=B[((size_t)k*n+i)*m+j]*u[j];
            X[(k+1)*n+i]=v;
        }
    }
    for (int a=0; a<count; ++a) {
        int h=hs[a];
        status[a]=0;
        for (int i=0; i<n; ++i) Y[(h-1)*n+i]=qf[i]*(X[h*n+i]-goal[i]);
        for (int k=h-1; k>0; --k) {
            for (int j=0; j<n; ++j) {
                double v=q[j]*(X[k*n+j]-goal[j]);
                for (int i=0; i<n; ++i) v+=A[((size_t)k*n+i)*n+j]*Y[k*n+i];
                Y[(k-1)*n+j]=v;
            }
        }
        double value=price*h;
        for (int i=0; i<n; ++i) {
            double initial_error=x0[i]-goal[i];
            value+=.5*q[i]*initial_error*initial_error;
            double ax=0.;
            for (int j=0; j<n; ++j) ax+=A[i*n+j]*x0[j];
            value+=Y[i]*ax;
        }
        for (int k=0; k<h; ++k) {
            for (int i=0; i<n; ++i) value+=Y[k*n+i]*d[k*n+i];
            for (int j=0; j<m; ++j) {
                double linear=0.;
                for (int i=0; i<n; ++i) linear+=B[((size_t)k*n+i)*m+j]*Y[k*n+i];
                double best=fmax(umin[j],fmin(umax[j],-linear/r[j]));
                value+=.5*r[j]*best*best+linear*best;
            }
            if (k) for (int j=0; j<n; ++j) {
                double c=-Y[(k-1)*n+j];
                for (int i=0; i<n; ++i) c+=A[((size_t)k*n+i)*n+j]*Y[k*n+i];
                value+=c*goal[j]-.5*c*c/q[j];
            }
        }
        for (int i=0; i<n; ++i) {
            double y=Y[(h-1)*n+i];
            value-=y*goal[i]+.5*y*y/qf[i];
        }
        if (!isfinite(value)) {value=-INFINITY; status[a]=1;}
        values[a]=value;
    }
    return 0;
}
