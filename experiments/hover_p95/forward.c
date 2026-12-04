/* The inverse of L L' and the propagated covariance are symmetric in real
 * arithmetic. These routines compute a triangle and reflect it for proposals
 * only. Canonical costs, feasible upper endpoints and verified dual lower
 * endpoints never use a covariance entry as proof. */
static void proposal_inverse(const double *restrict a,double *restrict v) {
    const int n=12;
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)
            for(int c=0;c<=j;c++) v[i*n+c]-=a[i*n+j]*v[j*n+c];
        for(int c=0;c<=i;c++) v[i*n+c]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)
            for(int c=0;c<=i;c++) v[i*n+c]-=a[j*n+i]*v[j*n+c];
        for(int c=0;c<=i;c++) v[i*n+c]/=a[i*n+i];
    }
    for(int i=0;i<n;i++)
        for(int j=i+1;j<n;j++) v[i*n+j]=v[j*n+i];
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
