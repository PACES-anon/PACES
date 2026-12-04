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
