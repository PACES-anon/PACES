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
        if(factor(H,n)) {status[t]=2;continue;}
        for(int i=0;i<n;i++)rhs[i]=mu[h*n+i]-goal[i];
        solve(H,rhs,n);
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
        dual_pair(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,U,free_lower+t,box_lower+t);
        for(int k=0;k<h*m;k++) if(!isfinite(U[k])) status[t]=3;
        if(status[t]) free_lower[t]=box_lower[t]=-INFINITY;
    }
