/* Equality-face forward proposals. The restricted-primal objective is never
 * used as a bound. Each costate is repriced by the unchanged original-box dual.
 * Inputs and floating-point guards are the original frozen values. */
size_t sf_extra_workspace_size(int cap,int n,int m,int count) {
    if(cap<1||n<1||m<1||count<1)return 0;
    return (size_t)cap*n*m+(size_t)cap*n+2*(size_t)count+
           ff_ns_forward_workspace_size(cap,n,m);
}
int sf_shared_face(int cap,int n,int m,int count,const int *horizons,
    const double *A,const double *B,const double *d,const double *x0,const double *goal,
    const double *q,const double *r,const double *qf,const double *lo,const double *hi,double price,
    int seed_len,const double *seed,int passes,double face_tol,double cutoff,
    const double *free_controls,double *face_lower,int *status,int *face_count,
    int *work_counts,double *controls,double *multipliers,
    double *workspace,size_t workspace_size,int *faces,size_t face_size) {
    size_t required=sf_extra_workspace_size(cap,n,m,count);
    if(!required||workspace_size<required||face_size<(size_t)cap*m||seed_len<0||seed_len>cap||passes<1)return 1;
    int longest=0,stop=0;
    memset(work_counts,0,5*sizeof(int));
    for(int t=0;t<count;t++) {
        int h=horizons[t];if(h<1||h>cap)return 2;
        if(h>stop){stop=h;longest=t;}
        face_lower[t]=-INFINITY;status[t]=0;face_count[t]=0;
    }
    memset(controls,0,(size_t)count*cap*m*sizeof(double));
    memset(multipliers,0,(size_t)count*cap*n*sizeof(double));
    memset(faces,0,(size_t)cap*m*sizeof(int));
    const double *reference=free_controls+(size_t)longest*cap*m;
    for(int k=0;k<stop;k++)for(int a=0;a<m;a++) {
        double u=reference[k*m+a];
        int face=u<lo[a]?-1:(u>hi[a]?1:0);
        if(k<seed_len) {u=seed[k*m+a];face=0;
            if(u>=hi[a]-face_tol)face=1;
            else if(u<=lo[a]+face_tol)face=-1;
        }
        faces[k*m+a]=face;
    }
    int mismatch=0,total_active=0;
    for(int t=0;t<count;t++) {
        const double *u0=free_controls+(size_t)t*cap*m;
        for(int k=0;k<horizons[t];k++)for(int a=0;a<m;a++) {
            double u=u0[k*m+a];int face=u<lo[a]?-1:(u>hi[a]?1:0);
            if(k<seed_len){u=seed[k*m+a];face=0;
                if(u>=hi[a]-face_tol)face=1;
                else if(u<=lo[a]+face_tol)face=-1;
            }
            if(face!=faces[k*m+a])mismatch=1;
            face_count[t]+=(face!=0);
        }
        total_active+=face_count[t];
    }
    /* Status 2: incompatible first patterns. This is only an optimization
     * eligibility decision; every target must use its original fallback. */
    if(mismatch){for(int t=0;t<count;t++)status[t]=2;return 0;}
    if(!total_active)return 0;
    double *Bt=workspace,*dt=Bt+(size_t)cap*n*m,*free_tmp=dt+(size_t)cap*n;
    double *box_tmp=free_tmp+count,*forward_work=box_tmp+count;
    memcpy(Bt,B,(size_t)cap*n*m*sizeof(double));memcpy(dt,d,(size_t)cap*n*sizeof(double));
    for(int k=0;k<stop;k++)for(int i=0;i<n;i++)for(int a=0;a<m;a++)if(faces[k*m+a]) {
        double fixed=faces[k*m+a]<0?lo[a]:hi[a];
        dt[k*n+i]+=B[(k*n+i)*m+a]*fixed;
        Bt[(k*n+i)*m+a]=0.;
    }
    /* Fixed motor running cost is state-independent, so it changes only an
     * additive message constant. It does not change recovered costates. The
     * original-box dual below includes the original complete R/box terms. */
    int code=ff_ns_forward_bounds(cap,n,m,count,horizons,A,Bt,dt,x0,goal,q,r,qf,lo,hi,price,
        free_tmp,box_tmp,controls,multipliers,status,forward_work,
        workspace_size-(size_t)(forward_work-workspace));
    if(code)return 3;
    work_counts[0]=1;work_counts[1]=stop;work_counts[2]=count;
    for(int t=0;t<count;t++)work_counts[3]+=horizons[t]-1;
    for(int t=0;t<count;t++) {
        int h=horizons[t];
        if(status[t]){status[t]=3;continue;}
        if(!face_count[t]){status[t]=0;continue;}
        double *U=controls+(size_t)t*cap*m,*y=multipliers+(size_t)t*cap*n;
        for(int k=0;k<h;k++)for(int a=0;a<m;a++)if(faces[k*m+a])
            U[k*m+a]=faces[k*m+a]<0?lo[a]:hi[a];
        double value=rb_dual(h,n,m,A,B,d,x0,goal,q,r,qf,lo,hi,price,y,1);
        work_counts[4]++;
        if(!isfinite(value)){status[t]=3;continue;}
        face_lower[t]=value;status[t]=1;
        if(isfinite(cutoff)&&value-1e-10*fmax(1.,fabs(value))>cutoff)continue;
        if(passes<=1)continue;
        int changed=0;
        for(int k=0;k<h;k++)for(int a=0;a<m;a++) {
            int old=faces[k*m+a],now=old;
            double u=U[k*m+a],gradient=r[a]*u;
            for(int i=0;i<n;i++)gradient+=B[(k*n+i)*m+a]*y[k*n+i];
            if((old>0&&gradient>1e-9)||(old<0&&gradient< -1e-9))now=0;
            if(!old)now=u<lo[a]?-1:(u>hi[a]?1:0);
            changed+=(old!=now);
        }
        /* Status 4 reruns the original complete face policy from its original
         * seed. No updated faces, approximate controls or multipliers cross to
         * that fallback, and its full cost is counted inside the same call. */
        if(changed)status[t]=4;
    }
    return 0;
}
