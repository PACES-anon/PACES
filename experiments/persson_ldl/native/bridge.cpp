// Bridge to Persson's recursive LDL OSQP fork. All QP solves and pivot updates call upstream.
#include "osqp.h"
#include "recursive_ldl.h"
#include "cs.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

namespace {
struct Matrix {
    std::vector<double> x;
    std::vector<c_int> i, p;
    csc view{};

    void set(const std::vector<double>& dense, int rows, int cols, bool diagonal=false) {
        p.reserve(cols + 1);
        for (int c=0; c<cols; ++c) {
            p.push_back(x.size());
            for (int r=0; r<rows; ++r) {
                double v=dense[r*cols+c];
                if (v!=0. || (diagonal && r==c)) { i.push_back(r); x.push_back(v); }
            }
        }
        p.push_back(x.size());
        // The zero terminal map on the rotor has positive dimensions and no nonzeros.
        if (x.empty()) {x.push_back(0.); i.push_back(0);}
        view.nzmax=x.size(); view.m=rows; view.n=cols; view.p=p.data();
        view.i=i.data(); view.x=x.data(); view.nz=-1;
    }

    void diag(const std::vector<double>& weights) {
        const int n=weights.size();
        std::vector<double> dense(n*n);
        for (int j=0; j<n; ++j) dense[j*n+j]=weights[j];
        set(dense,n,n,true);
    }
};

struct Session {
    int nx, nu, ny, nt, cap, current;
    bool solved=false, initialized=false;
    std::vector<double> stage_l, stage_u, terminal_l, terminal_u, l, u, linear;
    OSQPScaling units{};
    std::vector<double> D, Dinv, E, Einv;
    bool transform=false;
    std::vector<double> basis_A;  // row-major for warm rollout of the former terminal state
    Matrix Q0, Qi, QN, A0, Ai, Aij, AN;
    OSQPWorkspace* work=nullptr;
    OSQPDataRLDL* model=nullptr;

    ~Session() {
        if (work) osqp_cleanup(work);
        if (model) {
            if (model->data.A) csc_spfree(model->data.A);
            if (model->data.P) csc_spfree(model->data.P);
            if (initialized || model->X_even) cleanup_rldl(model);
            else std::free(model);
        }
    }

    Session(int nx_, int nu_, int first, int cap_, const double* A, const double* B,
            const double* x0, const double* q, const double* r, const double* qf,
            const double* xmin, const double* xmax, const double* umin, const double* umax,
            const double* sx, const double* su)
        : nx(nx_),nu(nu_),cap(cap_),current(first),basis_A(A,A+nx_*nx_) {
        std::vector<int> boxed;
        for (int j=0; j<nx; ++j)
            if (std::isfinite(xmin[j]) || std::isfinite(xmax[j])) boxed.push_back(j);
        const int nb=boxed.size(), nv=nx+nu;
        ny=nb+nu; nt=std::max(nb,1);
        const int nr=ny+nx;
        std::vector<double> a0(nr*nu),ai(nr*nv),aij(nr*nv),an(nt*nx);
        for (int j=0;j<nb;++j) {
            ai[j*nv+boxed[j]]=1.;
            an[j*nx+boxed[j]]=1.;
            stage_l.push_back(std::max(-double(OSQP_INFTY),xmin[boxed[j]]));
            stage_u.push_back(std::min(double(OSQP_INFTY),xmax[boxed[j]]));
        }
        terminal_l=stage_l; terminal_u=stage_u;
        if (nb==0) {terminal_l={-1.}; terminal_u={1.};}
        for (int j=0;j<nu;++j) {
            stage_l.push_back(umin[j]); stage_u.push_back(umax[j]);
            a0[(nb+j)*nu+j]=1.; ai[(nb+j)*nv+nx+j]=1.;
        }
        stage_l.resize(nr,0.); stage_u.resize(nr,0.);
        for (int row=0;row<nx;++row) {
            std::copy_n(B+row*nu,nu,&a0[(ny+row)*nu]);
            std::copy_n(A+row*nx,nx,&ai[(ny+row)*nv]);
            std::copy_n(B+row*nu,nu,&ai[(ny+row)*nv+nx]);
            aij[(ny+row)*nv+row]=-1.;
        }
        A0.set(a0,nr,nu); Ai.set(ai,nr,nv); Aij.set(aij,nr,nv); AN.set(an,nt,nx);
        std::vector<double> running(q,q+nx);
        running.insert(running.end(),r,r+nu);
        Q0.diag(std::vector<double>(r,r+nu)); Qi.diag(running); QN.diag(std::vector<double>(qf,qf+nx));
        // Native OSQP's original-unit termination computes R_p using E inverse
        // and R_d using D inverse. The pretransformed factor blocks always stay in
        // one set of units, including after a recursive pivot update.
        transform = nb>0;
        if (transform) {
            for (int t=0;t<cap;++t) {
                D.insert(D.end(),su,su+nu);
                D.insert(D.end(),sx,sx+nx);
                for (int j:boxed) Einv.push_back(sx[j]);
                Einv.insert(Einv.end(),su,su+nu);
                Einv.insert(Einv.end(),sx,sx+nx);
            }
            for (int j:boxed) Einv.push_back(sx[j]);
            for (double v:D) Dinv.push_back(1./v);
            for (double v:Einv) E.push_back(1./v);
            units.c=units.cinv=1.;
            units.D=D.data(); units.Dinv=Dinv.data();
            units.E=E.data(); units.Einv=Einv.data();
        }
        linear.resize(cap*nv,0.);
        for (int t=0;t<cap;++t) {
            l.insert(l.end(),stage_l.begin(),stage_l.end());
            u.insert(u.end(),stage_u.begin(),stage_u.end());
        }
        l.insert(l.end(),terminal_l.begin(),terminal_l.end());
        u.insert(u.end(),terminal_u.begin(),terminal_u.end());
        for (int j=0;j<nx;++j) {
            double rhs=0.;
            for (int k=0;k<nx;++k) rhs-=A[j*nx+k]*x0[k];
            l[ny+j]=u[ny+j]=rhs;
        }
    }

    int setup(double abs_tol, double rel_tol, int iterations, double rho) {
        model=static_cast<OSQPDataRLDL*>(std::calloc(1,sizeof(OSQPDataRLDL)));
        if (!model) return -10;
        model->data.n=cap*(nx+nu); model->data.m=l.size();
        model->data.l=l.data(); model->data.u=u.data(); model->data.q=linear.data();
        model->Nmax=cap; model->N=current; model->nx=nx; model->nu=nu; model->ny=ny; model->nt=nt;
        model->A0=&A0.view; model->Ai=&Ai.view; model->Aij=&Aij.view; model->AN=&AN.view;
        model->Q0=&Q0.view; model->Qi=&Qi.view; model->QN=&QN.view;
        OSQPSettings settings;
        osqp_set_default_settings(&settings);
        settings.eps_abs=abs_tol;settings.eps_rel=rel_tol;settings.max_iter=iterations;
        settings.eps_prim_inf=std::min(1e-6,abs_tol); settings.eps_dual_inf=std::min(1e-6,abs_tol);
        settings.scaling=0;settings.polish=0;settings.verbose=0;settings.adaptive_rho=0;
        settings.rho=rho;settings.sigma=1e-3;settings.warm_start=1;settings.check_termination=25;
        int rc=osqp_setup_recursive(&work,model,&settings,cap,current,nx,nu,ny,nt);
        if (rc!=0) return rc;
        initialized=true;
        return install_terminal();
    }

    int install_terminal() {
        int offset=current*(nx+ny);
        return osqp_partial_update_bounds(work,offset,offset+nt,terminal_l.data(),terminal_u.data());
    }

    int step(int t,double* controls,double* diagnostics) {
        if (t != current + int(solved) || t>cap) return -1;
        if (solved) {
            const int nold=current*(nx+nu), mold=current*(nx+ny);
            // Keep solved variables in their stage order, append u=0, x=A*x_T.
            // All new rows have zero dual. Former terminal rows changed meaning.
            std::vector<double> primal(nold+nx+nu,0.), dual(mold+nx+ny+nt,0.);
            std::copy_n(work->x,nold,primal.data());
            std::copy_n(work->y,mold,dual.data());
            for (int j=0;j<nx;j++)
                for (int k=0;k<nx;k++) primal[nold+nu+j]+=basis_A[j*nx+k]*primal[nold-nx+k];
            int rc=osqp_update_recursive(work,model,t);
            if (rc!=0) return rc;
            current=t;
            rc=osqp_partial_update_bounds(work,mold,mold+nx+ny,stage_l.data(),stage_u.data());
            if (rc==0) rc=install_terminal();
            if (rc==0) rc=osqp_warm_start(work,primal.data(),dual.data());
            if (rc!=0) return rc;
        }
        if (transform) {
            work->scaling=&units;
            work->settings->scaling=1;
            work->settings->scaled_termination=0;
        }
        int rc=osqp_solve_recursive(work);
        if (transform) {
            work->settings->scaling=0;
            work->scaling=nullptr;
        }
        if (rc!=0) return rc;
        diagnostics[0]=work->info->status_val; diagnostics[1]=work->info->iter;
        diagnostics[2]=work->info->pri_res; diagnostics[3]=work->info->dua_res;
        diagnostics[4]=work->info->obj_val; diagnostics[5]=solved ? 1. : 0.;
        for (int stage=0;stage<t;stage++)
            std::copy_n(work->solution->x+stage*(nx+nu),nu,controls+stage*nu);
        solved=true;
        return 0;
    }
};
}

extern "C" {
void* ldl_open(int nx,int nu,int first,int cap,const double* A,const double* B,const double* x0,
    const double* q,const double* r,const double* qf,const double* xl,const double* xu,
    const double* ul,const double* uu,const double* sx,const double* su,double ab,double rel,int iter,double rho,int* error) {
    try {
        std::unique_ptr<Session> s(new Session(nx,nu,first,cap,A,B,x0,q,r,qf,xl,xu,ul,uu,sx,su));
        *error=s->setup(ab,rel,iter,rho);
        return *error==0 ? s.release() : nullptr;
    } catch (...) {*error=-11;return nullptr;}
}
void ldl_close(void* p) {delete static_cast<Session*>(p);}
int ldl_step(void* p,int horizon,double* controls,double* diag) {
    try {return static_cast<Session*>(p)->step(horizon,controls,diag);}
    catch (...) {return -11;}
}
}
