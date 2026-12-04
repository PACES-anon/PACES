/* Dimension-checked public acados extraction and a single scan of its arrays.
 * batch is the unchanged first_tick ft_recover entry point. It recomputes
 * residuals on the actual returned iterate before any of these diagnostics. */
#include <math.h>

typedef void (*recover_fn)(void *, void *, void *, void *, void *, void *,
                           double *, double *, double *, int *, double *);

struct recovery {
    recover_fn batch;
    void *get, *eval, *stat, *solver, *input, *output;
    int horizon;
    double mid, max_motor;
};

struct diagnostics {
    int iterations, bad_u, bad_x;
    double solver_time, violation;
};

void sr_recover(const struct recovery *c, double *u, double *x, double *r,
                double *queue, double *history, const double *lo,
                const double *hi, struct diagnostics *d)
{
    c->batch(c->get, c->eval, c->stat, c->solver, c->input, c->output,
             u, x, r, &d->iterations, &d->solver_time);
    d->bad_u = d->bad_x = 0;
    d->violation = 0.;
    const double upper = c->max_motor - c->mid;
    for (int k = 0; k < c->horizon; ++k) {
        for (int j = 0; j < 4; ++j) {
            const int i = 4*k+j;
            const double v = u[i];
            queue[i] = v + c->mid;
            d->bad_u += !isfinite(v);
            history[i] = v < lo[j] ? lo[j] : (v > hi[j] ? hi[j] : v);
            const double below = -c->mid-v, above = v-upper;
            if (below > d->violation) d->violation = below;
            if (above > d->violation) d->violation = above;
        }
    }
    for (int i = 0; i < 12*(c->horizon+1); ++i) d->bad_x += !isfinite(x[i]);
}
