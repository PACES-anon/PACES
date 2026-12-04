/* Fixed-size square-root PACES and finite-horizon first control for the Scout
   tracking model. Stage data enter strictly in scan order. */
#include <math.h>
#include <string.h>

enum { N = 5, M = 2, WIDTH = 2*N, ROWS = WIDTH+M };
typedef struct {
    double a[N][N], b[N][M], offset[N];
} stage_model;

typedef int (*fill_stage)(int);

/* Householder QR for the small bounded matrices of the course. The upper
   triangle holds R. Zero columns, including at the fixed initial state, are
   valid and need no reflector. */
static void qr(double mat[ROWS][WIDTH], int rows, int cols) {
    for (int j = 0; j < cols; ++j) {
        double tail_sq = 0.;
        for (int i = j+1; i < rows; ++i) tail_sq += mat[i][j]*mat[i][j];
        if (tail_sq == 0.) continue;
        double diag = mat[j][j];
        double beta = -copysign(hypot(diag, sqrt(tail_sq)), diag);
        double inv = 1. / (diag - beta), tau = (beta - diag) / beta;
        for (int i = j+1; i < rows; ++i) mat[i][j] *= inv;
        for (int c = j+1; c < cols; ++c) {
            double dot = mat[j][c];
            for (int i = j+1; i < rows; ++i) dot += mat[i][j]*mat[i][c];
            dot *= tau;
            mat[j][c] -= dot;
            for (int i = j+1; i < rows; ++i) mat[i][c] -= mat[i][j]*dot;
        }
        mat[j][j] = beta;
    }
}

static double propagate(const stage_model *s, const double *h, const double *lr,
                        double *mean, double root[N][N]) {
    double joint[ROWS][WIDTH] = {{0}}, next[N], white[N], energy = 0.;
    for (int i = 0; i < N; ++i) {
        joint[i][i] = 1.;
        next[i] = s->offset[i];
        for (int j = 0; j < N; ++j) {
            next[i] += s->a[i][j]*mean[j];
            joint[N+j][i] = h[i]*root[i][j];
            for (int k = j; k < N; ++k) joint[N+j][N+i] += s->a[i][k]*root[k][j];
        }
        for (int j = 0; j < M; ++j) joint[WIDTH+j][N+i] = s->b[i][j]/lr[j];
    }
    qr(joint, ROWS, WIDTH);
    for (int i = 0; i < N; ++i) {
        double err = -h[i]*mean[i];
        for (int j = 0; j < i; ++j) err -= joint[j][i]*white[j];
        white[i] = err / joint[i][i];
        energy += white[i]*white[i];
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) next[i] += joint[j][N+i]*white[j];
        mean[i] = next[i];
        for (int j = 0; j <= i; ++j) root[i][j] = joint[N+j][N+i];
    }
    return .5*energy;
}

static double terminal(const double *mean, const double root[N][N], const double *c) {
    double ls[ROWS][WIDTH] = {{0}};
    for (int i = 0; i < N; ++i) {
        ls[i][i] = 1.;
        for (int j = 0; j <= i; ++j) ls[N+i][j] = c[i]*root[i][j];
        ls[N+i][N] = -c[i]*mean[i];
    }
    qr(ls, WIDTH, N+1);
    return .5*ls[N][N]*ls[N][N];
}

/* Riccati pass for [x;1] using affine transition [A a;0 1]. Only the
   first optimal command is applied by this controller. */
static int first_control(const stage_model *stages, int horizon, const double *initial,
                         const double *h, const double *c, const double *lr, double *du) {
    enum { D = N+1 };
    double value[D][D] = {{0}};
    for (int i = 0; i < N; ++i) value[i][i] = c[i]*c[i];

    for (int t = horizon-1; t >= 0; --t) {
        const stage_model *s = stages+t;
        double trans[D][D] = {{0}}, prod[D][D] = {{0}}, bp[M][D] = {{0}};
        double coupling[M][D] = {{0}}, gain[M][D], quu[M][M] = {{0}};
        for (int i = 0; i < N; ++i) {
            memcpy(trans[i], s->a[i], N*sizeof(double));
            trans[i][N] = s->offset[i];
        }
        trans[N][N] = 1.;
        for (int i = 0; i < D; ++i)
            for (int k = 0; k < D; ++k)
                for (int j = 0; j < D; ++j) prod[i][j] += value[i][k]*trans[k][j];
        for (int i = 0; i < M; ++i) {
            quu[i][i] = lr[i]*lr[i];
            for (int k = 0; k < N; ++k)
                for (int j = 0; j < D; ++j) {
                    bp[i][j] += s->b[k][i]*value[k][j];
                    coupling[i][j] += s->b[k][i]*prod[k][j];
                }
            for (int j = 0; j < M; ++j)
                for (int k = 0; k < N; ++k) quu[i][j] += bp[i][k]*s->b[k][j];
        }
        if (!(quu[0][0] > 0.)) return 0;
        double ratio = quu[1][0] / quu[0][0], pivot = quu[1][1] - ratio*quu[0][1];
        if (!(pivot > 0.)) return 0;
        for (int j = 0; j < D; ++j) {
            gain[1][j] = (coupling[1][j] - ratio*coupling[0][j]) / pivot;
            gain[0][j] = (coupling[0][j] - quu[0][1]*gain[1][j]) / quu[0][0];
        }
        if (t == 0) {
            for (int i = 0; i < M; ++i) {
                du[i] = -gain[i][N];
                for (int j = 0; j < N; ++j) du[i] -= gain[i][j]*initial[j];
            }
            return isfinite(du[0]) && isfinite(du[1]);
        }
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                double v = (i == j && i < N) ? h[i]*h[i] : 0.;
                for (int k = 0; k < D; ++k) v += trans[k][i]*prod[k][j];
                for (int k = 0; k < M; ++k) v -= coupling[k][i]*gain[k][j];
                value[i][j] = v;
            }
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < i; ++j)
                value[i][j] = value[j][i] = .5*(value[i][j]+value[j][i]);
    }
    return 0;
}

int scout_solve(const stage_model *stages, const unsigned char *ready, fill_stage fill,
                int start, int cap, int minimum, int early, double price,
                const double *initial, const double *h, const double *c, const double *lr,
                double *out) {
    double mean[N], root[N][N] = {{0}}, prefix = 0., best = INFINITY, bound = -INFINITY;
    int chosen = 0, scanned = 0;
    memcpy(mean, initial, sizeof(mean));
    for (int t = 1; t <= cap; ++t) {
        int idx = start+t-1;
        if (!ready[idx] && !fill(idx)) return -1;
        prefix += propagate(&stages[idx], h, lr, mean, root);
        scanned = t;
        if (t < minimum) continue;
        double cost = prefix+t*price+terminal(mean, root, c);
        if (!isfinite(cost)) return 0;
        if (cost < best) { best = cost; chosen = t; }
        bound = prefix+(t+1)*price;
        double guard = 1e-11*fmax(1., fmax(fabs(best), fabs(bound)));
        if (early && bound > best+guard) break;
    }
    out[0] = chosen; out[1] = best; out[2] = scanned; out[3] = prefix; out[4] = bound;
    return first_control(stages+start, chosen, initial, h, c, lr, out+5);
}
