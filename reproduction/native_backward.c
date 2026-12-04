/* Double-precision Riccati feedback for the two small simulated plants.
 * Matrices are row-major. All data and workspace are per invocation. */
#include <float.h>
#include <math.h>
#include <stddef.h>

enum { MAX_N = 12, MAX_M = 4 };

/* Uncertain pivots delegate the entire pass to the v2 LAPACK implementation. */
static int cholesky(const double *matrix, int m, double jitter, double *L) {
    double scale = 0.;
    for (int i = 0; i < m; ++i)
        scale = fmax(scale, fabs(matrix[i*m+i]) + jitter);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j <= i; ++j) {
            double pivot = matrix[i*m+j] + (i == j ? jitter : 0.);
            for (int h = 0; h < j; ++h)
                pivot -= L[i*m+h] * L[j*m+h];
            if (i == j) {
                if (!(pivot > 32. * DBL_EPSILON * scale) || !isfinite(pivot))
                    return 0;
                L[i*m+j] = sqrt(pivot);
            } else {
                L[i*m+j] = pivot / L[j*m+j];
            }
        }
    }
    return 1;
}

/* Keep the regularization, hidden 1e-9 solve jitter, and unregularized value
 * update of the pinned tutorial. Solve all policy columns with one factor. */
static inline int backward(int n, int m, int T, double lm,
        const double *AA, const double *BB, const double *e, const double *du,
        const double *Q, const double *R, const double *Qf, double *steps, double *gains) {
    double vx[MAX_N], vxx[MAX_N*MAX_N], av[MAX_N*MAX_N], bv[MAX_M*MAX_N];
    double qx[MAX_N], qu[MAX_M], qxx[MAX_N*MAX_N], quu[MAX_M*MAX_M], qux[MAX_M*MAX_N];
    double regularized[MAX_M*MAX_M], L[MAX_M*MAX_M], rhs[MAX_M*(MAX_N+1)];
    double gain_hess[MAX_N*MAX_M], updated[MAX_N*MAX_N];
    for (int i = 0; i < n; ++i) {
        vx[i] = 0.;
        for (int j = 0; j < n; ++j) {
            vxx[i*n+j] = Qf[i*n+j];
            vx[i] += Qf[i*n+j] * e[(size_t)T*n+j];
        }
    }
    for (int k = T - 1; k >= 0; --k) {
        const double *A = AA + (size_t)k*n*n, *B = BB + (size_t)k*n*m;
        double *step = steps + (size_t)k*m, *gain = gains + (size_t)k*m*n;
        for (int i = 0; i < n; ++i) {
            double stage = 0., future = 0.;
            for (int h = 0; h < n; ++h) {
                stage += Q[i*n+h] * e[(size_t)k*n+h];
                future += A[h*n+i] * vx[h];
            }
            qx[i] = stage + future;
            for (int j = 0; j < n; ++j) {
                double a = 0.;
                for (int h = 0; h < n; ++h) a += A[h*n+i] * vxx[h*n+j];
                av[i*n+j] = a;
            }
        }
        for (int i = 0; i < m; ++i) {
            double stage = 0., future = 0.;
            for (int h = 0; h < m; ++h) stage += R[i*m+h] * du[(size_t)k*m+h];
            for (int h = 0; h < n; ++h) future += B[h*m+i] * vx[h];
            qu[i] = stage + future;
            for (int j = 0; j < n; ++j) {
                double b = 0.;
                for (int h = 0; h < n; ++h) b += B[h*m+i] * vxx[h*n+j];
                bv[i*n+j] = b;
            }
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double s = 0.;
                for (int h = 0; h < n; ++h) s += av[i*n+h] * A[h*n+j];
                qxx[i*n+j] = Q[i*n+j] + s;
            }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) {
                double s = 0.;
                for (int h = 0; h < n; ++h) s += bv[i*n+h] * B[h*m+j];
                quu[i*m+j] = R[i*m+j] + s;
            }
            for (int j = 0; j < n; ++j) {
                double s = 0.;
                for (int h = 0; h < n; ++h) s += bv[i*n+h] * A[h*n+j];
                qux[i*n+j] = s;
            }
        }
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                regularized[i*m+j] = .5 * (quu[i*m+j] + quu[j*m+i]) + (i == j ? lm : 0.);
        if (!cholesky(regularized, m, 0., L) || !cholesky(regularized, m, 1e-9, L))
            return 1;
        int cols = n + 1;
        for (int i = 0; i < m; ++i) {
            rhs[i*cols] = -qu[i];
            for (int j = 0; j < n; ++j) rhs[i*cols+1+j] = -qux[i*n+j];
            for (int col = 0; col < cols; ++col) {
                double s = rhs[i*cols+col];
                for (int j = 0; j < i; ++j) s -= L[i*m+j] * rhs[j*cols+col];
                rhs[i*cols+col] = s / L[i*m+i];
            }
        }
        for (int i = m - 1; i >= 0; --i) {
            for (int col = 0; col < cols; ++col) {
                double s = rhs[i*cols+col];
                for (int j = i+1; j < m; ++j) s -= L[j*m+i] * rhs[j*cols+col];
                rhs[i*cols+col] = s / L[i*m+i];
            }
            step[i] = rhs[i*cols];
            for (int j = 0; j < n; ++j) gain[i*n+j] = rhs[i*cols+1+j];
        }
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < m; ++j) {
                double s = 0.;
                for (int h = 0; h < m; ++h) s += gain[h*n+i] * quu[h*m+j];
                gain_hess[i*m+j] = s;
            }
            double a = 0., b = 0., c = 0.;
            for (int h = 0; h < m; ++h) {
                a += gain[h*n+i] * qu[h];
                b += qux[h*n+i] * step[h];
                c += gain_hess[i*m+h] * step[h];
            }
            vx[i] = ((qx[i] + a) + b) + c;
            for (int j = 0; j < n; ++j) {
                a = b = c = 0.;
                for (int h = 0; h < m; ++h) {
                    a += gain[h*n+i] * qux[h*n+j];
                    b += qux[h*n+i] * gain[h*n+j];
                    c += gain_hess[i*m+h] * gain[h*n+j];
                }
                updated[i*n+j] = ((qxx[i*n+j] + a) + b) + c;
            }
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                vxx[i*n+j] = .5 * (updated[i*n+j] + updated[j*n+i]);
    }
    return 0;
}

int riccati_backward(int n, int m, int T, double lm,
        const double *A, const double *B, const double *e, const double *du,
        const double *Q, const double *R, const double *Qf, double *steps, double *gains) {
    if (T < 0) return 1;
    /* Constant sizes allow compiler specialization without per-CPU flags. */
    if (n == 4 && m == 2) return backward(4, 2, T, lm, A, B, e, du, Q, R, Qf, steps, gains);
    if (n == 12 && m == 4) return backward(12, 4, T, lm, A, B, e, du, Q, R, Qf, steps, gains);
    return 1;
}
