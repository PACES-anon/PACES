/* Fixed-size workspace for the double-precision streamed square-root scan.
 * The state and input factors supplied by the iLQR caller are diagonal.
 * The QR routine is the same LAPACK dgeqrf exported by the installed SciPy.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <string.h>

#define MAX_STATE 16
typedef void (*qr_function)(int *, int *, double *, int *, double *, double *, int *, int *);
static qr_function geqrf;

static int qr(double *a, int rows, int cols) {
    double tau[2 * MAX_STATE], work[6 * MAX_STATE];
    int info = 0, lwork = 3 * cols;
    geqrf(&rows, &cols, a, &rows, tau, work, &lwork, &info);
    return info;
}

/* The Python iLQR caller supplies read-only C-contiguous float64 buffers.
 * Verify native doubles and all extents before doing any pointer arithmetic. */
static int buffer(PyObject *obj, int n, int m, Py_buffer *v) {
    if (PyObject_GetBuffer(obj, v, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) {
        if (PyErr_ExceptionMatches(PyExc_BufferError)) PyErr_Clear();
        return 0;
    }
    return v->itemsize == sizeof(double) && strcmp(v->format, "d") == 0 &&
        (uintptr_t)v->buf % _Alignof(double) == 0 && v->ndim == (m ? 2 : 1) &&
        v->shape[0] == n && (!m || v->shape[1] == m);
}

static void release(Py_buffer *views, int count) {
    for (int j = 0; j < count; ++j)
        if (views[j].obj) PyBuffer_Release(&views[j]);
}

typedef struct {
    int n, m, first;
    double mean[MAX_STATE], root[MAX_STATE * MAX_STATE], prefix_cost;
    const double *h, *c, *r; /* diagonals of the three fixed square-root weights */
} Scan;

static int advance(Scan *s, const double *a_matrix, const double *b_matrix,
                   const double *offset, const double *y) {
    int n = s->n, m = s->m, rows = 2*n+m;
    double joint[(3*MAX_STATE)*(2*MAX_STATE)];
    double mean[MAX_STATE], residual[MAX_STATE];
    if (!s->first) memset(joint, 0, rows * (2*n) * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double next = 0;
        for (int k = 0; k < n; ++k) next += a_matrix[i*n+k] * s->mean[k];
        mean[i] = next + offset[i];
        residual[i] = y[i] - s->h[i] * s->mean[i];
        if (s->first) {
            for (int k = 0; k < m; ++k) s->root[i*n+k] = b_matrix[i*m+k] / s->r[k];
        } else {
            double *obs = joint+i*rows, *pred = joint+(n+i)*rows;
            obs[i] = 1;
            for (int col = 0; col < n; ++col) {
                obs[n+col] = s->h[i] * s->root[i*n+col];
                double v = 0;
                for (int k = 0; k < n; ++k) v += a_matrix[i*n+k] * s->root[k*n+col];
                pred[n+col] = v;
            }
            for (int k = 0; k < m; ++k) pred[2*n+k] = b_matrix[i*m+k] / s->r[k];
        }
    }
    if (!s->first) {
        if (qr(joint, rows, 2*n)) return 0;
        /* Solve U11^T z = y-H mean, update the mean using U12^T z and
         * retain U22^T, including zeros above the new lower triangle. */
        for (int i = 0; i < n; ++i) {
            const double *obs = joint + rows*i;
            double v = residual[i];
            for (int k = 0; k < i; ++k) v -= obs[k] * residual[k];
            residual[i] = v / obs[i];
        }
        for (int i = 0; i < n; ++i) {
            const double *pred = joint + rows*(n+i);
            double shift = 0;
            for (int k = 0; k < n; ++k) {
                shift += pred[k] * residual[k];
                s->root[i*n+k] = k <= i ? pred[n+k] : 0.;
            }
            mean[i] += shift;
        }
    }
    double norm_sq = 0;
    for (int i = 0; i < n; ++i) norm_sq += residual[i] * residual[i];
    s->prefix_cost += .5 * norm_sq;
    memcpy(s->mean, mean, n*sizeof(double));
    s->first = 0;
    return isfinite(s->prefix_cost);
}

static double endpoint(const Scan *s, const double *d) {
    int n = s->n, rows = 2*n;
    double a[(2*MAX_STATE)*(MAX_STATE+1)];
    memset(a, 0, rows*(n+1)*sizeof(double));
    for (int i = 0; i < n; ++i) {
        a[i+i*rows] = 1;
        for (int j = 0; j < n; ++j) a[n+i+j*rows] = s->c[i] * s->root[i*n+j];
        a[n+i+n*rows] = d[i] - s->c[i] * s->mean[i];
    }
    if (qr(a, rows, n+1)) return NAN;
    double residual = a[n+rows*n];
    return .5 * (residual*residual);
}

/* None requests replay using the archived SciPy implementation. On Python
 * exceptions, propagate the original error. All consumed stages are retained
 * by the caller until the scan completes, including the ambiguous stage. */
static PyObject *search(PyObject *self, PyObject *args) {
    PyObject *stages, *x0, *h, *c, *r;
    int n, m, t_min, mode;
    double price;
    if (!PyArg_ParseTuple(args, "OOiiiidOOO", &stages, &x0, &n, &m, &t_min,
                          &mode, &price, &h, &c, &r)) return NULL;
    if (!PyIter_Check(stages) || !geqrf || n < 1 || n > MAX_STATE ||
        m < 1 || m > n || t_min < 1 || !isfinite(price) || price < 0 ||
        mode < 0 || mode > 2) Py_RETURN_NONE;
    Py_buffer fixed[4] = {{0}};
    Scan state = {.n=n, .m=m, .first=1};
    PyObject *result = NULL;
    if (!buffer(x0,n,0,&fixed[0]) || !buffer(h,n,0,&fixed[1]) ||
        !buffer(c,n,0,&fixed[2]) || !buffer(r,m,0,&fixed[3])) goto finish;
    state.h = fixed[1].buf; state.c = fixed[2].buf; state.r = fixed[3].buf;
    memcpy(state.mean, fixed[0].buf, n*sizeof(double));
    int t = 0, best_t = 0;
    double best = INFINITY, lower = 0;
    PyObject *stage;
    static const char *fields[] = {"A", "B", "a", "y", "d"};
    while ((stage = PyIter_Next(stages))) {
        Py_buffer v[5] = {{0}};
        int good = 1;
        ++t;
        for (int j = 0; j < 5 && good; ++j) {
            PyObject *field = PyObject_GetAttrString(stage, fields[j]);
            good = field && buffer(field, n, j == 0 ? n : j == 1 ? m : 0, &v[j]);
            Py_XDECREF(field);
        }
        Py_DECREF(stage);
        if (good) good = advance(&state, v[0].buf, v[1].buf, v[2].buf, v[3].buf);
        double value = good && t >= t_min ? state.prefix_cost + t*price + endpoint(&state,v[4].buf) : 0.;
        release(v,5);
        if (!good || !isfinite(value)) goto finish;
        if (t < t_min) continue;
        /* C and NumPy can round a dot product differently. Defer close
         * horizon rankings or stopping comparisons to the reference scan. */
        double near = 1e-11 * fmax(1.,fmax(fabs(best),fabs(value)));
        if (best_t && fabs(best-value) <= near) goto finish;
        if (value < best) { best = value; best_t = t; }
        lower = state.prefix_cost + (t+1.)*price;
        double criterion = mode == 0 ? lower : (t+1.)*price;
        if (!isfinite(lower)) goto finish;
        if (mode != 2) {
            double guard = 1e-11 * fmax(1.,fmax(fabs(best),fabs(criterion)));
            double threshold = best + guard;
            if (fabs(criterion-threshold) <= .5*guard) goto finish;
            if (criterion > threshold) break;
        }
    }
    if (!PyErr_Occurred() && best_t)
        result = Py_BuildValue("ididd",best_t,best,t,state.prefix_cost,lower);
finish:
    release(fixed,4);
    if (!result && !PyErr_Occurred()) Py_RETURN_NONE;
    return result;
}

static PyMethodDef methods[] = {
    {"search", search, METH_VARARGS, "Stream constant diagonal-weight iLQR stages."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT,"_paces_scan",NULL,-1,methods};

PyMODINIT_FUNC PyInit__paces_scan(void) {
    PyObject *lapack = PyImport_ImportModule("scipy.linalg.cython_lapack");
    if (!lapack) return NULL;
    PyObject *api = PyObject_GetAttrString(lapack,"__pyx_capi__");
    Py_DECREF(lapack);
    if (!api) return NULL;
    PyObject *capsule = PyDict_GetItemString(api,"dgeqrf");
    const char *name = capsule ? PyCapsule_GetName(capsule) : NULL;
    /* Verify SciPy's published Cython LAPACK signature before using its pointer. */
    const char *expected = "void (int *, int *, __pyx_t_5scipy_6linalg_13cython_lapack_d *, int *, __pyx_t_5scipy_6linalg_13cython_lapack_d *, __pyx_t_5scipy_6linalg_13cython_lapack_d *, int *, int *)";
    if (name && strcmp(name,expected) == 0)
        geqrf = (qr_function)PyCapsule_GetPointer(capsule,name);
    Py_DECREF(api);
    if (!geqrf) {
        PyErr_SetString(PyExc_ImportError,"Unsupported SciPy dgeqrf Cython signature");
        return NULL;
    }
    return PyModule_Create(&module);
}
