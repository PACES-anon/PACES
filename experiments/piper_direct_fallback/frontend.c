/* Validate the fixed-shape PiPER observation and optionally evaluate its admission hint.
   Pruning certificates and candidate QPs remain in the existing solver. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <fenv.h>
#include <math.h>
#include <string.h>

#ifdef __FAST_MATH__
#error "Input validation requires ordinary floating-point arithmetic"
#endif

enum { Q, DQ, MASS, BIAS, DAMPING, QREF, DQREF, JOINT_LIMITS, TORQUE_LIMITS, FIELDS };
enum { AXES = 6, LAST = 12 };
static const int rows[FIELDS] = {6, 6, 6, 6, 6, 13, 13, 6, 6};
static const int cols[FIELDS] = {0, 0, 6, 0, 0, 6, 6, 2, 2};

static double element(const Py_buffer *view, int row, int col) {
    const char *p = (const char *)view->buf + row * view->strides[0];
    if (view->ndim == 2) p += col * view->strides[1];
    double value;
    memcpy(&value, p, sizeof(value));
    return value;
}

/* Keep the operation order used by effort() in piper_motion_tail/kernel.c. */
static double effort_ratio(double T, double dt, double xx, double vv) {
    return 0.003*(12.0/(T*T*T)*xx + vv/T)/(8.0*dt*0.02);
}

static double effort(const Py_buffer *v, double dt, double reject_above) {
    double T = 8.0 * dt, x[AXES], dv[AXES], xx = 0.0, vv = 0.0;
    if (!(dt <= 1.0)) return INFINITY;
    for (int i = 0; i < AXES; ++i) {
        double v0 = element(v + DQREF, 0, i), v1 = element(v + DQREF, LAST, i);
        x[i] = (element(v + QREF, LAST, i) - element(v + QREF, 0, i)) - 0.5*T*(v0 + v1);
        dv[i] = v1 - v0;
    }
    for (int i = 0; i < AXES; ++i) {
        double mx = 0.0, mv = 0.0;
        for (int j = 0; j < AXES; ++j) {
            double mass = element(v + MASS, i, j);
            mx += mass * x[j];
            mv += mass * dv[j];
        }
        xx += mx * mx;
        vv += mv * mv;
        /* Each subsequent squared row can only increase xx and vv. A strict
           first-row excess suffices to bypass certification. If extreme inputs
           later produce NaN, the original full-feature gate also bypasses. */
        if (i == 0 && isfinite(reject_above) && effort_ratio(T, dt, xx, vv) > reject_above)
            return INFINITY;
    }
    return effort_ratio(T, dt, xx, vv);
}

static int valid_field(const Py_buffer *v, int field) {
    if (v->ndim != (cols[field] ? 2 : 1) || v->itemsize != sizeof(double) ||
        strcmp(v->format, "d") || v->suboffsets || v->shape[0] != rows[field] ||
        (cols[field] && v->shape[1] != cols[field])) return 0;
    for (int i = 0; i < rows[field]; ++i) {
        for (int j = 0; j < (cols[field] ? cols[field] : 1); ++j) {
            double value = element(v, i, j);
            if (!isfinite(value)) return 0;
            if (field == DAMPING && value < 0.0) return 0;
            if (field == MASS && j < i && fabs(value - element(v, j, i)) > 1e-12) return 0;
        }
        if ((field == JOINT_LIMITS || field == TORQUE_LIMITS) &&
            element(v, i, 1) <= element(v, i, 0)) return 0;
    }
    return 1;
}

static PyObject *validate(PyObject *module, PyObject *args) {
    double dt, reject_above = INFINITY;
    int use_gate;
    PyObject *data[FIELDS], *result = NULL;
    Py_buffer views[FIELDS] = {{0}};
    if (!PyArg_ParseTuple(args, "pdOOOOOOOOO|d", &use_gate, &dt, &data[Q], &data[DQ], &data[MASS],
                          &data[BIAS], &data[DAMPING], &data[QREF], &data[DQREF],
                          &data[JOINT_LIMITS], &data[TORQUE_LIMITS], &reject_above)) return NULL;
    /* The canonical allclose checks both directions of each mass difference. Under
       directed rounding the two absolute differences need not coincide. Defer all
       nonordinary arithmetic to the original full-scan input parser. */
    volatile double minimum = DBL_MIN, half = 0.5, two = 2.0;
    volatile double subnormal = minimum * half, recovered = subnormal * two;
    if (fegetround() != FE_TONEAREST || !(subnormal > 0.0 && recovered == minimum) ||
        !isfinite(dt) || dt <= 0.0) Py_RETURN_NONE;
    for (int i = 0; i < FIELDS; ++i) {
        if (PyObject_GetBuffer(data[i], views+i, PyBUF_FORMAT | PyBUF_STRIDES) < 0) goto done;
        if (!valid_field(views+i, i)) {
            result = Py_NewRef(Py_None);
            goto done;
        }
    }
    result = use_gate ? PyFloat_FromDouble(effort(views, dt, reject_above)) : Py_NewRef(Py_True);
done:
    for (int i = 0; i < FIELDS; ++i) if (views[i].obj) PyBuffer_Release(views+i);
    return result;
}

static PyMethodDef methods[] = {
    {"validate", validate, METH_VARARGS, "Validate an observation. With an optional threshold, a first-row excess returns +inf."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = { PyModuleDef_HEAD_INIT, "_piper_frontend", NULL, -1, methods };
PyMODINIT_FUNC PyInit__piper_frontend(void) { return PyModule_Create(&module); }
