/* Explicit forward Euler step of the pinned HOP quadrotor. Motor saturation
 * and the wrench mixer are shared with the Python benchmark before entry. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <math.h>
#include <float.h>

static PyObject *step(PyObject *self, PyObject *args) {
    PyArrayObject *state, *wrench;
    double dt;
    if (!PyArg_ParseTuple(args, "O!O!d", &PyArray_Type, &state,
                          &PyArray_Type, &wrench, &dt)) return NULL;
    if (PyArray_TYPE(state) != NPY_DOUBLE || PyArray_SIZE(state) != 12 ||
        PyArray_TYPE(wrench) != NPY_DOUBLE || PyArray_SIZE(wrench) != 4 ||
        !PyArray_ISCARRAY_RO(state) || !PyArray_ISCARRAY_RO(wrench) ||
        !PyArray_ISNOTSWAPPED(state) || !PyArray_ISNOTSWAPPED(wrench)) {
        Py_RETURN_NONE; /* use the NumPy implementation for other array layouts */
    }
    const double *x = PyArray_DATA(state), *u = PyArray_DATA(wrench);
    double norm_sq = 0.;
    int invalid = 0;
    for (int k = 0; k < 12; ++k) {
        invalid |= !isfinite(x[k]);
        norm_sq += x[k]*x[k];
    }
    for (int k = 0; k < 4; ++k) invalid |= !isfinite(u[k]);
    const double pitch = x[7];
    double cp = invalid ? 1. : cos(pitch);
    /* At either guard boundary use exactly the upstream norm and numpy.cos. */
    if (fabs(norm_sq - 1e12) <= 64*DBL_EPSILON*1e12 ||
        fabs(fabs(cp) - 1e-3) <= 16*DBL_EPSILON) Py_RETURN_NONE;
    npy_intp size = 12;
    PyArrayObject *out = (PyArrayObject *)PyArray_SimpleNew(1, &size, NPY_DOUBLE);
    if (!out) return NULL;
    double *next = PyArray_DATA(out);
    if (invalid || norm_sq > 1e12 || fabs(cp) < 1e-3) {
        for (int i = 0; i < 12; ++i) next[i] = NAN;
        return (PyObject *)out;
    }
    const double roll=x[6], yaw=x[8], p=x[9], q=x[10], r=x[11];
    const double sr=sin(roll), cr=cos(roll), sp=sin(pitch), tp=tan(pitch);
    const double sy=sin(yaw), cy=cos(yaw);
    /* Only the third column of Rz Ry Rx multiplies nonzero body thrust. */
    double body_z[3] = {sy*sr + (cy*sp)*cr, -cy*sr + (sy*sp)*cr, cp*cr};
    double omega_dot[3] = {
        50.*(u[1] - (q*(.04*r) - r*(.02*q))) - .01*p,
        50.*(u[2] - (r*(.02*p) - p*(.04*r))) - .01*q,
        25.*(u[3] - (p*(.02*q) - q*(.02*p))) - .01*r
    };
    double angle_dot[3] = {p+(sr*tp)*q+(cr*tp)*r, cr*q-sr*r,
                           (sr/cp)*q+(cr/cp)*r};
    for (int i = 0; i < 3; ++i) {
        double acc = ((body_z[i]*u[0]) - (i == 2 ? 9.81 : 0.)) - .05*x[3+i];
        next[i] = x[i] + dt*x[3+i];
        next[3+i] = x[3+i] + dt*acc;
        next[6+i] = x[6+i] + dt*angle_dot[i];
        next[9+i] = x[9+i] + dt*omega_dot[i];
    }
    return (PyObject *)out;
}

static PyMethodDef methods[] = {
    {"step", step, METH_VARARGS, "Advance 12 states for a precomputed four-component wrench."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_paces_flight", NULL, -1, methods};
PyMODINIT_FUNC PyInit__paces_flight(void) {
    import_array();
    return PyModule_Create(&module);
}
