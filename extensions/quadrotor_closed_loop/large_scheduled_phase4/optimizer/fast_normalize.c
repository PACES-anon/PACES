#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

/* Same recursive output as optimizer.worker.normalize. NumPy and unknown
   values go through that original Python function, including ndarray.tolist(). */
static PyObject *convert(PyObject *value, PyObject *fallback)
{
    if (PyFloat_CheckExact(value)) {
        return Py_NewRef(isfinite(PyFloat_AS_DOUBLE(value)) ? value : Py_None);
    }
    if (value == Py_None || PyLong_CheckExact(value) ||
        PyUnicode_CheckExact(value) || PyBool_Check(value)) {
        return Py_NewRef(value);
    }
    if (!PyList_CheckExact(value) && !PyTuple_CheckExact(value) && !PyDict_CheckExact(value)) {
        return PyObject_CallOneArg(fallback, value);
    }
    if (Py_EnterRecursiveCall(" in PACES record normalization")) {
        return NULL;
    }
    PyObject *out = NULL;
    if (PyDict_CheckExact(value)) {
        out = PyDict_New();
        Py_ssize_t pos = 0;
        PyObject *key, *item;
        while (out && PyDict_Next(value, &pos, &key, &item)) {
            PyObject *text_key = PyObject_Str(key);
            PyObject *clean = text_key ? convert(item, fallback) : NULL;
            if (!clean || PyDict_SetItem(out, text_key, clean) < 0) {
                Py_CLEAR(out);
            }
            Py_XDECREF(clean);
            Py_XDECREF(text_key);
        }
    } else {
        const int is_list = PyList_CheckExact(value);
        const Py_ssize_t n = is_list ? PyList_GET_SIZE(value) : PyTuple_GET_SIZE(value);
        out = PyList_New(n);
        for (Py_ssize_t i=0; out && i<n; i++) {
            PyObject *item = is_list ? PyList_GET_ITEM(value,i) : PyTuple_GET_ITEM(value,i);
            PyObject *clean = convert(item, fallback);
            if (clean) {
                PyList_SET_ITEM(out, i, clean);
            } else {
                Py_CLEAR(out);
            }
        }
    }
    Py_LeaveRecursiveCall();
    return out;
}

static PyObject *normalize(PyObject *module, PyObject *args)
{
    PyObject *value, *fallback;
    if (!PyArg_ParseTuple(args, "OO:normalize", &value, &fallback)) return NULL;
    return convert(value, fallback);
}

static PyMethodDef methods[] = {
    {"normalize", normalize, METH_VARARGS, "Normalize scalar containers with the original leaf fallback."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef definition = {
    PyModuleDef_HEAD_INIT, "_paces_normalize", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__paces_normalize(void) { return PyModule_Create(&definition); }
