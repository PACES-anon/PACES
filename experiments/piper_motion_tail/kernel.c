/* Binary64 PiPER screening on the published six-axis grid. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <fenv.h>

#ifdef __FAST_MATH__
#error "PiPER interval checks require ordinary IEEE binary64 arithmetic"
#endif
#include <math.h>
#include <string.h>

#define J 6
#define NX 12
#define CAP 12
#define G 0x1p-39
#define PAD 0x1p-970
#define STATE_ERR 0x1p-27
#define TORQUE_ERR 0x1p-42
#define TAU_W 0.003

static int ordinary_arithmetic(void) {
    /* Volatile inputs and output exercise the current thread FP environment.
       Test the input and output subnormal modes before each new certificate. */
    volatile double smallest_normal=DBL_MIN, half=0.5, two=2.0;
    volatile double subnormal=smallest_normal*half;
    volatile double recovered=subnormal*two;
    return fegetround()==FE_TONEAREST && subnormal>0.0 && recovered==smallest_normal;
}
static PyObject *ordinary(PyObject *self, PyObject *unused) {
    return PyBool_FromLong(ordinary_arithmetic());
}

/* Native double, arbitrary strides; memcpy also accepts unaligned NumPy buffers. */
static int array(PyObject *o, Py_buffer *v, int nd, int d0, int d1, int d2) {
    if (PyObject_GetBuffer(o, v, PyBUF_FORMAT | PyBUF_STRIDES) < 0) return 0;
    if (v->ndim != nd || v->itemsize != sizeof(double) || strcmp(v->format, "d") != 0 ||
        v->suboffsets != NULL || v->shape[0] != d0 ||
        (nd > 1 && v->shape[1] != d1) || (nd > 2 && v->shape[2] != d2)) {
        PyErr_SetString(PyExc_ValueError, "unsupported PiPER binary64 buffer");
        return 0;
    }
    return 1;
}
static double val(const Py_buffer *v, int i, int j, int k) {
    const char *p = (const char *)v->buf + i*v->strides[0];
    double x;
    if (v->ndim > 1) p += j*v->strides[1];
    if (v->ndim > 2) p += k*v->strides[2];
    memcpy(&x, p, sizeof(x));
    return x;
}
static void close_views(Py_buffer *v, size_t n) {
    for (size_t i=0; i<n; ++i) if (v[i].obj) PyBuffer_Release(&v[i]);
}
static double running_weight(int j) { return j < J ? 80.0 : 0.45; }
static double terminal_weight(int j) { return j < J ? 10.0 : 0.06; }

/* Admission feature only. This function is never a source of pruning evidence. */
static PyObject *effort(PyObject *self, PyObject *args) {
    PyObject *m, *q, *dq;
    Py_buffer v[3] = {{0}};
    double dt, result = INFINITY;
    if (!PyArg_ParseTuple(args,"OOOd",&m,&q,&dq,&dt)) return NULL;
    if (!(dt>0.0 && dt<=1.0)) return PyFloat_FromDouble(INFINITY);
    if (!array(m,&v[0],2,J,J,0) || !array(q,&v[1],2,CAP+1,J,0) ||
        !array(dq,&v[2],2,CAP+1,J,0)) goto done;
    double T=8.0*dt, x[J], dv[J], xx=0.0, vv=0.0;
    for (int i=0; i<J; ++i) {
        double v0=val(&v[2],0,i,0), v1=val(&v[2],CAP,i,0);
        x[i]=(val(&v[1],CAP,i,0)-val(&v[1],0,i,0))-0.5*T*(v0+v1);
        dv[i]=v1-v0;
    }
    for (int i=0; i<J; ++i) {
        double mx=0.0,mv=0.0;
        for (int j=0; j<J; ++j) {
            double a=val(&v[0],i,j,0);
            mx += a*x[j]; mv += a*dv[j];
        }
        xx += mx*mx; vv += mv*mv;
    }
    result=TAU_W*(12.0/(T*T*T)*xx+vv/T)/(8.0*dt*0.02);
done:
    close_views(v,3);
    return PyErr_Occurred() ? NULL : PyFloat_FromDouble(result);
}

static int bounded(const Py_buffer *v, double bound) {
    /* Avoid recalculating strides at each element of the lifted map. */
    if (PyBuffer_IsContiguous(v, 'C')) {
        const char *p=(const char *)v->buf;
        for (Py_ssize_t i=0; i<v->len; i+=sizeof(double)) {
            double x;
            memcpy(&x, p+i, sizeof(x));
            if (!(fabs(x)<=bound)) return 0;
        }
    } else {
        int n1=v->ndim>1?v->shape[1]:1, n2=v->ndim>2?v->shape[2]:1;
        for (int i=0; i<v->shape[0]; ++i) for (int j=0; j<n1; ++j)
            for (int k=0; k<n2; ++k) if (!(fabs(val(v,i,j,k))<=bound)) return 0;
    }
    return 1;
}
static PyObject *supported(PyObject *self, PyObject *args) {
    PyObject *b,*s,*r,*bias,*tau;
    double dt;
    int result=0;
    Py_buffer v[5]={{0}};
    if (!PyArg_ParseTuple(args,"OOOOOd",&b,&s,&r,&bias,&tau,&dt)) return NULL;
    if (!(dt>0.0 && dt<=1.0) || !ordinary_arithmetic()) Py_RETURN_FALSE;
    if (!array(b,&v[0],2,CAP+1,NX,0) || !array(s,&v[1],3,CAP+1,NX,CAP*J) ||
        !array(r,&v[2],2,CAP+1,NX,0) || !array(bias,&v[3],1,J,0,0) ||
        !array(tau,&v[4],2,J,2,0)) goto done;
    result=bounded(&v[0],64.0) && bounded(&v[1],8.0) && bounded(&v[2],64.0) &&
           bounded(&v[3],64.0) && bounded(&v[4],64.0);
done:
    close_views(v,5);
    return PyErr_Occurred()?NULL:PyBool_FromLong(result);
}
/* Trial cost for scheduling. Its value cannot exclude a candidate. */
static PyObject *estimate(PyObject *self, PyObject *args) {
    int k; PyObject *b,*r; Py_buffer v[2]={{0}}; double cost=0.0;
    if (!PyArg_ParseTuple(args,"iOO",&k,&b,&r)) return NULL;
    if (k!=4 && k!=8) {PyErr_SetString(PyExc_ValueError,"unsupported prefix length"); return NULL;}
    if (!array(b,&v[0],2,CAP+1,NX,0) || !array(r,&v[1],2,CAP+1,NX,0)) goto done;
    for (int i=0; i<k; ++i) for (int j=0; j<NX; ++j) {
        double e=val(&v[0],i,j,0)-val(&v[1],i,j,0);
        cost+=(e*e)*running_weight(j);
    }
done:
    close_views(v,2);
    return PyErr_Occurred()?NULL:PyFloat_FromDouble(cost);
}

/* The original guarded D(y), for an arbitrary binary64 proposal. The domain test
   in screening._supported precedes use. Prefix lengths and constants are fixed by
   the Python dispatcher. All product sums use the reduction error budget G. */
static PyObject *prefix(PyObject *self, PyObject *args) {
    PyObject *e0,*s0,*y0;
    int k;
    double result=0.0;
    Py_buffer v[3]={{0}};
    if (!PyArg_ParseTuple(args,"iOOO",&k,&e0,&s0,&y0)) return NULL;
    if (k!=4 && k!=8) {
        PyErr_SetString(PyExc_ValueError,"unsupported prefix length");
        return NULL;
    }
    int rows=NX*k, cols=J*(k-1);
    if (!array(e0,&v[0],1,rows,0,0) || !array(s0,&v[1],2,rows,cols,0) ||
        !array(y0,&v[2],1,rows,0,0)) goto done;
    double h[J*7]={0}, h_mag[J*7]={0};
    double dot=0.0, mag_e=0.0, weighted_y=0.0, norm_y=0.0;
    for (int i=0; i<rows; ++i) {
        double e=val(&v[0],i,0,0), y=val(&v[2],i,0,0);
        if (!(fabs(y)<=0x1p20)) goto done;
        dot += y*e;
        mag_e += fabs(y)*fabs(e);
        weighted_y += (y*y)*(1.0/running_weight(i%NX));
        norm_y += fabs(y);
        for (int j=0; j<cols; ++j) {
            double sij=val(&v[1],i,j,0);
            h[j] += sij*y;
            h_mag[j] += fabs(sij)*fabs(y);
        }
    }
    double norm_h=0.0, h2=0.0;
    for (int j=0; j<cols; ++j) {
        double h_upper=nextafter(fabs(h[j])+(G*h_mag[j]+PAD),INFINITY);
        norm_h += h_upper; h2 += h_upper*h_upper;
    }
    double penalty=weighted_y+h2/TAU_W+(2.0*STATE_ERR)*norm_y+(2.0*TORQUE_ERR)*norm_h;
    double guard=G*(4.0*mag_e+2.0*penalty)+PAD;
    double lower=(2.0*dot-penalty-guard)*(1.0-G)-PAD;
    if (isfinite(lower) && lower>0.0) result=lower;
done:
    close_views(v,3);
    return PyErr_Occurred() ? NULL : PyFloat_FromDouble(result);
}

/* Identical feasible-witness and rounding checks to screening._upper. */
static PyObject *upper(PyObject *self, PyObject *args) {
    int n;
    double dt, incumbent, result=INFINITY;
    PyObject *u0,*b0,*s0,*r0,*bias0,*j0,*t0;
    Py_buffer v[7]={{0}};
    if (!PyArg_ParseTuple(args,"iddOOOOOOO",&n,&dt,&incumbent,&u0,&b0,&s0,&r0,&bias0,&j0,&t0)) return NULL;
    if (!(dt>0.0 && dt<=1.0) || !isfinite(incumbent)) return PyFloat_FromDouble(INFINITY);
    if (n<1 || n>CAP) {
        PyErr_SetString(PyExc_ValueError,"unsupported candidate length");
        return NULL;
    }
    if (!array(u0,&v[0],2,n,J,0) || !array(b0,&v[1],2,CAP+1,NX,0) ||
        !array(s0,&v[2],3,CAP+1,NX,CAP*J) || !array(r0,&v[3],2,CAP+1,NX,0) ||
        !array(bias0,&v[4],1,J,0,0) || !array(j0,&v[5],2,J,2,0) ||
        !array(t0,&v[6],2,J,2,0)) goto done;
    double rel[J*CAP], effort2=0.0, running=0.0, end=0.0;
    for (int t=0; t<n; ++t) for (int j=0; j<J; ++j) {
        double cmd=val(&v[0],t,j,0);
        if (!(cmd>=val(&v[6],j,0,0) && cmd<=val(&v[6],j,1,0))) goto done;
        rel[J*t+j]=cmd-val(&v[4],j,0,0);
        double magnitude=nextafter(fabs(rel[J*t+j])+TORQUE_ERR,INFINITY);
        effort2 += magnitude*magnitude;
    }
    for (int t=0; t<=n; ++t) for (int j=0; j<NX; ++j) {
        double shift=0.0;
        for (int a=0; a<n*J; ++a) shift+=val(&v[2],t,j,a)*rel[a];
        double x=val(&v[1],t,j,0)+shift;
        if (t>0 && j<J) {
            double lo=nextafter(x-STATE_ERR,-INFINITY), hi=nextafter(x+STATE_ERR,INFINITY);
            if (!(lo>=val(&v[5],j,0,0) && hi<=val(&v[5],j,1,0))) goto done;
        }
        double err=x-val(&v[3],t<n?t:CAP,j,0);
        double mag=nextafter(fabs(err)+STATE_ERR,INFINITY);
        if (t<n) running += (mag*mag)*running_weight(j);
        else end += (mag*mag)*terminal_weight(j);
    }
    double score=dt*(n*0.02+(running+TAU_W*effort2))+end;
    double witness=nextafter(score*(1.0+G)+PAD,INFINITY);
    if (isfinite(witness)) result=fmax(incumbent,witness);
done:
    close_views(v,7);
    return PyErr_Occurred() ? NULL : PyFloat_FromDouble(result);
}

static PyMethodDef methods[] = {
    {"ordinary",ordinary,METH_NOARGS,"Check rounding and gradual underflow on the calling thread."},
    {"effort",effort,METH_VARARGS,"Gate feature using the two endpoint states."},
    {"supported",supported,METH_VARARGS,"Check the same coefficient domain as the Python checker."},
    {"estimate",estimate,METH_VARARGS,"Evaluate the unconstrained trial cost for scheduling."},
    {"prefix",prefix,METH_VARARGS,"Validate the original common dual witness."},
    {"upper",upper,METH_VARARGS,"Validate the incumbent in the frozen lifted model."},
    {NULL,NULL,0,NULL}
};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_kernel",NULL,-1,methods};
PyMODINIT_FUNC PyInit__kernel(void) {
    if (FLT_RADIX!=2 || DBL_MANT_DIG!=53 || DBL_MAX_EXP!=1024 || FLT_EVAL_METHOD!=0 || sizeof(double)!=8) {
        PyErr_SetString(PyExc_ImportError,"expected IEEE binary64 doubles");
        return NULL;
    }
    return PyModule_Create(&module);
}
