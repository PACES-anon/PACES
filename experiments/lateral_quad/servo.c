/* Planar, SI-unit inner loop and zero-disturbance motor-queue prediction.
 * Both paths use the same feedback and allocation. The benchmark independently
 * integrates the published six-state plant in Python. */
#include <math.h>

static const double g = 9.81, arm = 0.14142135623730950488;
static const double inertia = 0.020, tau = 0.035, dt = 0.005;

static double bound(double x, double lim) {
    return fmin(lim, fmax(-lim, x));
}

/* f contains initial [x,z,vx,vz,ax] for one interval, u contains [jx,az]. */
void track(const double *x, const double *actual, const double *f,
           const double *u, const double *endpoint, double s, double *raw) {
    const double j = u[0], az = u[1], ax = f[4] + s*j;
    const double vx = f[2] + s*(f[4] + 0.5*s*j), vz = f[3] + s*az;
    const double px = f[0] + s*(f[2] + s*(0.5*f[4] + s*j/6));
    const double pz = f[1] + s*(f[3] + 0.5*s*az);
    /* Track the translating nominal. Drag compensation uses current speed. */
    /* Blend into local position regulation around a stationary endpoint of the
     * installed plan. This suppresses repeated minimum-time jerk reversals on
     * small errors inside the capture region. No external mission target enters. */
    const double radius = fmax(fmax(fabs(endpoint[0]-x[0])/0.38, fabs(endpoint[1]-x[1])/0.30),
                               fmax(fabs(x[3])/0.65, fabs(x[4])/0.45));
    double blend = fmax(0.,fmin(1.,(1.4-radius)/0.7));
    blend = blend*blend*(3.-2.*blend);
    if (fabs(endpoint[2])>0.06 || fabs(endpoint[3])>0.06) blend = 0.;
    const double fx_track = ax + 3.2*(px-x[0]) + 2.9*(vx-x[3])
                          + 0.045*x[3]*fabs(x[3]);
    const double fz_track = g + az + 4.0*(pz-x[1]) + 3.2*(vz-x[4])
                          + 0.035*x[4]*fabs(x[4]);
    const double fx = (1-blend)*fx_track + blend*(3.2*(endpoint[0]-x[0])-2.9*x[3]
                                                 +0.045*x[3]*fabs(x[3]));
    const double fz = (1-blend)*fz_track + blend*(g+4.*(endpoint[1]-x[1])-3.2*x[4]
                                                 +0.035*x[4]*fabs(x[4]));
    const double measured_ax = (g+2*(actual[0]+actual[1]))*sin(x[2])-0.045*x[3]*fabs(x[3]);
    const double jerk = (1-blend)*j+blend*(-3.2*x[3]-2.9*measured_ax);
    const double pitch = bound(atan2(fx, fz), 0.52);
    const double rate = bound(jerk*fz / fmax(1., fx*fx+fz*fz), 0.7);
    const double w = 9.0, d = 1.0;
    const double accel = 2*arm*(actual[1]-actual[0])/inertia
                         - 0.014*x[5]*fabs(x[5]);
    const double edot = rate-x[5];
    /* First-order motor inverse applied to the derivative of pitch PD torque.
     * The measured torque supplies angular acceleration without differencing. */
    const double alpha = w*w*(pitch-x[2]) + 2*d*w*edot
                         + tau*(w*w*edot-2*d*w*accel);
    const double difference = inertia*(alpha+0.014*x[5]*fabs(x[5]))/(2*arm);
    const double total = (hypot(fx,fz)-g)*0.5;
    raw[0] = 0.5*(total-difference);
    raw[1] = 0.5*(total+difference);
}

static void acceleration(const double *x, const double *a, double *out) {
    double thrust = g + 2*(a[0]+a[1]);
    out[0] = thrust*sin(x[2]) - 0.045*x[3]*fabs(x[3]);
    out[1] = thrust*cos(x[2])-g - 0.035*x[4]*fabs(x[4]);
    out[2] = 2*arm*(a[1]-a[0])/inertia - 0.014*x[5]*fabs(x[5]);
}

void rollout(int n, int period, const double *x0, const double *act0,
             const double *states, const double *controls, double *pairs) {
    double x[6], a[2] = {act0[0],act0[1]};
    const double decay = exp(-dt/(2*tau));
    for (int i=0; i<6; i++) x[i] = x0[i];
    for (int k=0; k<n; k++) {
        for (int t=0; t<period; t++) {
            double raw[2], midforce[2], mid[6], dd[3], ddmid[3];
            track(x,a,states+5*k,controls+2*k,states+5*n,t*dt,raw);
            const double sum = bound(raw[0]+raw[1],0.75);
            const double diff = bound(raw[1]-raw[0],0.75);
            double *cmd = pairs+2*(k*period+t);
            cmd[0] = (sum-diff)*0.5;
            cmd[1] = (sum+diff)*0.5;
            for (int i=0; i<2; i++) {
                midforce[i] = cmd[i] + (a[i]-cmd[i])*decay;
            }
            acceleration(x,a,dd);
            for (int i=0; i<3; i++) {
                mid[i] = x[i] + 0.5*dt*x[i+3];
                mid[i+3] = x[i+3] + 0.5*dt*dd[i];
            }
            acceleration(mid,midforce,ddmid);
            for (int i=0; i<3; i++) {
                x[i] += dt*mid[i+3];
                x[i+3] += dt*ddmid[i];
            }
            for (int i=0; i<2; i++) a[i] = cmd[i] + (midforce[i]-cmd[i])*decay;
        }
    }
}
