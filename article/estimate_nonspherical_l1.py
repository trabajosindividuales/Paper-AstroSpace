"""Preliminary degree-two sensitivity; standard-library Python only.

Circular, coplanar, principal axes aligned with the rotating frame.
Mars: J2=0.00196045, R=3396.2 km (NASA Mars Fact Sheet).
Phobos: homogeneous ellipsoid, full axes 26,22.8,18.1 km, as quoted
in Aslanov (2021), doi:10.1007/s11071-021-06226-4.
This is a shape-based approximation, NOT a measured gravity solution.
Higher degrees, libration, eccentricity, plasma and electrode flexibility
are omitted. Electrodes are recentered on each corrected equilibrium.
The mean motion includes first-order mutual quadrupole terms; interactions
between quadrupoles are omitted consistently with the degree-two estimate.
"""
from decimal import Decimal as D, getcontext
import json
from pathlib import Path

getcontext().prec = 45
MU = D('1.661030656052e-8')
A_KM = D('9378')
ELL_M = D('12.2435')
ZERO = D(0)
# U_2/GM = (Kx*x*x+Ky*y*y+Kz*z*z)/r**5.
# Each K already includes the reference-radius-squared factor.
MARS_K = tuple(v * D('0.00196045') * (D('3396.2')/A_KM)**2
               for v in (D('.5'), D('.5'), D('-1')))
axes2 = [D(v)**2 for v in ('13', '11.4', '9.05')]
PHOBOS_K = tuple((3*v-sum(axes2))/10/A_KM**2 for v in axes2)
NONE = (ZERO, ZERO, ZERO)

def bisect(f, lo, hi):
    flo = f(lo)
    assert flo*f(hi) < 0
    for _ in range(150):
        mid = (lo+hi)/2
        fm = f(mid)
        if fm == 0:
            return mid
        if flo*fm > 0:
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo+hi)/2

def model(km, kp):
    n2 = 1+3*(km[0]+kp[0])
    def force(x):
        d1, d2 = x+MU, 1-MU-x
        return n2*x-(1-MU)*(1/d1**2+3*km[0]/d1**4)+MU*(1/d2**2+3*kp[0]/d2**4)
    x = bisect(force, D('.995'), D('.999'))
    h = [n2, n2, ZERO]
    for mass, distance, k in ((1-MU,x+MU,km),(MU,1-MU-x,kp)):
        h[0] += mass*(2/distance**3+12*k[0]/distance**5)
        h[1] += mass*(-1/distance**3+(2*k[1]-5*k[0])/distance**5)
        h[2] += mass*(-1/distance**3+(2*k[2]-5*k[0])/distance**5)
    # Independent differentiation checks: force derivative, trace Laplace.
    step = D('1e-12')
    numerical_xx = (force(x+step)-force(x-step))/(2*step)
    assert abs(numerical_xx-h[0]) < D('1e-14')
    def potential(point):
        xx, yy, zz = point
        value = n2*(xx*xx+yy*yy)/2
        for mass, center, k in ((1-MU,-MU,km),(MU,1-MU,kp)):
            vec = (xx-center,yy,zz)
            r2 = sum(v*v for v in vec)
            r = r2.sqrt()
            value += mass*(1/r+sum(ki*v*v for ki,v in zip(k,vec))/r**5)
        return value
    center = [x,ZERO,ZERO]
    for axis in range(3):
        plus,minus = center.copy(),center.copy()
        plus[axis] += step
        minus[axis] -= step
        estimate = (potential(plus)-2*potential(center)+potential(minus))/step**2
        assert abs(estimate-h[axis]) < D('1e-13')
    assert abs(sum(h)-2*n2) < D('1e-35')
    assert abs(force(x)) < D('1e-35')
    return x, n2, h, force

def stable(k, h):
    a,b,d = h[0]-4*k, h[1]+2*k, h[2]+2*k
    p,q = 4-a-b,a*b
    return d < 0 and p > 0 and q > 0 and p*p-4*q > 0

def intervals(h):
    a,b,d = h
    # Discriminant: (4-a-b+2k)^2-4(a-4k)(b+2k).
    c0 = (4-a-b)**2-4*a*b
    c1 = 4*(4-a-b)-8*a+16*b
    disc = c1*c1-144*c0
    bounds = [ZERO, a/4, -b/2, -d/2, (a+b-4)/2]
    if disc >= 0:
        bounds.extend([(-c1-disc.sqrt())/72, (-c1+disc.sqrt())/72])
    bounds = sorted(set(v for v in bounds if v >= 0))
    return [[float(lo),float(hi)] for lo,hi in zip(bounds,bounds[1:])
            if stable((lo+hi)/2,h)]

def run():
    x0, n20, h0, _ = model(NONE,NONE)
    c = (h0[0]-1)/2
    baseline = intervals(h0)
    assert abs(baseline[0][0]-float((c-1)/2)) < 1e-12
    assert abs(baseline[0][1]-baseline[0][0]-1/18) < 1e-12
    rows=[]
    for name,km,kp in [('point_masses',NONE,NONE),('Mars_J2',MARS_K,NONE),
                       ('Phobos_quadrupole',NONE,PHOBOS_K),('both',MARS_K,PHOBOS_K)]:
        x,n2,h,f=model(km,kp)
        hn=[v/n2 for v in h]
        shift=(x-x0)*A_KM*1000
        linear=-f(x0)/h0[0]*A_KM*1000
        rows.append(dict(model=name,phobos_distance_km=float((1-MU-x)*A_KM),
            shift_toward_phobos_m=float(shift),first_order_shift_m=float(linear),
            first_order_error_m=float(linear-shift),n_squared_ratio=float(n2),
            normalized_gravity_hessian=[float(v) for v in hn],
            central_spatial_stability_kappa=intervals(hn),
            fixed_charge_cases=[dict(kappa_point_model=float(k),kappa_corrected=float(k/n2),
                 stable=stable(k/n2,hn)) for k in (D('1.52'),D('2.1'))]))
    result=dict(description=__doc__,mass_ratio=float(MU),separation_km=float(A_KM),
                electrode_half_separation_m=float(ELL_M),baseline_c=float(c),
                sources=['https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html',
                         'https://doi.org/10.1007/s11071-021-06226-4'],
                checks='root residual, finite-difference force derivative and all three potential curvatures, Laplace trace, classical stability window',
                cases=rows)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    run()
