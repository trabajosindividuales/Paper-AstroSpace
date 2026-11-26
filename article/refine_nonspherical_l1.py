"""Exact homogeneous-ellipsoid gravity sensitivity for Mars-Phobos L1.

Extends estimate_nonspherical_l1.py; uses NumPy, no SciPy.
Positive gravitational potential convention, acceleration = grad(U).
Ellipsoid formula: U=3 GM/4 integral_lambda^infinity
(1-sum(x_i^2/(a_i^2+u)))/sqrt(prod(a_i^2+u)) du.
Source: https://arxiv.org/abs/1505.04970 (Di Fratta, 2016).
Sources for constants and baseline assumptions are in the preceding script.

The ellipsoid is homogeneous, synchronous, with its long axis toward Mars.
Mars retains only J2; orbital eccentricity and physical libration are omitted.
The mean motion includes exact ellipsoid--point-Mars interaction plus the
Mars-J2--point-Phobos correction. Mixed extended-body/J2 terms are omitted.
Electrodes are prescribed and recentered on each gravitational equilibrium.
This is a converged calculation within a shape model, not measured Phobos
gravity, a mission validation, or a bound on total physical error.
"""
import json
from pathlib import Path
import numpy as np
from estimate_nonspherical_l1 import D, MU, A_KM, MARS_K, PHOBOS_K, intervals, model, NONE

MU_F, SEP = float(MU), float(A_KM)
AXES = np.array([13.,11.4,9.05])

class Ellipsoid:
    def __init__(self, axes=AXES, nodes=96):
        self.axes2 = np.asarray(axes)**2
        z,w = np.polynomial.legendre.leggauss(nodes)
        self.t = (z+1)/2
        self.w = w/2

    def field(self, position):
        """Return potential, acceleration, Hessian per unit GM, km units."""
        x = np.asarray(position,dtype=float)
        r2 = x@x
        if np.sum(x*x/self.axes2) <= 1:
            raise ValueError('Exterior points only')
        lo,hi = 0.,r2
        for _ in range(70):
            mid=(lo+hi)/2
            if np.sum(x*x/(self.axes2+mid)) > 1:
                lo=mid
            else:
                hi=mid
        lam=(lo+hi)/2
        # u=lam+r^2*(1/t^2-1) maps infinity to t=0 smoothly.
        b=r2+(self.axes2[:,None]+lam-r2)*self.t**2
        delta=np.sqrt(np.prod(b,axis=0))
        integ=(2*r2*self.t**2/(b*delta))@self.w
        potential=.75*np.sum(self.w*2*r2*(1-np.sum(x[:,None]**2*self.t**2/b,axis=0))/delta)
        g=-1.5*x*integ
        v=x/(self.axes2+lam)
        lower_delta=np.sqrt(np.prod(self.axes2+lam))
        h=-1.5*np.diag(integ)+3*np.outer(v,v)/(lower_delta*(v@v))
        return potential,g,h

def eigenvalues(h,kappa):
    stiffness=np.diag(h)+np.diag([-4*kappa,2*kappa,2*kappa])
    coriolis=np.array([[0.,2.,0.],[-2.,0.,0.],[0.,0.,0.]])
    matrix=np.block([[np.zeros((3,3)),np.eye(3)],[stiffness,coriolis]])
    return np.linalg.eigvals(matrix)

def solve(nodes=96, include_mars=True):
    body=Ellipsoid(nodes=nodes)
    km=np.array([float(v) for v in MARS_K]) if include_mars else np.zeros(3)
    # Relative mean motion, with the mixed J2/extended-shape interaction omitted.
    n2=-body.field([SEP,0,0])[1][0]*SEP**2+3*km[0]
    def force(distance):
        d1=1-distance/SEP
        return n2*(1-MU_F-distance/SEP)-(1-MU_F)*(1/d1**2+3*km[0]/d1**4)-MU_F*SEP**2*body.field([distance,0,0])[1][0]
    lo,hi=13.001,25.
    flo=force(lo)
    assert flo*force(hi)<0
    for _ in range(65):
        mid=(lo+hi)/2
        if force(mid)*flo>0:
            lo=mid
        else:
            hi=mid
    distance=(lo+hi)/2
    d1=1-distance/SEP
    mars_h=(1-MU_F)*np.array([2/d1**3+12*km[0]/d1**5,
           -1/d1**3+(2*km[1]-5*km[0])/d1**5,
           -1/d1**3+(2*km[2]-5*km[0])/d1**5])
    h=(mars_h+MU_F*SEP**3*np.diag(body.field([distance,0,0])[2])+[n2,n2,0])/n2
    windows=intervals([D(str(v)) for v in h])
    # All open windows verified against eigenvalues of the full 6x6 matrix.
    for low,high in windows:
        assert np.max(np.abs(eigenvalues(h,(low+high)/2).real))<1e-10
    return dict(phobos_distance_km=distance,n_squared_ratio=n2,
                normalized_gravity_hessian=h.tolist(),
                central_spatial_stability_kappa=windows,
                windows_in_baseline_charge_parameter=[[a*n2,b*n2] for a,b in windows],
                fixed_charge_spectra={str(k):[[float(z.real),float(z.imag)] for z in eigenvalues(h,k/n2)] for k in (1.52,2.1)},
                force_residual=force(distance))

def validate():
    body=Ellipsoid(nodes=128)
    x=np.array([18.,2.,1.])
    pot,g,h=body.field(x)
    step=1e-3
    eye=np.eye(3)*step
    gn=np.array([(body.field(x+v)[0]-body.field(x-v)[0])/(2*step) for v in eye])
    hn=np.column_stack([(body.field(x+v)[1]-body.field(x-v)[1])/(2*step) for v in eye])
    err_g=np.max(np.abs(gn-g))/np.max(np.abs(g))
    err_h=np.max(np.abs(hn-h))/np.max(np.abs(h))
    assert err_g<1e-7 and err_h<1e-7
    assert abs(np.trace(h))<1e-15
    sphere=Ellipsoid([10.,10.,10.],128)
    u,gs,hs=sphere.field(x)
    r=np.linalg.norm(x)
    assert np.isclose(u,1/r,rtol=1e-13)
    assert np.allclose(gs,-x/r**3,rtol=1e-13,atol=1e-16)
    assert np.allclose(hs,3*np.outer(x,x)/r**5-np.eye(3)/r**3,rtol=1e-12,atol=1e-16)
    # Far-field agreement with the earlier quadrupole, errors decay as r^-4.
    far=[]
    qx=float(PHOBOS_K[0])*SEP**2
    for r in (100.,200.):
        exact=-body.field([r,0,0])[1][0]
        approx=1/r**2+3*qx/r**4
        far.append(abs(exact-approx)/exact)
    assert far[0]/far[1]>15
    return dict(off_axis_gradient_relative_error=err_g,off_axis_hessian_relative_error=err_h,
                spherical_limit='passed',laplace_trace=float(np.trace(h)),
                far_field_quadrupole_relative_errors=far)

def run():
    checks=validate()
    x0,_,_,_=model(NONE,NONE)
    d0=float((1-MU-x0)*A_KM)
    xq,_,_,_=model(MARS_K,PHOBOS_K)
    dq=float((1-MU-xq)*A_KM)
    result=dict(description=__doc__,validation=checks,baseline_distance_km=d0,
                quadrupole_both_distance_km=dq,cases={})
    for name,flag in [('Phobos_exact',False),('Mars_J2_Phobos_exact',True)]:
        low,high=solve(64,flag),solve(128,flag)
        high['quadrature_distance_difference_m']=1000*abs(low['phobos_distance_km']-high['phobos_distance_km'])
        high['quadrature_hessian_max_difference']=float(np.max(np.abs(np.array(low['normalized_gravity_hessian'])-high['normalized_gravity_hessian'])))
        assert high['quadrature_distance_difference_m']<1e-5
        assert high['quadrature_hessian_max_difference']<1e-9
        high['shift_away_from_phobos_m']=1000*(high['phobos_distance_km']-d0)
        if flag:
            high['distance_difference_from_quadrupole_m']=1000*(high['phobos_distance_km']-dq)
        assert abs(high['force_residual'])<1e-14
        result['cases'][name]=high
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    run()
