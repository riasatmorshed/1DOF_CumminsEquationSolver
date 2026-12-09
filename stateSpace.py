# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 2026

@author: riasat
"""
#%% Packages Import
import numpy as np
import skrf as rf
from skrf.vectorFitting import VectorFitting
import control as ct
def stateSpace(w,a,b_w,Ainf,wmax):
    """
    w = omega array
    a = added mass array
    b_w = radiation damping array
    Ainf = infinite frequency added mass (from Ogilvie, after B_tau)
    wmax = highest omega used in the fit (rad/s)
    """
    k = w <= wmax #fit only the low-frequency range (the high-frequency BEM data adds a spurious pole at ~22 rad/s)
    Kjw = b_w[k] + 1j * w[k] * (a[k] - Ainf)

    # 3. Wrap it as a 1-port skrf Network (skrf works in Hz)
    f = w[k] / (2 * np.pi)
    ntw = rf.Network(frequency=rf.Frequency.from_f(f, unit='hz'), s=Kjw.reshape(-1, 1, 1))

    # 4. Fit: 2 complex pole pairs = 4 states; no constant/proportional term -> strictly proper
    vf = VectorFitting(ntw)
    vf.vector_fit(n_poles_real=0, n_poles_cmplx=2, fit_constant=False, fit_proportional=False)

    # 5. State-space matrices (real-valued)
    Ar, Br, Cr, Dr, Er = vf._get_ABCDE()
    # 4. From here on: python-control
    sys = ct.ss(Ar, Br, Cr, Dr)
    print(sys)
    print('poles  :', ct.poles(sys))     # all real parts < 0
    print('K(0)   :', ct.dcgain(sys))    # should be ~0 (zero at origin)
    print('HSV    :', ct.hsvd(sys))      # Hankel singular values (order check)
    return Ar,Br,Cr,Dr
