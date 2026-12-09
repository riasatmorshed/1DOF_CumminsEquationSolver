# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 20:13:52 2026

@author: riasat
"""
import wecopttool as wot
import numpy as np

def hydroExtraction(filepath,wp):
    filepath = r"C:\Users\riasa\OneDrive - Virginia Tech\EquationOfMotion_CumminsEquation\schmitt_bemOnly_wRotation.nc"
    bem_file = wot.read_netcdf(filepath)
    w = bem_file.omega.values #omega = rad/s
    #n = w.shape[0] #delta omega (frequency counter)
    b_w = bem_file['radiation_damping'][:,4,4].values
    a = bem_file['added_mass'][:,4,4].values

    #C = 10.76 #Nm/rad #hardcoded about center of rotation

    #I = 0.1423 # about center of rotation
    F_ext_compl = bem_file['excitation_force'][:,0,4].values
    Fext_wp = np.interp(wp, w, F_ext_compl.real) + 1j*np.interp(wp, w, F_ext_compl.imag)
    Fext_mag = np.abs(Fext_wp)
    Fext_phase = np.angle(Fext_wp)
    
    return w,a,b_w,Fext_mag,Fext_phase

def infAddedMass (w,a,b_w,t,wp,delta_t):
    #n = w.shape[0] #delta omega (frequency counter)
    from radiation import radIRF
    B_tau = radIRF(w,b_w,t)
    a_w = np.interp(wp,w,a) 
    q_k = B_tau * np.sin(wp * t) * delta_t
    Ainf_list = a_w + 1/wp * np.cumsum(q_k)
    Ainf = Ainf_list[-1]
    return Ainf, Ainf_list

def extForce(Fext_mag,Fext_phase,Tp,H,t):
    m = t.shape[0]
    ramp_li = []
    F_ext = np.zeros((m))
    wp = (2*np.pi)/Tp
    F_ext = H/2 * Fext_mag* np.cos(wp*t-Fext_phase)    #as per capytaine convention
    ramp_li = [1/2 * (1-(np.cos((np.pi)/(2*Tp)*t[i]))) if t[i]<10*Tp else 1 for i in range(m)] # this is a list 
    F_ext *= ramp_li
    return F_ext