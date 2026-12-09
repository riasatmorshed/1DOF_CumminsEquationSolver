# -*- coding: utf-8 -*-
"""
Created on Sun Jul  5 13:26:52 2026
     Regular wave condition, 1-DOF Cummins equation solver
@author: riasat
"""
#%% Packages Import
import autograd.numpy as np
import matplotlib.pyplot as plt
import radiation as rad
import hydro
import solver
#%% Wave Condition
H = 0.038 #wave height
Tp = 2.063; #
wp = 2*np.pi*1/Tp
fp = 1/Tp

#%% Global Variable
tf = 100 # Final Time
delta_t = 0.0002
m = int(tf/delta_t)+1 #time-step counter
t = np.linspace(0,tf,m)

#%% bem file read : Hydrodynamic Parameter


filepath = r"C:\Users\mdriasatmorshed\OneDrive - Virginia Tech\EquationOfMotion_CumminsEquation\schmitt_bemOnly_wRotation.nc"
w,a,b_w,Fext_mag,Fext_phase = hydro.hydroExtraction(filepath,wp)
n = w.shape[0] #delta omega (frequency counter)
Ainf,Ainf_list = hydro.infAddedMass(w, a, b_w, t, wp, delta_t)
F_ext = hydro.extForce(Fext_mag, Fext_phase, Tp, H, t)
C = 10.76 #Nm/rad #hardcoded about center of rotation
I = 0.1423 # about center of rotation



#%% Radiation Impulse Response Function
print("Start! Calculating the Radiation Impulse Response Function")
B_tau = rad.radIRF(w,b_w,t)
print("Done! Radiation Impulse Response Function")

plt.figure()
plt.plot(t,B_tau)
plt.xlabel("Time (s)")
plt.ylabel(r"$\int_{0}^{\infty} B(\tau)\dot{x}(t-\tau)\,d\tau$")
plt.title("Radiation Impulse Response Function")
#%%
plt.figure()
plt.plot(t,Ainf_list)
plt.xlabel("Time (s)")
plt.ylabel(r"$A_infty (t)$")
plt.title("Infinity added Mass Calculation")

#%%
x,v = solver.cumminsTimeMarch(t, delta_t, w, b_w, F_ext, Ainf_list, C, I)

#%%
plt.figure()
plt.plot(t,np.rad2deg(x))
plt.xlabel("Time (s)")
plt.ylabel(r"Rotation Angle (degrees)")
plt.title("OSWEC Response")