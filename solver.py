# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 20:44:23 2026

@author: riasat
"""
import autograd.numpy as np
import radiation as rad

def cumminsTimeMarch(t,delta_t,w,b_w,F_ext,Ainf_list,C,I):
    m = t.shape[0]
    B_tau = rad.radIRF(w, b_w, t)
    

    
    B_rad = np.zeros((m)) #Radiation Damping Force Term
    x = np.zeros((m))
    v = np.zeros((m))
    Ft = np.zeros((m))
    
    for i in range(0,m-1):
        
        #============Radiation Damping Part Calculation============#
    
        B_rad[i] = rad.radDamp(B_tau,i,v,delta_t)
    
        #============Total Force Part Calculation============#
        Ft[i] = F_ext[i]-B_rad[i]-C*x[i]
        #============Time Marching Algorithm: Explicit (Forward Euler)============#
        if abs(Ft[i]) > 1e6:
            print(i, t[i], Ft[i], B_rad[i], F_ext[i], x[i], v[i])
            break
        v[i+1] = Ft[i]/(I+Ainf_list[-1]) * delta_t + v[i]
        x[i+1] = v[i+1] * delta_t + x[i] #here, i am not using v[i], it is using v[i+1]- updated velocity- hence, semi-implicit
        if i%100==0:
            print(f"Time: {t[i]: 0.2f} s")
    return x,v