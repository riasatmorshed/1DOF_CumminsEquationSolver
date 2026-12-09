# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 20:07:12 2026

@author: riasa
"""
import autograd.numpy as np
def radIRF(w,b_w,t):
    """
    w = omega array
    b_w = radiation damping array
    t = time array
    n = total number of delta w (freqeuncy.shape)
    """
    m = t.shape
    b_i_tau = np.zeros(m)
    n = w.shape[0]
    for j in range(1, n):
        del_wi = w[j] - w[j-1]
        del_bi = b_w[j] - b_w[j-1]
        m_i = del_bi / del_wi
        c_i = b_w[j-1] - m_i * w[j-1]
        b_i = m_i * w[j] + c_i

        # Zero lag: cos(omega * 0) = 1
        b_i_tau[0] += b_i * del_wi

        # Positive lags
        b_i_del_tau_temp = b_i * (
            np.sin(w[j] * t[1:]) - np.sin(w[j-1] * t[1:])
        ) / t[1:]

        b_i_tau[1:] += b_i_del_tau_temp

    b_i_tau *= 2 / np.pi
    return b_i_tau

def radDamp(B_tau, idx, xdot,delta_tau):
    """ B_tau = impulse response function
    delta_tau = delta t
    idx = current time-step
    xdot = velocity at current time-step
    """
    B_tau_time = delta_tau * np.sum(B_tau[:idx+1]*xdot[idx::-1])
    return B_tau_time