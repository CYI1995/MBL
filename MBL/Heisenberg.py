import numpy as np
import math
import scipy
from matplotlib import pyplot as plt
import random

import scipy.linalg
import source as mycode
import statistics
from scipy.integrate import solve_ivp

def schrodinger_ode(t, psi, H0_dense, H_drive_op_dense, A, omega):

    H_t = H0_dense + A * np.cos(omega * t) * H_drive_op_dense
    dpsi_dt = -1j * H_t @ psi
    return dpsi_dt


num_sites = 10
dim = 2**num_sites

W = 100
Jz = 1
Jx = 1

h = np.random.normal(0,W,num_sites)

H_dis = np.zeros((dim,dim),dtype = complex)
for i in range(num_sites):
    H_dis = H_dis + h[i]*mycode.SingleZ(i,num_sites)



H_XXZ = np.zeros((dim,dim),dtype = complex)
for i in range(num_sites-1):
    H_XXZ = H_XXZ + Jx*mycode.XX_pair(num_sites,i,i+1)
    H_XXZ = H_XXZ + Jx*mycode.YY_pair(num_sites,i,i+1)
    H_XXZ = H_XXZ + Jz*mycode.ZZ_pair(num_sites,i,i+1)

np.save('ham.npy',H_XXZ - H_dis)

eig,vec = np.linalg.eig(H_XXZ - H_dis)

eig_sorted = np.zeros(dim)
idx_sorted = np.argsort(eig)


for i in range(dim):
    idx = idx_sorted[i]
    eig_sorted[i] = eig[idx].real


np.save('eig_sorted.npy',eig_sorted)
