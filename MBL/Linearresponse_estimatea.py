import numpy as np
import math
import scipy
from matplotlib import pyplot as plt
import random

import scipy.linalg
import source as mycode
import statistics

def h(eps,k_temp,t):

    return eps*math.cos(k_temp*t)

def JordanWigner_ci(i,num):

    dim = 2**num

    X = mycode.SingleX(i,num)
    Z = mycode.SingleZ(i,num)
    Y = 1j*X.dot(Z)

    Sum_Z = np.zeros((dim,dim),dtype = complex)
    for j in range(i):
        Sum_Z = Sum_Z + mycode.SingleZ(j,num) - np.identity(dim)
    Product_Z = scipy.linalg.expm(1j*math.pi*Sum_Z/2)


    return Product_Z.dot(X + 1j*Y)/2

def JordanWinger_neighbor_hopping(i,num):


    XX = mycode.XX_pair(num,i,i+2)
    YY = mycode.YY_pair(num,i,i+2)
    Z = mycode.SingleZ(i+1,num)

    return 0.5*(XX + YY).dot(Z)

def JordanWigner_ni(i,num):

    dim = 2**num 

    return 0.5*(np.identity(dim) - mycode.SingleZ(i,num))

num_sites = 4
dim = 2**num_sites

ham = np.load('ham.npy')
Ground_space_projector = np.load('init_state.npy')
Obs1 = np.load('Obs1.npy')
Obs2 = np.load('Obs2.npy')
Obs3 = 0.5*(Obs1 + Obs2)
Obs4 = 0.5*(Obs1 - Obs2)
Parity = np.load('Parity.npy')
energy_data = np.load('energy_gap.npy')
amplitude_data = np.load('amplitude.npy')  
plt.scatter(energy_data,amplitude_data,marker = 'x')

num_K = 100
K_list = np.zeros(num_K)
DA_list = np.zeros(num_K)
DA_sym_list = np.zeros(num_K)

num_T = 2000
nT = 100
T= nT*math.pi
dt = T/num_T
eps = 0.01
obs_fixed = mycode.trace(Ground_space_projector.dot(Parity),dim).real

for nk in range(num_K):

    print(nk)

    k_temp = 2*math.pi*nk/num_K

    O_axis = np.zeros(num_T)
    evolved_state = Ground_space_projector

    for n in range(num_T):

        t = (n+1)*dt

        H_temp = ham + h(eps,k_temp,t-0.5*dt)*Obs1
        Evolution_dt = scipy.linalg.expm(-1j*H_temp*dt)
        evolved_state = Evolution_dt.dot(evolved_state.dot(np.conj(Evolution_dt).T))
        obs_temp = mycode.trace(evolved_state.dot(Parity),dim).real 

        O_axis[n] = abs(obs_temp - obs_fixed)

    K_list[nk] = k_temp 
    DA_list[nk] = np.sum(O_axis)/T

# np.save('K_list.npy',K_list)
# np.save('DA_list.npy',DA_list)
plt.plot(K_list,DA_list,label = 'Obs1')



plt.legend()
plt.show()

