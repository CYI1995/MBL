import numpy as np
import math
import scipy
from matplotlib import pyplot as plt
import random

import scipy.linalg
import source as mycode
import statistics

# def h(eps,k_temp,t):

#     return eps*math.cos(k_temp*t)

def h(t):

    v = math.exp(-2*t*t/(math.pi*math.pi))*math.cos(math.pi*t)

    return math.sqrt(math.pi/8)*v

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


def find_closest_idx(energy_data,k):

    new_list = np.zeros(len(energy_data))
    for i in range(len(energy_data)):
        new_list[i] = abs(energy_data[i] - k)

    return np.argmin(new_list)


num_sites = 4
dim = 2**num_sites

ham = np.load('ham.npy')
eig = np.load('eig.npy')
vec = np.load('vec.npy')
init_state = np.load('init_state.npy')
Obs = np.load('Obs1.npy')
Parity = np.load('Parity.npy')
energy_data = np.load('energy_gap.npy')
amplitude_data = np.load('amplitude.npy')  

# dim = 2
# ham = np.array([[1,0],[0,-1]])
# init_state = np.array([[0,0],[0,1]])
# Obs = np.array([[0,1],[1,0]])


num_T = 5000
nT = 50
T= nT*math.pi
dt = T/num_T
eps = 0.01
obs_fixed = mycode.trace(init_state.dot(Obs),dim).real



T_axis = np.zeros(num_T)
O_axis = np.zeros(num_T)

Kick_Operator = scipy.linalg.expm(-1j*Obs*math.pi/2)
evolved_state = Kick_Operator.dot(init_state)

for n in range(num_T):

    t = (n+1)*dt

    # H_temp = ham + eps*h(t-0.5*dt)*Obs
    Evolution_dt = scipy.linalg.expm(-1j*ham*dt)
    evolved_state = Evolution_dt.dot(evolved_state.dot(np.conj(Evolution_dt).T))

    # U0t = scipy.linalg.expm(1j*ham*t)
    # state_to_measure = U0t.dot(evolved_state)
    # obs_temp = mycode.trace(state_to_measure.dot(Obs),dim).real 

    obs_temp = mycode.trace(evolved_state.dot(Obs),dim).real 

    T_axis[n] = t
    O_axis[n] = obs_temp - obs_fixed

plt.plot(T_axis,O_axis,label = 'k')


np.save('signal_list.npy',O_axis/eps)

plt.legend()
plt.show()

