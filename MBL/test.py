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

def h(k,t):

    return math.cos(k*t)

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

frequencies = np.load('output.npy')

for i in range(len(frequencies)):
    k_temp = frequencies[i]
    plt.scatter(k_temp,1,marker = 'o')


plt.scatter(energy_data,amplitude_data,marker = 'x')

plt.show()
