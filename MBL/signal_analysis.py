import numpy as np
import math
import scipy
from matplotlib import pyplot as plt
import random

import scipy.linalg
import source as mycode
import statistics
import MUSIC

num_T = 5000
nT = 50
T= nT*math.pi
dt = T/num_T

ham = np.load('ham.npy')
eig = np.load('eig.npy')
vec = np.load('vec.npy')
init_state = np.load('init_state.npy')
Obs = np.load('Obs1.npy')
Parity = np.load('Parity.npy')
energy_data = np.load('energy_gap.npy')
amplitude_data = np.load('amplitude.npy')  


signal_list = np.load('signal_list.npy')

# signal_list = signal_list - np.sum(signal_list)/num_T

output = MUSIC.music(signal_list,0,2*math.pi,dt,8,0.006)

plt.show()








