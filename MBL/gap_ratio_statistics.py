import numpy as np
import math
import scipy
from matplotlib import pyplot as plt
import random

import scipy.linalg
import source as mycode
import statistics
from scipy.integrate import solve_ivp


ham = np.load('ham.npy')
eig_sorted = np.load('eig_sorted.npy')
L = len(eig_sorted)
energy_gaps = np.zeros(L-1)
for i in range(L-1):
    energy_gaps[i] = eig_sorted[i+1] - eig_sorted[i]

energy_gap_ratios = np.zeros(L-2)
for i in range(L-2):
    s1 = energy_gaps[i]
    s2 = energy_gaps[i+1]
    energy_gap_ratios[i] = min(s1/s2,s2/s1)


Lsq = int(math.sqrt(L))
Pr_list = np.zeros(Lsq)
r_list = np.zeros(Lsq)

for i in range(Lsq):

    r = (i+1)/Lsq 

    r_list[i] = r

    for j in range(L-2):

        if(energy_gap_ratios[j]>(r-1/(2*Lsq)) and energy_gap_ratios[j] < (r + 1/(2*Lsq))):

            Pr_list[i] = Pr_list[i] + 1


plt.scatter(r_list,Pr_list/L)
plt.show()