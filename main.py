# import copy
# import math
# import matplotlib.pyplot as plt
# import pandas as pd
# import statistics
# import csv

#for gurobi model
from gurobipy import *
# from itertools import product

import os, sys
# import datetime
# import time
# import random

# from LP import LP
# from FOCS import FOCS, FlowNet, FlowOperations, FOCSinstance
# from OA import OA
# from Bookkeeping import Bookkeeping
# from Optimizer import Optimizer

# solvers
from src.EV_scheduler_biased import *
from src.EV_scheduler_llf import *
from src.EV_scheduler_sllf import *

# instance functions
from src.instance_generation import *

from src.shared_functions import *

import logging
logger = logging.getLogger(__name__)
 
logging.basicConfig( # write logger.info for messages and warnings, if for debugging, write logger.debug. Saved to file.
    filename= os.path.join('output/log', 'output.log'),  
    filemode='a',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# extract single day toy instance
N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time = generate_single_day_toy()
# extract multi day toy instance
N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = generate_multiday_toy()
# extract d^th day of multi day instance
availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=0)

for d in range(0,D):
    print('\n start new day d = ', d)
    # extract day d from full instance
    availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
    
    # print('availab = ')
    # print(availability)
    # print('energy = ')
    # print(energyDemand)
    # print('individuallimit = ')
    # print(individualEnergyLimit)
    # print('individyalmin = ')
    # print(individualEnergyMin)
    # print('aggregatelimit = ')
    # print(aggregateEnergyLimit)
    # print('biasES = ')
    # print(biasES)
    # print('biasEdamd = ')
    # print(biasEdemand)
    # print('arrival = ')
    # print(arrival_time)
    # print('departure = ')
    # print(departure_time)

    '''solve with offline'''
    # start timer
    #FIXME
    # solve
    rate, energy_demand = offline_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
    # stop timer
    #FIXME
    # update Yn and Zn for bias
    if d < D-1:
        biasESs[d+1] = [biasES[n] + energyDemand[n] - energy_demand[n] for n in jobs]
        biasEdemands[d+1] = [biasEdemand[n] + energyDemand[n] for n in jobs]

    '''solve with SLLF'''
    # start timer
    #FIXME
    # solve
    # rate,laxity,energy_demand,elapsed_time,current_nvec = llf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    # stop timer
    #FIXME

    '''solve with LLF'''
    # start timer
    #FIXME
    # solve
    # rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    # stop timer
    #FIXME

    print('biases')
    print(biasESs)

print('final rate')
print(rate)
# print(energy_demand)
print(energyDemands)




