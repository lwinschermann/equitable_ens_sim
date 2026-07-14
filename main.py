# import copy
# import math
# import matplotlib.pyplot as plt
import pandas as pd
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
from src.EV_scheduler_fcfs import *
from src.EV_scheduler_edf import *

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

optional_prefix = "halfcap_"

# extract single day toy instance
N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time = generate_single_day_toy()
# extract multi day toy instance
N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = generate_multiday_toy()
# extract multi day asr instance
df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = read_asr(timestep=900)
# extract d^th day of multi day instance
availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=0)

# initialize global variables for results
method_suffix = ['offl_a00', 'offl_a01', 'offl_a02', 'offl_a03', 'offl_a04', 'offl_a05', 'offl_a06', 'offl_a07', 'offl_a08', 'offl_a09', 'offl_a10', 'sllf', 'llf', 'edf', 'rep', 'es', 'fcfs', 'olp', 'oa']
M = len(method_suffix)
data_suffix = ['asr']
rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods = initialize_bookkeeping(nr_methods=M, nr_days=D, nr_jobs=N, nr_ticks=T)

backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

# FIXME data idx placeholder depending on dataset. not hardcoded. 

'''solve with offline'''
for alpha in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
    print('start OFFL with alpha ', alpha)    
    for d in range(0,D):
        print('\n start new day d = ', d)
        # extract day d from full instance
        availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
        print(biasES)
        print(biasEdemand)
        # start timer
        tic = time.time()
        # solve
        rate, energy_demand = offline_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
        # stop timer
        times_all_methods[int(10*alpha)][d] = time.time() - tic
        # save results
        rates_all_methods[int(10*alpha)][d] = rate
        # update Yn and Zn for bias
        if d < D-1:
            biasESs[d+1] = [biasES[n] + energyDemand[n] - energy_demand[n] for n in jobs]
            biasEdemands[d+1] = [biasEdemand[n] + energyDemand[n] for n in jobs]
        qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=int(10*alpha), dayID=d, jobs=jobs)

    finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = int(10*alpha), method_suffix = method_suffix, data_idx = 0, data_suffix = data_suffix, optional_prefix = optional_prefix)
    backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

'''solve with SLLF'''
print('start SLLF')
for d in range(0,D):
    # print('\n start new day d = ', d)
    # extract day d from full instance
    availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)

    # start timer
    tic = time.time()
    # solve
    rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    # stop timer
    times_all_methods[11][d] = time.time() - tic
    # save results
    rates_all_methods[11][d][:, :len(rate[0])] = rate
    qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=11, dayID=d, jobs=jobs)

finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 11, method_suffix = method_suffix, data_idx = 0, data_suffix = data_suffix, optional_prefix = optional_prefix)
backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)


'''solve with LLF'''
print('start LLF')
for d in range(0,D):
    # print('\n start new day d = ', d)
    # extract day d from full instance
    availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)

    # start timer
    tic = time.time()
    # solve
    # rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    # stop timer
    times_all_methods[12][d] = time.time() - tic
    # save results FIXME there is no eval here???
    rates_all_methods[12][d][:, :len(rate[0])] = rate
finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 12, method_suffix = method_suffix, data_idx = 0, data_suffix = data_suffix, optional_prefix=optional_prefix)
backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

'''solve with edf'''
print('start EDF')
for d in range(0,D):
    print('\n start new day d = ', d)
    # extract day d from full instance
    availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)

    # start timer
    tic = time.time()
    # solve
    rate, energy_demand = edf_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
    # stop timer
    times_all_methods[13][d] = time.time() - tic
    # save results
    rates_all_methods[13][d] = rate
    qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=13, dayID=d, jobs=jobs)

finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 13, method_suffix = method_suffix, data_idx = 0, data_suffix = data_suffix, optional_prefix=optional_prefix)
backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

'''solve with rep (remaining energy proportional)'''

'''solve with es (equal share)'''

'''solve with fcfs? Mostly because it is actually used by practitioners.'''
print('start FCFS')
for d in range(0,D):
    print('\n start new day d = ', d)
    # extract day d from full instance
    availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)

    # start timer
    tic = time.time()
    # solve
    rate, energy_demand = fcfs_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
    # stop timer
    times_all_methods[16][d] = time.time() - tic
    # save results
    rates_all_methods[16][d] = rate
    qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=16, dayID=d, jobs=jobs)

finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 16, method_suffix = method_suffix, data_idx = 0, data_suffix = data_suffix, optional_prefix=optional_prefix)
backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

'''solve with olp (online linear program)'''

'''solve with oa (our formulation)'''

#FIXME normalize cumu objective based on sllf.
# make a normalized list of the cumulative result, relative to sllf. 
nr_days = 23
nr_methods = M
normalized_objectives = np.zeros([11*nr_methods, nr_days]) # recorded objectives in order: 

for m in range(0,M):
    for counter, alpha in enumerate([x/10 for x in range(0,10+1)]): # note that rates are reported in energy per 15 min interval!!
        # fixed methodID and dayID. #FIXME only those that are present today?? or have been present at all? USE CORRECTED ENTITY
        normalized_objectives[counter*nr_methods+m] = objective_all_methods[counter,m,:]/objective_all_methods[counter,11,:]   # we only consider the EVs that are present today. # FIXME should that be EVs that have been present at all before?
norm_header = [meth+str("_") + alpha for alpha in ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"] for meth in method_suffix]
df = pd.DataFrame(normalized_objectives.T, columns = norm_header)
#FIXME make asr a read in again. 
df.to_csv('output/objs/normalized_obj_{}{}.csv'.format(optional_prefix, "asr"), sep = ';') # rows = days, column = specific KPI. One file per method.    

