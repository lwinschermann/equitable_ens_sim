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
# extract multi day asr instance
df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = read_asr(timestep=900)
# extract d^th day of multi day instance
availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=0)

# initialize global variables for results
M = 3
method_suffix = ['offl', 'sllf', 'llf']
rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods = initialize_bookkeeping(nr_methods=M, nr_days=D, nr_jobs=N, nr_ticks=T)

def calibrate_power_limit(N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times, target_quota = 0.854): 
    # set aggregateEnergyLimits
    Lim_upper = sum(individualEnergyLimits[0])
    Lim_lower = 0
    overshoot_setpoint = Lim_upper # used to log the last recorded overshoot value
    overshoot_rate = 1
    undershoot_setpoint = Lim_lower # used to log the last recorded undershoot value
    undershoot_rate = 0

    #FIXME when testing for a full year, ran into the 'problem' that feasibility is limited by individual powers as well. Impossible to achieve more than 83% success.
    while Lim_upper - Lim_lower > 1:
        
        print('\n')
        aggregateEnergyLimits = [[Lim_lower + (Lim_upper - Lim_lower)/2 for x in range(0,T)] for d in range(0,D)]

        # initialize counter 
        nr_successes = 0
        # solve with SLLF
        for d in range(0,D):
            # print('d = ', d)
            # extract day
            availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
            # solve day
            rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
            if sum(energy_demand) < 0.0001:
                nr_successes += 1
        # evaluate successrate
        rate_successes = nr_successes/D
        if rate_successes < target_quota:
            undershoot_setpoint = Lim_lower + (Lim_upper - Lim_lower)/2
            undershoot_rate = rate_successes
            Lim_lower = Lim_lower + (Lim_upper - Lim_lower)/2
        else:
            overshoot_setpoint = Lim_lower + (Lim_upper - Lim_lower)/2
            overshoot_rate = rate_successes
            Lim_upper = Lim_lower + (Lim_upper - Lim_lower)/2

        # print('success rate = ', rate_successes)
        # print('lim lower = ', Lim_lower)
        # print('lim upper = ', Lim_upper)
        # print(D)
    
    # choose between last recorded over and undershoot (criterium: absolute closer to target)
    candidate_setpoints = np.array([overshoot_setpoint, undershoot_setpoint])
    candidate_rates = np.array([overshoot_rate, undershoot_rate])
    setpoint_index = np.argmin(np.array([abs(overshoot_rate - target_quota), abs(undershoot_rate - target_quota)])) 

    # warning if success rate outside of tolerance.
    if abs(candidate_rates[setpoint_index] - target_quota) > 0.01:
        print('[WARNING]: Your set powerlimit achieves successrates that significantly deviate from the target quota. {} (achieved) vs. {} (target)'.format(candidate_rates[setpoint_index], target_quota))
        logger.info('[WARNING]: Your set powerlimit achieves successrates that significantly deviate from the target quota. {} (achieved) vs. {} (target)'.format(candidate_rates[setpoint_index], target_quota))
        
    return candidate_setpoints[setpoint_index]

x = calibrate_power_limit(N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times, target_quota = 0.854)


exit()


backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)
'''solve with offline'''
print('start OFFL')
for d in range(0,D):
    print('\n start new day d = ', d)
    # extract day d from full instance
    availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)

    # start timer
    tic = time.time()
    # solve
    rate, energy_demand = offline_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
    # stop timer
    times_all_methods[0][d] = time.time() - tic
    # save results
    rates_all_methods[0][d] = rate
    # update Yn and Zn for bias
    if d < D-1:
        biasESs[d+1] = [biasES[n] + energyDemand[n] - energy_demand[n] for n in jobs]
        biasEdemands[d+1] = [biasEdemand[n] + energyDemand[n] for n in jobs]
    qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=0, dayID=d, jobs=jobs)

finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 0, method_suffix = method_suffix)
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
    # rate,laxity,energy_demand,elapsed_time,current_nvec = llf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    # stop timer
    times_all_methods[1][d] = time.time() - tic
    # save results
    rates_all_methods[1][d] = rate
    qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=1, dayID=d, jobs=jobs)

finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 0, method_suffix = method_suffix)
backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)
print(qos_all_methods)
# print(objective_all_methods)
print(biasESs)
print(biasEdemands)
exit()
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
    times_all_methods[2][d] = time.time() - tic
    # save results
    rates_all_methods[2][d] = rate
finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 0, method_suffix = method_suffix)
backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

'''solve with edf'''

'''solve with rep (remaining energy proportional)'''

'''solve with es (equal share)'''

'''solve with olp (online linear program)'''

'''solve with oa (our formulation)'''



# save results to csv
# aggregate rates


#FIXME toy example too fast in sllf and llf to record time per day.