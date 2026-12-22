#    Electric Vehicle Charging Simulation Code
#    Part of AHEAD project - code developed by 
#    Leoni Winschermann, Technical University of Denmark, lewin@dtu.dk
#    
#    Copyright © 2026 Technical University of Denmark
#    This library is free software; you can redistribute it and/or
#    modify it under the terms of the GNU Lesser General Public
#    License as published by the Free Software Foundation; either
#    version 2.1 of the License, or (at your option) any later version.
#
#    This library is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
#    Lesser General Public License for more details.
#
#    You should have received a copy of the GNU Lesser General Public
#    License along with this library; if not, write to the Free Software
#    Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301
#    USA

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
from src.EV_scheduler_es import *
from src.EV_scheduler_rep import *
from src.EV_scheduler_bench import *

# instance functions
from src.instance_generation import *

from src.shared_functions import *

import logging
logger = logging.getLogger(__name__)

#FIXME logging does not work as intended in individual files. 
logging.basicConfig( # write logger.info for messages and warnings, if for debugging, write logger.debug. Saved to file.
    filename= os.path.join('output/log', 'output.log'),  
    filemode='a',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

optional_prefix = "calibrated_year_"
run_sim = True
resource_augmentation = True


data_idx = 3
data_suffix = ['asr', 'centrica', 'dk', 'sample']

if data_idx == 0: 
    # extract multi day asr instance
    df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = read_asr(timestep=900, new_read=True)
elif data_idx == 1:
    # extract multi day centrica instance
    df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = read_centrica(timestep=900, new_read=True)
elif data_idx == 2:
    # extract multi day dk instance
    df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = read_dk(timestep=900, new_read=True)
elif data_idx == 3:
    # extract multi day dk instance
    df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = read_sample(timestep=900, new_read=True)
else:
    # extract multi day toy instance
    N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times = generate_multiday_toy()

# initialize global variables for results
method_suffix = ['offl_a00', 'offl_a01', 'offl_a02', 'offl_a03', 'offl_a04', 'offl_a05', 'offl_a06', 'offl_a07', 'offl_a08', 'offl_a09', 'offl_a10', 'sllf', 'llf', 'edf', 'rep', 'es', 'fcfs', 'offl_bench', 'olp', 'oa']
M = len(method_suffix)
rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, significance_all_methods = initialize_bookkeeping(nr_methods=M, nr_days=D, nr_jobs=N, nr_ticks=T)

backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

if run_sim:

    '''solve with offline'''
    for alpha in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]:
        print('start OFFL with alpha ', alpha)    
        for d in range(0,D):
            # print('\n start new day d = ', d)
            # extract day d from full instance
            availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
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
        likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=int(10*alpha), dayID=d, jobs=jobs)
        finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = int(10*alpha), method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)
        backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    # '''solve with SLLF'''
    # print('start SLLF')
    # for d in range(0,D):
    #     # print('\n start new day d = ', d)
    #     # extract day d from full instance
    #     availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
    #     # start timer
    #     tic = time.time()
    #     # solve
    #     rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    #     # stop timer
    #     times_all_methods[11][d] = time.time() - tic
    #     # save results
    #     rates_all_methods[11][d][:, :len(rate[0])] = rate
    #     qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=11, dayID=d, jobs=jobs)

    # likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=11, dayID=d, jobs=jobs)
    # finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 11, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)
    # backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    # '''solve with LLF'''
    # print('start LLF')
    # for d in range(0,D):
    #     # print('\n start new day d = ', d)
    #     # extract day d from full instance
    #     availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)

    #     # start timer
    #     tic = time.time()
    #     # solve 
    #     rate,laxity,energy_demand,elapsed_time,current_nvec = llf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
    #     # stop timer
    #     times_all_methods[12][d] = time.time() - tic
    #     # save results 
    #     rates_all_methods[12][d][:, :len(rate[0])] = rate
    #     qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=12, dayID=d, jobs=jobs)
    # likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=12, dayID=d, jobs=jobs)
    # finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 12, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix=optional_prefix)
    # backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    '''solve with edf'''
    print('start EDF')
    for d in range(0,D):
        # print('\n start new day d = ', d)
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
    likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=13, dayID=d, jobs=jobs)
    finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 13, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix=optional_prefix)
    backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    '''solve with rep (remaining energy proportional)'''
    print('start REP')
    for d in range(0,D):
        # print('\n start new day d = ', d)
        # extract day d from full instance
        availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
        if d == 0:
            energyDemand[0] = 10000
        # start timer
        tic = time.time()
        # solve
        rate, energy_demand = rep_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
        # stop timer
        times_all_methods[14][d] = time.time() - tic
        # save results
        rates_all_methods[14][d] = rate
        qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=14, dayID=d, jobs=jobs)
    likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=14, dayID=d, jobs=jobs)
    finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 14, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix=optional_prefix)
    backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    '''solve with es (equal share)'''
    print('start ES')
    for d in range(0,D):
        # print('\n start new day d = ', d)
        # extract day d from full instance
        availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
        if d == 0:
            energyDemand[0] = 10000
        # start timer
        tic = time.time()
        # solve
        rate, energy_demand = es_charging(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
        # stop timer
        times_all_methods[15][d] = time.time() - tic
        # save results
        rates_all_methods[15][d] = rate
        qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=15, dayID=d, jobs=jobs)
    likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=15, dayID=d, jobs=jobs)
    finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 15, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix=optional_prefix)
    backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    '''solve with fcfs? Mostly because it is actually used by practitioners.'''
    print('start FCFS')
    for d in range(0,D):
        # print('\n start new day d = ', d)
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
    likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=16, dayID=d, jobs=jobs)
    finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 16, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix=optional_prefix)
    backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    '''solve with offline lp (minimize absolute ens)'''
    print('start offline bench (min abs ens)')    
    for d in range(0,D):
        # print('\n start new day d = ', d)
        # extract day d from full instance
        availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
        # start timer
        tic = time.time()
        # solve
        rate, energy_demand = offline_bench(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
        # stop timer
        times_all_methods[17][d] = time.time() - tic
        # save results
        rates_all_methods[17][d] = rate
        qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=17, dayID=d, jobs=jobs)
    likelihood_test(qos_all_methods, significance_all_methods, rate, energy_demand, energyDemand, methodID=17, dayID=d, jobs=jobs)
    finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx = 17, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)
    backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods)

    '''solve with olp (online linear program)'''

    '''solve with oa (our formulation)'''

    '''final bookkeeping steps'''
    normalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, nr_days = D, nr_methods = M, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)
    finalize_likelihood(significance_all_methods, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)
    finalize_onlinefeasibility(objective_all_methods, method_suffix = method_suffix, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)
    # save np.arrays as binaries for future reference. Final backup, if you will ;)
    gift_wrap(qos_all_methods, objective_all_methods, significance_all_methods, data_idx = data_idx, data_suffix = data_suffix, optional_prefix = optional_prefix)

    '''post-running all could compile more stuff like this'''
    postproc(method_suffix = method_suffix, data_suffix = data_suffix, optional_prefix = optional_prefix)

if resource_augmentation:
    original_limit = aggregateEnergyLimits.copy() # shape DxT
    augmentation_factors = [-30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]

    try:
        with open('output/backups/ra_{}.npy'.format(optional_prefix), 'rb') as f:
            objs_augmentations = np.load(f)
        # check if dimensions match. else obj reset.
        if (objs_augmentations.shape[0] == len(data_suffix) + 1) & (objs_augmentations.shape[1] == len(augmentation_factors)):
            pass
        else: 
            objs_augmentations = np.zeros([len(data_suffix) + 1, len(augmentation_factors)])# len(dataindices) + 1 x nr augmentations
    except:
        objs_augmentations = np.zeros([len(data_suffix) + 1, len(augmentation_factors)])# len(dataindices) + 1 x nr augmentations
    try:
        with open('output/backups/ra_N_{}.npy'.format(optional_prefix), 'rb') as f:
            N_backups = np.load(f)
        # check if dimensions match. else obj reset.
        if len(N_backups) != len(data_suffix):
            N_backups = np.zeros([len(data_suffix)])
    except:
        N_backups = np.zeros([len(data_suffix)])

    # same thing for separate ES recording
    try:
        with open('output/backups/ra_es_{}.npy'.format(optional_prefix), 'rb') as f:
            objs_augmentations_es = np.load(f)
        # check if dimensions match. else obj reset.
        if (objs_augmentations_es.shape[0] == len(data_suffix) + 1) & (objs_augmentations_es.shape[1] == len(augmentation_factors)):
            pass
        else: 
            objs_augmentations_es = np.zeros([len(data_suffix) + 1, len(augmentation_factors)])# len(dataindices) + 1 x nr augmentations
    except:
        objs_augmentations_es = np.zeros([len(data_suffix) + 1, len(augmentation_factors)])# len(dataindices) + 1 x nr augmentations
        print('first time here')
    try:
        with open('output/backups/ra_es_N_{}.npy'.format(optional_prefix), 'rb') as f:
            N_backups = np.load(f)
        # check if dimensions match. else obj reset.
        if len(N_backups) != len(data_suffix):
            N_backups = np.zeros([len(data_suffix)])
    except:
        N_backups = np.zeros([len(data_suffix)])

    N_backups[data_idx] = D

    for x in augmentation_factors:
        aggregateEnergyLimits = [[int((1 + x/100)*original_limit[d][t]) for t in range(0,T)] for d in range(0,D)] # in Wh
        print('augmentation factor x = ', (1 + x/100))

        alpha = 0
        for d in range(0,D):
            availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
            tic = time.time()
            rate, energy_demand = offline_bench(N, T, alpha, jobs, availability, individualEnergyLimit, individualEnergyMin, energyDemand, aggregateEnergyLimit, biasES, biasEdemand)
            times_all_methods[17][d] = time.time() - tic
            rates_all_methods[17][d] = rate
            qos_all_methods, objective_all_methods = daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_demand, energyDemand, methodID=17, dayID=d, jobs=jobs)
        # save onl feasability
        objs_augmentations[data_idx][augmentation_factors.index(x)] = int(round(100*objective_all_methods[48, 17, -1],0)) # obj nr 48 = feas_fraction_cumu
        # save ens percentage
        objs_augmentations_es[data_idx][augmentation_factors.index(x)] = int(round(100*(sum(map(np.sum, qos_all_methods[1, 17]))/sum(map(np.sum, qos_all_methods[2, 17]))),0)) # qos nr 1 = es_i_abs, qos nr 2 = edemand_i_abs

    # make weighted just like that. Note only the current data contribution is updated. 
    weights = N_backups/sum(N_backups)
    objs_augmentations[-1,:] = np.sum(objs_augmentations[:-1,:] * weights[:,None], axis=0)
    objs_augmentations = np.round(objs_augmentations).astype(int)
    objs_augmentations_es[-1,:] = np.sum(objs_augmentations_es[:-1,:] * weights[:,None], axis=0)
    objs_augmentations_es = np.round(objs_augmentations_es).astype(int)

    print("objs augmentations = ",objs_augmentations)
    print("objs augmentations es = ",objs_augmentations_es)

    # save npy
    with open('output/backups/ra_{}.npy'.format(optional_prefix), 'wb') as f:
        np.save(f, objs_augmentations)
    with open('output/backups/ra_N_{}.npy'.format(optional_prefix), 'wb') as f:
        np.save(f, N_backups)

    # save csv
    df = pd.DataFrame(objs_augmentations, columns = augmentation_factors)
    df.to_csv('output/objs/ra_{}.csv'.format(optional_prefix), sep = ';', index = False, header = False) # rows = pvalues likelihoods etc, column = applied method. One file per data set.    

    # save npy
    with open('output/backups/ra_es_{}.npy'.format(optional_prefix), 'wb') as f:
        np.save(f, objs_augmentations_es)
    with open('output/backups/ra_es_N_{}.npy'.format(optional_prefix), 'wb') as f:
        np.save(f, N_backups)

    # save csv
    df = pd.DataFrame(objs_augmentations_es, columns = augmentation_factors)
    df.to_csv('output/objs/ra_es_{}.csv'.format(optional_prefix), sep = ';', index = False, header = False) # rows = pvalues likelihoods etc, column = applied method. One file per data set.    
