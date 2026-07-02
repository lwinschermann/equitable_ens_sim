import numpy as np
import pandas as pd

import logging
import os
logger = logging.getLogger(__name__)
 
logging.basicConfig( # write logger.info for messages and warnings, if for debugging, write logger.debug. Saved to file.
    filename= os.path.join('output/log', 'output.log'),  
    filemode='a',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def g(x):
    return x**2

''' ----------------bookkeeping related-------------------'''

def initialize_bookkeeping(nr_methods = 1, nr_days = 3, nr_jobs = 4, nr_ticks = 10, nr_metrics = 5, nr_objectives = 6):
    rates_all_methods = np.zeros([nr_methods, nr_days, nr_jobs, nr_ticks])
    times_all_methods = np.zeros([nr_methods, nr_days])
    objective_all_methods = np.zeros([nr_objectives, nr_methods, nr_days]) # recorded objectives in order: 
    qos_all_methods = np.zeros([nr_metrics, nr_methods, nr_days, nr_jobs]) # recorded objectives in order: relative slot es, absolute slot es, absolute slot energy demand, absolute cumulative energy demand, relative cumulative es, 
    return rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods

# use np.save for intermediate saves.
def backup_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods):
    with open('output/backups/rates_all_methods.npy', 'wb') as f:
        np.save(f, rates_all_methods)
    with open('output/backups/times_all_methods.npy', 'wb') as f:
        np.save(f, times_all_methods)
    with open('output/backups/objective_all_methods.npy', 'wb') as f:
        np.save(f, objective_all_methods)
    with open('output/backups/qos_all_methods.npy', 'wb') as f:
        np.save(f, qos_all_methods)
    # how to read them back in (hopefully never necessary) (may have to figure out how to recover last save):
    # with open('test.npy', 'rb') as f:
    #     a = np.load(f)
    #     b = np.load(f)

def daily_eval_bookkeeping(qos_all_methods, objective_all_methods, rate, energy_remain, energy_original, methodID, dayID, jobs):
    # relative es
    qos_all_methods[0][methodID][dayID] = [(energy_original[n] - energy_remain[n])/np.where(energy_original[n]==0, 1, energy_original[n]) for n in jobs] # do replace 0 by 1 safety!! #FIXME
    # absolute es
    qos_all_methods[1][methodID][dayID] = [(energy_original[n] - energy_remain[n]) for n in jobs]
    # absolute slot e demand
    qos_all_methods[2][methodID][dayID] = [energy_original[n] for n in jobs]
    # absolute cumulative e demand
    qos_all_methods[3][methodID][dayID] = [sum(qos_all_methods[2][methodID][:dayID+1][:])[n] for n in jobs]
    # relative cumulative es
    qos_all_methods[4][methodID][dayID] = [sum(qos_all_methods[1][methodID][:dayID+1][:])[n]/qos_all_methods[3][methodID][dayID][n] for n in jobs]
    

    # objective update
    # g for various alpha
    for counter, alpha in enumerate([x/10 for x in range(0,10+1)]): # note that rates are reported in energy per 15 min interval!!
        # fixed methodID and dayID. 
        print(counter, alpha)
        per_entry = g(1- alpha * ( qos_all_methods[1][methodID][dayID] / np.where(qos_all_methods[2][methodID][dayID] == 0, 1, qos_all_methods[2][methodID][dayID]) ) - (1-alpha) * ( sum(qos_all_methods[1][methodID][:dayID+1][:])/ np.where(qos_all_methods[3][methodID][dayID] == 0, 1, qos_all_methods[3][methodID][dayID])))
        objective_all_methods[counter][methodID][dayID] = per_entry[energy_original != 0].sum()   # we only consider the EVs that are present today. # FIXME should that be EVs that have been present at all before?



    return qos_all_methods, objective_all_methods

def finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx, method_suffix, data_idx, data_suffix):
    # save rates (in energy! quarterly simulations, so plot with a factor 4 off.)
    rate_header = [str('EV')+str(n) for n in range(0,rates_all_methods.shape[2])] + [str('agg')]
    rates_all_methods_agg = rates_all_methods = np.concatenate((rates_all_methods, rates_all_methods.sum(axis=2, keepdims=True)), axis=2)
    for d in range(0,rates_all_methods_agg.shape[1]):
        df = pd.DataFrame(rates_all_methods_agg[method_idx][d].T, columns=rate_header)
        df.to_csv('output/rates/rates_{}_{}_{}.csv'.format(data_suffix[data_idx],method_suffix[method_idx],d), sep = ';')

    # save times
    if len(method_suffix) != times_all_methods.shape[0]:
        logger.error('Number of method suffixes does not fit number of methods in times_all_methods. #ms, #tam = {}, {}'.format(len(method_suffix), times_all_methods.shape[0]))
    times_header = method_suffix 
    df = pd.DataFrame(times_all_methods.T, columns=times_header)
    df.to_csv('output/times/times_{}.csv'.format(data_suffix[data_idx]), sep = ';')
      
    # save objective

    # save qos

    # save qos
    qos_header = ["es_i_rel", "es_i_abs", "edemand_i_abs", "edemand_i_abs_cumulative", "es_i_rel_cumulative"]
    for d in range(0,qos_all_methods.shape[2]):
        print(qos_all_methods[:,method_idx,d,:].T)
        # print(qos_all_methods[:,method_idx,d,:].T.shape)
        # print(qos_all_methods[:,method_idx,d,:].shape)
        df = pd.DataFrame(qos_all_methods[:,method_idx,d,:].T, columns=qos_header)
        df.to_csv('output/qos/qos_{}_{}_{}.csv'.format(data_suffix[data_idx],method_suffix[method_idx],d), sep = ';') # rows = individual EV, column = specific qos metric. One file per method and day.
    # print(qos_all_methods)
    exit()
    return

'''-------------------------------------------------------------'''

