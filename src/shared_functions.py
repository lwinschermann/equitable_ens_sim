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

import numpy as np
import pandas as pd

import logging
import os
import itertools
import matplotlib.pyplot as plt
import scipy.stats
# from permute.core import one_sample # https://statlab.github.io/permute/user/one-sample.html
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

def initialize_bookkeeping(nr_methods = 1, nr_days = 3, nr_jobs = 4, nr_ticks = 10, nr_metrics = 17, nr_objectives = 52):
    rates_all_methods = np.zeros([nr_methods, nr_days, nr_jobs, nr_ticks])
    times_all_methods = np.zeros([nr_methods, nr_days])
    objective_all_methods = np.zeros([nr_objectives, nr_methods, nr_days]) # recorded objectives in order: 
    qos_all_methods = np.zeros([nr_metrics, nr_methods, nr_days, nr_jobs]) # recorded objectives in order: relative slot es, absolute slot es, absolute slot energy demand, absolute cumulative energy demand, relative cumulative es, 
    significance_all_methods = np.zeros([12, nr_methods]) # once for worst service, and once for 5 percentile worst services
    return rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, significance_all_methods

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
    qos_all_methods[0][methodID][dayID] = [1 if energy_original[n]==0 else (energy_original[n] - energy_remain[n])/energy_original[n] for n in jobs] # default energy served for absent EVs is 1.
    # absolute es
    qos_all_methods[1][methodID][dayID] = [(energy_original[n] - energy_remain[n]) for n in jobs]
    # absolute daily e demand
    qos_all_methods[2][methodID][dayID] = [energy_original[n] for n in jobs]
    # absolute cumulative e demand
    qos_all_methods[3][methodID][dayID] = [sum(qos_all_methods[2][methodID][:dayID+1][:])[n] for n in jobs]
    # relative cumulative es
    qos_all_methods[4][methodID][dayID] = [1 if qos_all_methods[3][methodID][dayID][n] == 0 else sum(qos_all_methods[1,methodID,:dayID+1,:])[n]/qos_all_methods[3][methodID][dayID][n] for n in jobs]
    # binary whether EV has an active session today or no
    qos_all_methods[5][methodID][dayID] = [0 if energy_original[n]==0 else 1 for n in jobs]
    # cumulative number of sessions
    qos_all_methods[6][methodID][dayID] = [sum(qos_all_methods[5][methodID][:dayID+1][:])[n] for n in jobs]
    # qos 7-10 defined below.

    # objective update
    # g for various alpha only EVs present so far
    for counter, alpha in enumerate([x/10 for x in range(0,10+1)]): # note that rates are reported in energy per 15 min interval!!
        # fixed methodID and dayID.
        per_entry = g(1- alpha * qos_all_methods[0][methodID][dayID] - (1-alpha) * qos_all_methods[4][methodID][dayID])
        objective_all_methods[counter][methodID][dayID] = per_entry[qos_all_methods[6][methodID][dayID] != 0].sum()   # we only consider the EVs that have been present so far.
        # print('objective manual = ', objective_all_methods[counter][methodID][dayID])

    # flatness (12th (therefore index 11) entry) assuming quarterly energy
    rate_agg = np.sum(rate, axis=0, keepdims=True)[0] # 96 entry long array. ready for use. 
    objective_all_methods[11][methodID][dayID] = 4 * np.sum(np.square(rate_agg))
    # peak (13th (therefore index 12) entry) in power [W] assuming quarterly energy
    objective_all_methods[12][methodID][dayID] = max(rate_agg)/4
    # avg daily rel es stuff. (14th (therefore index 13) entry) -- only considering EVs that have been present today
    objective_all_methods[13][methodID][dayID] = np.average([a for a,b in zip(qos_all_methods[0][methodID][dayID], qos_all_methods[2][methodID][dayID]) if b!=0]) 
    # worst case daily rel es stuff. (15th (therefore index 14) entry) -- only considering EVs that have been present today
    objective_all_methods[14][methodID][dayID] = min([a for a,b in zip(qos_all_methods[0][methodID][dayID], qos_all_methods[2][methodID][dayID]) if b!=0]) 
    # total absolute daily es stuff (16th (therefore index 15) entry)
    objective_all_methods[15][methodID][dayID] = sum(qos_all_methods[1][methodID][dayID])
    # total absolute cumulative edemand stuff (17th (therefore index 16) entry)
    objective_all_methods[16][methodID][dayID] = sum(qos_all_methods[3][methodID][dayID])
    # worst case cumulative es stuff (18th (therefore index 17) entry) -- only considering EVs that have been present so far
    objective_all_methods[17][methodID][dayID] = min([a for a,b in zip(qos_all_methods[4][methodID][dayID], qos_all_methods[3][methodID][dayID]) if b!=0]) 
    objective_all_methods[18][methodID][dayID] = dayID
    # average cumulative es stuff (20th and therefore index 19 entry) -- only considering EVs that have been present so far
    objective_all_methods[19][methodID][dayID] = np.mean([a for a,b in zip(qos_all_methods[4][methodID][dayID], qos_all_methods[3][methodID][dayID]) if b!=0]) 
    # median cumulative es stuff (21th and therefore index 20 entry) -- only considering EVs that have been present so far
    objective_all_methods[20][methodID][dayID] = np.median([a for a,b in zip(qos_all_methods[4][methodID][dayID], qos_all_methods[3][methodID][dayID]) if b!=0]) 
    # 95 percentile best cumulative es () -- only considering EVs that have been present so far
    objective_all_methods[21][methodID][dayID] = np.percentile([a for a,b in zip(qos_all_methods[4][methodID][dayID], qos_all_methods[3][methodID][dayID]) if b!=0], 95)
    # 5 percentile worst cumulative es () -- only considering EVs that have been present so far
    objective_all_methods[22][methodID][dayID] = np.percentile([a for a,b in zip(qos_all_methods[4][methodID][dayID], qos_all_methods[3][methodID][dayID]) if b!=0], 5)
    # 5 percentile worst daily es () -- only considering EVs that have been present so far
    objective_all_methods[23][methodID][dayID] = np.percentile([a for a,b in zip(qos_all_methods[0][methodID][dayID], qos_all_methods[3][methodID][dayID]) if b!=0], 5)
    # g for various alpha only EVs today
    for counter, alpha in enumerate([x/10 for x in range(0,10+1)]): # note that rates are reported in energy per 15 min interval!!
        # fixed methodID and dayID. 
        per_entry = g(1- alpha * qos_all_methods[0][methodID][dayID] - (1-alpha) * qos_all_methods[4][methodID][dayID])
        objective_all_methods[24+counter][methodID][dayID] = per_entry[qos_all_methods[5][methodID][dayID] != 0].sum()   # we only consider the EVs that are present today.
    # g for various alpha all EVs in the data
    for counter, alpha in enumerate([x/10 for x in range(0,10+1)]): # note that rates are reported in energy per 15 min interval!!
        # fixed methodID and dayID.
        per_entry = g(1- alpha * qos_all_methods[0][methodID][dayID] - (1-alpha) * qos_all_methods[4][methodID][dayID])
        objective_all_methods[35+counter][methodID][dayID] = per_entry.sum()   # we consider all EVs in the dataset.
    # nr sessions today
    objective_all_methods[46][methodID][dayID] = qos_all_methods[5][methodID][dayID].sum()
    # binary whether today is fully feasible (no ENS) -- implemented by checking whether today's worst service is basically 1
    objective_all_methods[47][methodID][dayID] = (objective_all_methods[14][methodID][dayID] >= 1 - 0.001).astype(int)
    # online feasibility ratio (inspired by SLLF paper)
    objective_all_methods[48][methodID][dayID] = sum(objective_all_methods[47][methodID][:dayID+1])/(dayID+1)
    # avg alpha = 1 values (short term fairness averaged)
    objective_all_methods[49][methodID][dayID] = sum(objective_all_methods[10][methodID][:dayID+1])/(dayID+1) # EVs present so far
    objective_all_methods[50][methodID][dayID] = sum(objective_all_methods[34][methodID][:dayID+1])/(dayID+1) # EVs present today
    objective_all_methods[51][methodID][dayID] = sum(objective_all_methods[45][methodID][:dayID+1])/(dayID+1) # EVs in dataset

    # binary whether ev is among the least receiving evs today -- discarded metric!!
    qos_all_methods[7][methodID][dayID] = ((qos_all_methods[5][methodID][dayID]==1) & (qos_all_methods[0][methodID][dayID]<=objective_all_methods[14][methodID][dayID]+0.0000000001)).astype(int)
    # binary whether ev is among the 5% least receiving evs today -- discarded metric!!
    qos_all_methods[8][methodID][dayID] = ((qos_all_methods[5][methodID][dayID]==1) & (qos_all_methods[0][methodID][dayID]<=objective_all_methods[23][methodID][dayID]+0.0000000001)).astype(int)
    # cumulative, how often ev was among the least receiving evs so far -- discarded metric!!
    qos_all_methods[9][methodID][dayID] = [sum(qos_all_methods[7][methodID][:dayID+1][:])[n] for n in jobs]
    # cumulative, how often ev was among the 5% least receiving evs so far -- discarded metric!!
    qos_all_methods[10][methodID][dayID] = [sum(qos_all_methods[8][methodID][:dayID+1][:])[n] for n in jobs]

    # binary whether ev is among the least receiving evs today -- filtered for ens cases only. If all EVs get full charge, we do not include that here. 
    qos_all_methods[11][methodID][dayID] = ((qos_all_methods[5][methodID][dayID]==1) & (qos_all_methods[0][methodID][dayID]<=objective_all_methods[14][methodID][dayID]+0.0000000001) & (qos_all_methods[0][methodID][dayID]<1-0.5)).astype(int) #FIXME @martijn how to define threshold
    # binary whether ev is among the 5% least receiving evs today
    qos_all_methods[12][methodID][dayID] = ((qos_all_methods[5][methodID][dayID]==1) & (qos_all_methods[0][methodID][dayID]<=objective_all_methods[23][methodID][dayID]+0.0000000001) & (qos_all_methods[0][methodID][dayID]<1-0.5)).astype(int) #FIXME @Martijn how to define threshold..... papers on acceptable ENS_
    # cumulative, how often ev was among the least receiving evs so far
    qos_all_methods[13][methodID][dayID] = [sum(qos_all_methods[11][methodID][:dayID+1][:])[n] for n in jobs]
    # cumulative, how often ev was among the 5% least receiving evs so far
    qos_all_methods[14][methodID][dayID] = [sum(qos_all_methods[12][methodID][:dayID+1][:])[n] for n in jobs]

    # statistical fairness testing using montecarlo. 
    # relative # days where was among the least receiving evs relative to # days present
    qos_all_methods[15][methodID][dayID] = [0 if qos_all_methods[6,methodID,dayID,n] == 0 else qos_all_methods[13,methodID,dayID,n]/qos_all_methods[6,methodID,dayID,n] for n in jobs]
    # relative # days where was among the 5% least receiving evs relative to # days present
    qos_all_methods[16][methodID][dayID] = [0 if qos_all_methods[6,methodID,dayID,n] == 0 else qos_all_methods[14,methodID,dayID,n]/qos_all_methods[6,methodID,dayID,n] for n in jobs]


    return qos_all_methods, objective_all_methods

'''significance testing'''
def likelihood_test(qos_all_methods, significance_all_methods, rate, energy_remain, energy_original, methodID, dayID, jobs):

    p_worst = sum(qos_all_methods[13][methodID][-1])/sum(qos_all_methods[6][methodID][-1]) # for worst qos received
    p_5 = sum(qos_all_methods[14][methodID][-1])/sum(qos_all_methods[6][methodID][-1]) # for 5 percentile worst qos received
    ni = [int(x) for x in qos_all_methods[6][methodID][-1]]
    rng = np.random.default_rng(37) # make a reproducible seed. Recommended to do it this way by https://numpy.org/doc/stable/reference/random/generator.html (July 2026)
    k_observed = np.asarray([int(x) for x in qos_all_methods[13][methodID][-1]])

    # log likelihood testing worst service
    # log likelihood of obeserved data
    loglikely_observed = np.sum(scipy.stats.binom.logpmf(k_observed, ni, p_worst))
    # log likelihood of sampled data
    trials = 100000
    loglikely_sampled = np.zeros(trials)
    for trial in range(0,trials):
        k_sampled = np.asarray(rng.binomial(ni, p_worst))
        loglikely_sampled[trial] = np.sum(scipy.stats.binom.logpmf(k_sampled, ni, p_worst))
    pvalue = np.mean(loglikely_sampled <= loglikely_observed)
    significance_all_methods[:6,methodID] = [p_worst, pvalue, round(pvalue,3), loglikely_observed, max(loglikely_sampled), min(loglikely_sampled)] 
    
    # log likelihood testing 5 percentile
    # log likelihood of obeserved data
    k_observed = np.asarray([int(x) for x in qos_all_methods[14][methodID][-1]])
    loglikely_observed = np.sum(scipy.stats.binom.logpmf(k_observed, ni, p_5))
    # log likelihood of sampled data
    trials = 100000
    loglikely_sampled = np.zeros(trials)
    for trial in range(0,trials):
        k_sampled = np.asarray(rng.binomial(ni, p_5))
        loglikely_sampled[trial] = np.sum(scipy.stats.binom.logpmf(k_sampled, ni, p_5))
    pvalue = np.mean(loglikely_sampled <= loglikely_observed)
    significance_all_methods[6:,methodID] = [p_5, pvalue, round(pvalue,3), loglikely_observed, max(loglikely_sampled), min(loglikely_sampled)] 
    return

def finalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, method_idx, method_suffix, data_idx, data_suffix, optional_prefix):
    # save rates (in energy! quarterly simulations, so plot with a factor 4 off.)
    rate_header = [str('EV')+str(n) for n in range(0,rates_all_methods.shape[2])] #+ [str('agg')]
    rates_all_methods_agg = rates_all_methods
    for d in range(0,rates_all_methods_agg.shape[1]):
        df = pd.DataFrame(rates_all_methods_agg[method_idx][d].T, columns=rate_header)
        df['agg'] = df.sum(axis = 1)
        df.to_csv('output/rates/rates_{}{}_{}_{}.csv'.format(optional_prefix,data_suffix[data_idx],method_suffix[method_idx],d), sep = ';')

    # save times
    if len(method_suffix) != times_all_methods.shape[0]:
        logger.error('Number of method suffixes does not fit number of methods in times_all_methods. #ms, #tam = {}, {}'.format(len(method_suffix), times_all_methods.shape[0]))
    times_header = method_suffix 
    df = pd.DataFrame(times_all_methods.T, columns=times_header)
    df.to_csv('output/times/times_{}{}.csv'.format(optional_prefix,data_suffix[data_idx]), sep = ';')
      
    # save objective
    obj_header = ["alpha00","alpha01","alpha02","alpha03","alpha04","alpha05","alpha06","alpha07","alpha08","alpha09","alpha10","flat","peak_W","es_rel_avg_daily","es_rel_min_daily","es_abs_total_daily","edemand_abs_total_cumu","es_rel_min_cumu","day", "es_rel_avg_cumu", "es_rel_median_cumu", "es_rel_95_cumu", "es_rel_5_cumu", "es_rel_5_daily", "alpha00todayonly","alpha01todayonly","alpha02todayonly","alpha03todayonly","alpha04todayonly","alpha05todayonly","alpha06todayonly","alpha07todayonly","alpha08todayonly","alpha09todayonly","alpha10todayonly", "alpha00ever","alpha01ever","alpha02ever","alpha03ever","alpha04ever","alpha05ever","alpha06ever","alpha07ever","alpha08ever","alpha09ever","alpha10ever", "nr_sessions_daily", "feas_binary_daily", "feas_fraction_cumu", "alpha10_avg", "alpha10_today_avg", "alpha10_ever_avg",]
    df = pd.DataFrame(objective_all_methods[:, method_idx,:].T, columns = obj_header)
    df.to_csv('output/objs/objs_{}{}_{}.csv'.format(optional_prefix, data_suffix[data_idx],method_suffix[method_idx]), sep = ';') # rows = days, column = specific KPI. One file per method.    


    # save qos
    qos_header = ["es_i_rel", "es_i_abs", "edemand_i_abs", "edemand_i_abs_cumulative", "es_i_rel_cumulative", "session_binary", "session_count_cumulative", "es_i_worst_binary", "es_i_5percentile_binary", "es_i_worst_count_cumulative", "es_i_5percentile_count_cumulative", "es_i_worst_binary_non1", "es_i_5percentile_binary_non1", "es_i_worst_count_cumulative_non1", "es_i_5percentile_count_cumulative_non1", "worst0_vs_present_i", "worst5_vs_present_i"]
    for d in range(0,qos_all_methods.shape[2]):
        # print(qos_all_methods[:,method_idx,d,:].T.shape)
        # print(qos_all_methods[:,method_idx,d,:].shape)
        df = pd.DataFrame(qos_all_methods[:,method_idx,d,:].T, columns=qos_header)
        df.to_csv('output/qos/qos_{}{}_{}_{}.csv'.format(optional_prefix,data_suffix[data_idx],method_suffix[method_idx],d), sep = ';') # rows = individual EV, column = specific qos metric. One file per method and day.
    # print(qos_all_methods)
    return

def normalize_bookkeeping(rates_all_methods, times_all_methods, objective_all_methods, qos_all_methods, nr_days, nr_methods, method_suffix, data_idx = 0, data_suffix = ["asr"], optional_prefix = ""):
    # make a normalized list of the cumulative result, relative to sllf. 
    normalized_objectives = np.zeros([11*nr_methods, nr_days]) # recorded objectives in order: 

    for m in range(0,nr_methods):
        for counter, alpha in enumerate([x/10 for x in range(0,10+1)]): # note that rates are reported in energy per 15 min interval!!
            # fixed methodID. #taken over all EVs, regardless of whether or not they have been present.
            normalized_objectives[counter*nr_methods+m] = objective_all_methods[35+counter,m,:]/objective_all_methods[35+counter,11,:]   # we consider all EVs.
            logger.debug("divide by zero errors occur in the normalized bookkeeping in the early days when sllf occurs 0 ens. ")
    norm_header = [meth+str("_") + alpha for alpha in ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"] for meth in method_suffix]
    df = pd.DataFrame(normalized_objectives.T, columns = norm_header)
    df['day'] = [i for i in range(0, nr_days)]
    df.to_csv('output/objs/normalized_objs_{}{}.csv'.format(optional_prefix, data_suffix[data_idx]), sep = ';') # rows = days, column = specific KPI. One file per method.    
    return

def finalize_likelihood(significance_all_methods, method_suffix, data_idx = 0, data_suffix = ["asr", "centrica", "dk"], optional_prefix = ""):
    df = pd.DataFrame(significance_all_methods, columns = method_suffix)
    df['legend'] = ["p_prob_worst", "p_value_worst", "p_value_worst_rounded", "ll_observed_worst", "ll_sampled_max_worst", "ll_sampled_min_worst", "p_prob_5", "p_value_5", "p_value_5_rounded", "ll_observed_5", "ll_sampled_max_5", "ll_sampled_min_5"]
    df.to_csv('output/llikelihood/ll_{}{}.csv'.format(optional_prefix, data_suffix[data_idx]), sep = ';') # rows = pvalues likelihoods etc, column = applied method. One file per data set.    
    return

def finalize_onlinefeasibility(objective_all_methods, method_suffix, data_idx = 0, data_suffix = ["asr", "centrica", "dk"], optional_prefix = ""):
    df = pd.DataFrame(columns=[data_suffix[data_idx], 'method'])
    chosen = [0,10,11,12,13,14,15,16,17]
    df['method'] = method_suffix
    df['methodid'] = [x for x in range(0,len(method_suffix))]
    df['methodidchosen'] = df['methodid'].map({x: i for i,x in enumerate(chosen)})
    df[data_suffix[data_idx]] = [objective_all_methods[48, i, -1] for i in range(0, len(method_suffix))] # obj nr 48 = feas_fraction_cumu
    df.to_csv('output/objs/onlfeas_full_{}{}.csv'.format(optional_prefix, data_suffix[data_idx]), sep = ';')
    df[df["methodid"].isin(chosen)].to_csv('output/objs/onlfeas_{}{}.csv'.format(optional_prefix, data_suffix[data_idx]), sep = ';')
    return

def gift_wrap(qos_all_methods, objective_all_methods, significance_all_methods, data_idx = 0, data_suffix = ["asr", "centrica", "dk"], optional_prefix = ""):
    with open('output/backups/objective_all_methods_{}{}.npy'.format(optional_prefix, data_suffix[data_idx]), 'wb') as f:
        np.save(f, objective_all_methods)
    with open('output/backups/qos_all_methods_{}{}.npy'.format(optional_prefix, data_suffix[data_idx]), 'wb') as f:
        np.save(f, qos_all_methods)
    with open('output/backups/ll_all_methods_{}{}.npy'.format(optional_prefix, data_suffix[data_idx]), 'wb') as f:
        np.save(f, significance_all_methods)
    # how to read them back in:
    # with open('test.npy', 'rb') as f:
    #     a = np.load(f)
    #     b = np.load(f)
    return

'''-------------------------------------------------------------'''
'''-----------------functions to be called after all data has been saved to csvs----------------'''

def postproc(method_suffix, data_suffix = ['asr', 'centrica', 'dk'], optional_prefix = ""):
    # init
    qos = []
    onlfeas = []
    objs = []

    proceed = True

    # read data
    for data_idx, datakey in enumerate(data_suffix):
        try:
            with open('output/backups/objective_all_methods_{}{}.npy'.format(optional_prefix, data_suffix[data_idx]), 'rb') as f:
                a = np.load(f)
            objs += [a]
        except:
            print('[WARNING]: In post processing, couldnt read objs for datakey = ', datakey)
            proceed = False
        try:
            with open('output/backups/qos_all_methods_{}{}.npy'.format(optional_prefix, data_suffix[data_idx]), 'rb') as f:
                a = np.load(f)
            qos += [a]
        except:
            print('[WARNING]: In post processing, couldnt read qos for datakey = ', datakey)
            proceed = False

        # read online feas
        try:
            df = pd.read_csv('output/objs/onlfeas_{}{}.csv'.format(optional_prefix, data_suffix[data_idx]), delimiter=';')
            onlfeas += [df]
        except: 
            print('[WARNING]: In post processing, couldnt read onlfeas for datakey = ', datakey)
            proceed = False

    if proceed:
        # make weighted combination of online feasibility
        nr_sessions = [sum(objs[i][46,0,:]) for i in range(0, len(data_suffix))] # nr sessions = objective_all_methods[46][methodID][dayID]
        df_onlfeas = pd.DataFrame(columns=['weighted_total', 'method', 'methodidchosen'])
        df['methodidchosen'] = [x for x in range(0,len(onlfeas[0]))]
        df['weighted_total'] = sum(onlfeas[data_idx][data_suffix[data_idx]] * (nr_sessions[data_idx]/sum(nr_sessions)) for data_idx in range(0,len(onlfeas)))
        try:
            df['weighted_nldk'] = sum(onlfeas[data_idx][data_suffix[data_idx]] * (nr_sessions[data_idx]/(nr_sessions[0]+nr_sessions[2])) for data_idx in [0,2])
        except:
            print('[WARNING]: failed to make a weighted onlfeas score for nl and dk.')    
        df.to_csv('output/objs/onlfeas_{}weightedtotal.csv'.format(optional_prefix), sep = ';')
    return 