import pandas as pd
import datetime as dt
import math 
import numpy as np

from src.EV_scheduler_sllf import *

import os
import logging
logger = logging.getLogger(__name__)
 
logging.basicConfig( # write logger.info for messages and warnings, if for debugging, write logger.debug. Saved to file.
    filename= os.path.join('output/log', 'output.log'),  
    filemode='a',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

"""define toy instance"""
def generate_single_day_toy():
    N = 4 # total number of EVs
    T = 10 # total number of timesteps *(later 96)
    tau = 1/4 # timeStep/timeBase, e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    availability = [[0,1,2,3], [6,7,8,9], [0,1,2], [6,7,8,9]]
    energyDemand = [10000,30000,10000,30000] # in Wh
    individualEnergyLimit = [3000,6000,3000,6000] # in Wh
    individualEnergyMin = [0 for n in jobs] # in Wh
    aggregateEnergyLimit = [5000 for x in range(0,T)] # in Wh
    biasES = [300000,20000] # Yn in current overleaf version in Wh
    biasEdemand = [300000,20000] # Zn in current overleaf version # FIXME add sanity check demand >= energy served for all j. in Wh
    alpha = 0

    arrival_time = [min(availability[n]) for n in jobs]
    departure_time = [max(availability[n]) for n in jobs]

    return N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time

"""define toy instance accross multiple days"""
def generate_multiday_toy():
    print("generate multi day")
    N = 4 # total number of EVs
    T = 10 # total number of timesteps *(later 96)
    D = 3
    tau = 1/4 # timeStep/timeBase, e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    availabilities = [[[0,6,0,6],[0,6,0,6],[0,6,0,6]],[[3,9,2,9],[3,9,2,9],[3,9,2,9]]]
    energyDemands = [[10000,30000,10000,30000], [10000,30000,5000,30000], [10000,30000,2000,30000]] # in Wh
    individualEnergyLimits = [[3000,6000,3000,6000] for d in range(0,D)] # in Wh
    individualEnergyMins = [[0 for n in jobs] for d in range(0,D)] # in Wh
    aggregateEnergyLimits = [[5000 for x in range(0,T)], [10000 for x in range(0,T)], [5000 for x in range(0,T)]] # in Wh (quarterly)
    biasESs = [[0 for n in jobs] for d in range(0,D)] # Yn in current overleaf version in Wh
    biasEdemands = [[0 for n in jobs] for d in range(0,D)] # Zn in current overleaf version # FIXME add sanity check demand >= energy served for all j. in Wh
    alpha = 0

    arrival_times = availabilities[0] #[[min(availabilities[d][n]) for n in jobs] for d in range(0,D)]
    departure_times = availabilities[0] #[[max(availabilities[d][n]) for n in jobs] for d in range(0,D)]

    return N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times

"""generate availabilities of single day from start and end time vectors in availabilities"""
def find_J_inverse(jobs, availabilities, d = 0):
    avails_dayd = [] # format is a list of lists. The i-th list contains the sorted indexes of intervals during which EV i is available for charging.
    for j in jobs:
        try:
            avails_dayd += [[x for x in range(int(availabilities[0][d][j]), int(availabilities[1][d][j]+1))]]
        except:
            if math.isnan(availabilities[0][d][j]):
                avails_dayd += [[]]
            else: 
                logger.debug('[WARNING]: Unconsidered case. Check find_J_inverse() function in instance_generation.')
    return avails_dayd


"""extract a single day from a multiday instance"""
def extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d = 0):
    availability = find_J_inverse(jobs,availabilities,d)
    energyDemand = energyDemands[d]
    individualEnergyLimit = individualEnergyLimits[d]
    individualEnergyMin = individualEnergyMins[d]
    aggregateEnergyLimit = aggregateEnergyLimits[d]
    biasES = biasESs[d]
    biasEdemand = biasEdemands[d]
    arrival_time = arrival_times[d]
    departure_time = departure_times[d]

    return availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time

"""determine power level based on target success rate"""
def calibrate_power_limit(T, D, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, biasESs, biasEdemands, arrival_times, departure_times, target_quota = 0.854): 
    # set aggregateEnergyLimits
    Lim_upper = sum(individualEnergyLimits[0])
    Lim_lower = 0
    overshoot_setpoint = Lim_upper # used to log the last recorded overshoot value
    overshoot_rate = 1
    undershoot_setpoint = Lim_lower # used to log the last recorded undershoot value
    undershoot_rate = 0

    #FIXME when testing for a full year, ran into the 'problem' that feasibility is limited by individual powers as well. Impossible to achieve more than 83% success.
    while Lim_upper - Lim_lower > 1:
        aggregateEnergyLimits = [[int(Lim_lower + (Lim_upper - Lim_lower)/2) for x in range(0,T)] for d in range(0,D)]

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
            undershoot_setpoint = int(Lim_lower + (Lim_upper - Lim_lower)/2)
            undershoot_rate = rate_successes
            Lim_lower = int(Lim_lower + (Lim_upper - Lim_lower)/2)
        else:
            overshoot_setpoint = int(Lim_lower + (Lim_upper - Lim_lower)/2)
            overshoot_rate = rate_successes
            Lim_upper = int(Lim_lower + (Lim_upper - Lim_lower)/2)

        # print('success rate = ', rate_successes)
        # print('lim lower = ', Lim_lower)
        # print('lim upper = ', Lim_upper)
        # print(D)
    
    # choose between last recorded over and undershoot (criterium: absolute closer to target)
    candidate_setpoints = np.array([math.floor(overshoot_setpoint), math.ceil(undershoot_setpoint)])
    candidate_rates = np.array([overshoot_rate, undershoot_rate])
    print(np.array([(overshoot_setpoint), (undershoot_setpoint)]))
    print(candidate_rates)
    print(candidate_setpoints)
    setpoint_index = np.argmin(np.array([abs(overshoot_rate - target_quota), abs(undershoot_rate - target_quota)])) 

    aggregateEnergyLimits = [[candidate_setpoints[setpoint_index] for x in range(0,T)] for d in range(0,D)]
    # aggregateEnergyLimits = [[55944 for x in range(0,T)] for d in range(0,D)]

    # initialize counter 
    nr_successes = 0
    # solve with SLLF
    for d in range(0,D):
        # extract day
        availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, arrival_time, departure_time = extract_single_day(jobs,availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, arrival_times, departure_times, d=d)
        # solve day
        rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
        if sum(energy_demand) < 0.0001:
            nr_successes += 1
    # evaluate successrate
    rate_successes = nr_successes/D
    print(rate_successes)

    # warning if success rate outside of tolerance.
    if abs(rate_successes - target_quota) > 0.01:
        print('[WARNING]: Your set powerlimit achieves successrates that significantly deviate from the target quota. {} (achieved) vs. {} (target)'.format(rate_successes, target_quota))
        logger.info('[WARNING]: Your set powerlimit achieves successrates that significantly deviate from the target quota. {} (achieved) vs. {} (target)'.format(rate_successes, target_quota))
        
    return int(candidate_setpoints[setpoint_index])

"""read and interpret asr data"""
def read_asr(timestep = 900, new_read=False, calibrate_setpoint = True):
    if not new_read:
        try:
            print('test')
            df = pd.read_parquet('data/asr_data_processed.parquet')
            print('testd')
        except:
            new_read = True
            print('testdd')
    if new_read:
        print('testkk')
        #FIXME can make it automatic read from https://data.4tu.nl/datasets/80ef3824-3f5d-4e45-8794-3b8791efbd13/2
        df = pd.read_csv('data/202410DatasetEVOfficeParking_v0.csv', delimiter=';')
        print(df.columns)

        df['start_datetime'] = pd.to_datetime(df['start_datetime'],format = '%Y-%m-%d %H:%M:%S')
        df['end_datetime'] = pd.to_datetime(df['end_datetime'],format = '%Y-%m-%d %H:%M:%S')

        # filter a year of data (2024)
        df = df[(df["start_datetime"] >= dt.datetime(2023, 1, 1, 0, 0))&(df["start_datetime"] <= dt.datetime(2023, 1, 31, 23, 59))] #<= dt.datetime(2023, 12, 31, 23, 59))]
        # start date
        df['start_date'] = df["start_datetime"].map(lambda t: t.date())
        # seconds indices 
        df['start_datetime_seconds'] = df['start_datetime'].dt.hour*3600 + df['start_datetime'].dt.minute*60 + df['start_datetime'].dt.second
        df['end_datetime_seconds'] = df['end_datetime'].dt.hour*3600 + df['end_datetime'].dt.minute*60 + df['end_datetime'].dt.second 
        # quarterly indices #note to self: same as t0_900 and t1_900
        df['start_datetime_quarters'] = df['start_datetime_seconds'].map(lambda t: math.floor(t/900))#math.ceil(df['start_datetime_seconds']/900)
        df['end_datetime_quarters'] = df['end_datetime_seconds'].map(lambda t: math.ceil(t/900))#math.ceil(df['start_datetime_seconds']/900)
        # adjust midnight departures to 95 #FIXME reflect on better solutions. This is a quick hack. 
        df.loc[df['end_datetime_quarters'] >= 96, 'end_datetime_quarters'] = 95
        #FIXME correct energy demand to be feasible under perfect information
        # FIXME plot sessions per day. df["start_date"].value_counts()

        #@Martijn for now filtering out EVs that have already charged that day
        df = (df.groupby(["start_date", "EV_id_x"], as_index=False).first())

        # save df as parquet
        df.to_parquet('data/asr_data_processed.parquet')

    # asr to multiday
    N = len(df['EV_id_x'].unique()) # total number of EVs
    print(N)
    T = int(3600*24/timestep) # total number of timesteps *(later 96)
    D = len(df["start_date"].unique()) # total number of days
    tau = timestep/3600 #e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    ids = df["EV_id_x"].unique()
    arrival_times = (df.set_index(["start_date", "EV_id_x"])["start_datetime_quarters"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) #float types now instead of ints. Because of panda nan magic
    departure_times = (df.set_index(["start_date", "EV_id_x"])["end_datetime_quarters"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) # float types now
    # print(len([0 for x in ends[230] if not math.isnan(x)]))
    availabilities = [arrival_times,departure_times] # dimension 2 x D x N
    energyDemands = (df.set_index(["start_date", "EV_id_x"])["total_energy"].unstack(fill_value=0).apply(lambda x: x*1000).astype(int).reindex(columns=ids).values.tolist()) # in Wh
    # @Martijn energy limit set to 11 for all EVs now. Do we evaluate ens based on what would have been possible, or what was asked?
    individualEnergyLimits = [[11000*tau for n in jobs] for d in range(0,D)] # in Wh (quarterly)
    individualEnergyMins = [[0 for n in jobs] for d in range(0,D)] # in Wh
    biasESs = [[0 for n in jobs] for d in range(0,D)] # Yn in current overleaf version in Wh
    #FIXME could just calculate biasEdemands here? 
    biasEdemands = [[0 for n in jobs] for d in range(0,D)] # Zn in current overleaf version # FIXME add sanity check demand >= energy served for all j. in Wh
    alpha = 0
    # define aggregate level based on successrate with sLLF
    if calibrate_setpoint:
        setpoint = calibrate_power_limit( T, D, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, biasESs, biasEdemands, arrival_times, departure_times, target_quota = 0.854)
    else:
        setpoint = 52847 # integer enforced. 1 month static value
    aggregateEnergyLimits = [[setpoint for x in range(0,T)] for d in range(0,D)] # in Wh

    # FIXME save to parquet and skip all of the generation above if already have an instance saved.
    return df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times






