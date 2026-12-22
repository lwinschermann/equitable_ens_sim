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

import pandas as pd
import datetime as dt
import math 
import numpy as np
import matplotlib.pyplot as plt

from src.EV_scheduler_sllf import *
from src.EV_scheduler_biased import *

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
            alpha = 0
            N = len(jobs)
            rate,laxity,energy_demand,elapsed_time,current_nvec = sllf_charging(np.array(arrival_time),np.array(departure_time),np.array(energyDemand),np.array(individualEnergyLimit),np.array(aggregateEnergyLimit))
            if sum(energy_demand) < 0.001:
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
def read_asr(timestep = 900, new_read=False, calibrate_setpoint = False):
    if not new_read:
        try:
            df = pd.read_parquet('data/asr_data_processed.parquet')
        except:
            new_read = True
    if new_read:
        #FIXME can make it automatic read from https://data.4tu.nl/datasets/80ef3824-3f5d-4e45-8794-3b8791efbd13/2
        df = pd.read_csv('data/202410DatasetEVOfficeParking_v0.csv', delimiter=';')

        df['start_datetime'] = pd.to_datetime(df['start_datetime'],format = '%Y-%m-%d %H:%M:%S')
        df['end_datetime'] = pd.to_datetime(df['end_datetime'],format = '%Y-%m-%d %H:%M:%S')

        # filter a year of data (2023)
        df = df[(df["start_datetime"] >= dt.datetime(2023, 1, 1, 0, 0))&(df["start_datetime"] <= dt.datetime(2023, 12, 31, 23, 59))]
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
        df['duration_seconds'] = (df['end_datetime'] - df['start_datetime']).dt.total_seconds()

        # correct energy demand to be feasible under perfect information
        tau = timestep/3600
        df['power_capacity'] = 11 #in Wh
        df['energy_kwh_feasibilitybound'] = tau*df['power_capacity']*(df['end_datetime_quarters'] - df['start_datetime_quarters'])
        df['total_energy_feas'] = df[['total_energy', 'energy_kwh_feasibilitybound']].min(axis = 1)

        #@Martijn for now filtering out EVs that have already charged that day
        df = (df.groupby(["start_date", "EV_id_x"], as_index=False).first())

        # save df as parquet
        df.to_parquet('data/asr_data_processed.parquet')

    # filter for testing NOTE TEST TESTING ASLDKFHASDKLF
    # df = df[df['EV_id_x'].isin(df['EV_id_x'].unique()[:2])]
    
    print("Nr final sessions, nr Ids = {}, {}".format(len(df),len(df['EV_id_x'].unique())))

    print("Nr sessions with adjusted energy = {}".format(len(df[df['total_energy'] != df['total_energy_feas']])))

    # get min dwell, max dwell, avg dwell
    print("Dwell time min, max, avg in seconds = {}, {}, {}".format(df["duration_seconds"].min(), df["duration_seconds"].max(), df["duration_seconds"].mean()))
    # get min energy, max energy, avg energy
    print("Energy min, max, avg in seconds = {}, {}, {}".format(df["total_energy"].min(), df["total_energy"].max(), df["total_energy"].mean()))

    # asr to multiday
    N = len(df['EV_id_x'].unique()) # total number of EVs
    T = int(3600*24/timestep) # total number of timesteps *(later 96)
    D = len(df["start_date"].unique()) # total number of days
    tau = timestep/3600 #e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    ids = df["EV_id_x"].unique()
    arrival_times = (df.set_index(["start_date", "EV_id_x"])["start_datetime_quarters"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) #float types now instead of ints. Because of panda nan magic
    departure_times = (df.set_index(["start_date", "EV_id_x"])["end_datetime_quarters"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) # float types now
    # print(len([0 for x in ends[230] if not math.isnan(x)]))
    availabilities = [arrival_times,departure_times] # dimension 2 x D x N
    energyDemands = (df.set_index(["start_date", "EV_id_x"])["total_energy_feas"].unstack(fill_value=0).apply(lambda x: x*1000).astype(int).reindex(columns=ids).values.tolist()) # in Wh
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
        setpoint = int(52847/2) # integer enforced. 1 month static value
        setpoint = int(250*df["start_date"].value_counts().mean()) # based on 400 kW available for 400 chargers. Max nr of EVs per day 146 in 2023. #FIXME could take 2023/2024 period.
        setpoint = int((100/400)*1000*df["start_date"].value_counts().max()) # based on 400 kW available for 400 chargers. Max nr of EVs per day 146 in 2023. #FIXME could take 2023/2024 period.
        print(setpoint)
    aggregateEnergyLimits = [[setpoint for x in range(0,T)] for d in range(0,D)] # in Wh

    # FIXME save to parquet and skip all of the generation above if already have an instance saved.
    return df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times

"""read and interpret Centrica data"""
def read_centrica(timestep = 900, new_read=False, calibrate_setpoint = False):
    if not new_read:
        try:
            df = pd.read_parquet('data/centrica_data_processed.parquet')
            print('read the parquet')
        except:
            new_read = True
            print('failed reading anew but dont want to')
    if new_read:
        print('reading it in anew')
        df = pd.read_csv('data/synthetic_charging_20260101.csv', delimiter=',')
        print(df.columns)

        df['start_datetime'] = pd.to_datetime(df['start'],format = '%Y-%m-%d %H:%M:%S')
        df['end_datetime'] = pd.to_datetime(df['end'],format = '%Y-%m-%d %H:%M:%S')

        # filter a month of data (2026)
        # df = df[(df["start_datetime"] >= dt.datetime(2026, 1, 1, 0, 0))&(df["start_datetime"] <= dt.datetime(2026, 12, 31, 23, 59))]
        df = df[(df["start_datetime"] >= dt.datetime(2026, 1, 1, 0, 0))&(df["start_datetime"] <= dt.datetime(2026, 1, 31, 23, 59))] 
        # start date
        df['start_date'] = df["start_datetime"].map(lambda t: t.date())
        # seconds indices 
        df['start_datetime_seconds'] = df['start_datetime'].dt.hour*3600 + df['start_datetime'].dt.minute*60 + df['start_datetime'].dt.second
        df['end_datetime_seconds'] = df['end_datetime'].dt.hour*3600 + df['end_datetime'].dt.minute*60 + df['end_datetime'].dt.second 
        # quarterly indices #note to self: same as t0_900 and t1_900
        df['start_datetime_quarters'] = df['start_datetime_seconds'].map(lambda t: math.floor(t/900))#math.ceil(df['start_datetime_seconds']/900)
        df['end_datetime_quarters'] = df['end_datetime_seconds'].map(lambda t: math.ceil(t/900))#math.ceil(df['start_datetime_seconds']/900)
        
        # filter session of more than 24h (dropping 4442 sessinos out of 70793) print(len(df), len(df.loc[df['duration_minutes'] >= 24*60]))
        df = df[df['duration_minutes'] < 24*60]
        # start date shifted by 12 hours
        df['start_datetime_noon'] = df['start_datetime'] - dt.timedelta(hours=12)
        df['start_date_noon'] = df["start_datetime_noon"].map(lambda t: t.date())
        # since noon time 
        df['start_datetime_seconds_noon'] = (df['start_datetime'].dt.hour*3600 + df['start_datetime'].dt.minute*60 + df['start_datetime'].dt.second -12 *60*60) % (24 * 3600)
        df['end_datetime_seconds_noon'] = (df['end_datetime'].dt.hour*3600 + df['end_datetime'].dt.minute*60 + df['end_datetime'].dt.second -12 *60*60) % (24 * 3600)
        df['start_datetime_quarters_noon'] = df['start_datetime_seconds_noon'].map(lambda t: math.floor(t/900))
        df['end_datetime_quarters_noon'] = df['end_datetime_seconds_noon'].map(lambda t: math.ceil(t/900))
        # filter sessions that go accross noon
        df = df[df['start_datetime_seconds_noon'] < df['end_datetime_seconds_noon']] # reduces sessions from 66351 to 57577, unique ids from 9939 to 9823

        # filter for single operating day
        # df = df[(df["start_datetime_noon"] >= dt.datetime(2026, 1, 1, 0, 0))&(df["start_datetime_noon"] <= dt.datetime(2026, 1, 31, 23, 59))] 

        # FIXME partition into multiple datasets (small enough to constraint shared) --> discuss with Martijn. Suggest solve individually, then evaluate qos together?
        # FIXME partitioning can be done by 

        # correct energy demand to be feasible under perfect information
        tau = timestep/3600
        df['energy_kwh_feasibilitybound'] = tau*df['power_capacity']*(df['end_datetime_quarters_noon'] - df['start_datetime_quarters_noon'])
        df['total_energy'] = df[['energy_kwh', 'energy_kwh_feasibilitybound']].min(axis = 1)
        # FIXME plot sessions per day. df["start_date_noon"].value_counts()
        #@Martijn for now filtering out EVs that have already charged that day
        df = (df.groupby(["start_date_noon", "asset_id"], as_index=False).first()) # reduces sessions from 57577 to 57355, unique ids stays at 9823
        # print(len(df), len(df['asset_id'].unique()))

        # nr unique ids
        print('nr sessions vs nr ids: ', len(df), len(df['asset_id'].unique()))

        # save df as parquet
        df.to_parquet('data/centrica_data_processed.parquet')

    # filter for testing NOTE TEST TESTING ASLDKFHASDKLF
    # df = df[df['asset_id'].isin(df['asset_id'].unique()[:2])]

    #FIXME return instance for specific cluster identifier
    # # asr to multiday
    N = len(df['asset_id'].unique()) # total number of EVs
    T = int(3600*24/timestep) # total number of timesteps *(later 96)
    D = len(df["start_date_noon"].unique()) # total number of days
    tau = timestep/3600 #e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    ids = df["asset_id"].unique()
    arrival_times = (df.set_index(["start_date_noon", "asset_id"])["start_datetime_quarters_noon"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) #float types now instead of ints. Because of panda nan magic
    departure_times = (df.set_index(["start_date_noon", "asset_id"])["end_datetime_quarters_noon"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) # float types now
    availabilities = [arrival_times,departure_times] # dimension 2 x D x N
    energyDemands = (df.set_index(["start_date_noon", "asset_id"])["total_energy"].unstack(fill_value=0).apply(lambda x: x*1000).astype(int).reindex(columns=ids).values.tolist()) # in Wh
    # individualEnergyLimits = [[int(df[df['asset_id'] == df['asset_id'][n]]['power_capacity'].iloc[0]*1000*tau) for n in jobs] for d in range(0,D)] # in Wh (quarterly) # NOTE exact method. Data has same power for all jobs, so use next line instead (faster)
    individualEnergyLimits = [[7400*tau for n in jobs] for d in range(0,D)] # in Wh (quarterly)         
    individualEnergyMins = [[0 for n in jobs] for d in range(0,D)] # in Wh
    biasESs = [[0 for n in jobs] for d in range(0,D)] # Yn in current overleaf version in Wh
    biasEdemands = [[0 for n in jobs] for d in range(0,D)] # Zn in current overleaf version. in Wh
    alpha = 0
    # define aggregate level based on successrate with sLLF # BUG broken!!
    if calibrate_setpoint:
        setpoint = calibrate_power_limit( T, D, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, biasESs, biasEdemands, arrival_times, departure_times, target_quota = 0.854)
        print('setpoint found by SLLF success calibrator = ', setpoint)
    else:
        #FIXME cluster specific setpoints once the use case becomes clearer. 
        setpoint = int(1273667/2) # integer enforced. 1 month static value achieving 0.8709 succesfull days with SLLF before halved. Full data set, pre clustering. Successrate when halved at 22.58%
        setpoint = int(5000*N) # based on https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10407915&tag=1
        setpoint = int(1900*N) # based on https://www.nienetworks.co.uk/getattachment/09b0cde8-b15c-46d0-90a0-ff6374086f8d/Consultation-Paper-June22.pdf and a PF of 0.95 (approach critiziced in paper above)
        setpoint = int(475*df["start_date"].value_counts().max()) # same as previous, but per max nr charging sessions. Per EV, we get >7.4kW capacity per EV, so they can all charge greedily.
        print(setpoint)
    aggregateEnergyLimits = [[setpoint for x in range(0,T)] for d in range(0,D)] # in Wh

    # # FIXME save to parquet and skip all of the generation above if already have an instance saved.
    return df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times


"""read and interpret DK data"""
def read_dk(timestep = 900, new_read=False, calibrate_setpoint = False):
    if not new_read:
        try:
            df = pd.read_parquet('data/dk_data_processed.parquet')
            print('read the parquet')
        except:
            new_read = True
            print('failed reading anew but dont want to')
    if new_read:
        print('reading it in anew')
        df_zips = pd.read_csv('data/df_locations_2024.csv', delimiter=',')
        df = pd.read_parquet('data/df_trans_2024.parquet')
        df['zipcode'] = df['CBIDs'].map(df_zips.set_index("chargerID")['zipcode'])

        df['start_datetime'] = pd.to_datetime(df['t_conn'],format = '%Y-%m-%d %H:%M:%S')
        df['end_datetime'] = pd.to_datetime(df['t_dc'],format = '%Y-%m-%d %H:%M:%S')

        # filter a year of data (2024)
        df = df[(df["start_datetime"] >= dt.datetime(2024, 1, 1, 0, 0))&(df["start_datetime"] <= dt.datetime(2024, 12, 31, 23, 59))] 
        # start date
        df['start_date'] = df["start_datetime"].map(lambda t: t.date())
        # seconds indices 
        df['start_datetime_seconds'] = df['start_datetime'].dt.hour*3600 + df['start_datetime'].dt.minute*60 + df['start_datetime'].dt.second
        df['end_datetime_seconds'] = df['end_datetime'].dt.hour*3600 + df['end_datetime'].dt.minute*60 + df['end_datetime'].dt.second 
        # quarterly indices #note to self: same as t0_900 and t1_900
        df['start_datetime_quarters'] = df['start_datetime_seconds'].map(lambda t: math.floor(t/900))#math.ceil(df['start_datetime_seconds']/900)
        df['end_datetime_quarters'] = df['end_datetime_seconds'].map(lambda t: math.ceil(t/900))#math.ceil(df['start_datetime_seconds']/900)
        
        # filter session of more than 24h (dropping 67419 sessions out of 1293322) print(len(df), len(df.loc[df['duration_seconds'] >= 24*60*60]))
        df['duration_seconds'] = (df['end_datetime'] - df['start_datetime']).dt.total_seconds()
        df = df[df['duration_seconds'] < 24*60*60]
        # filter session of less than 1 minutes (dropping 1482 sessions out of 1225903)
        df = df[df['duration_seconds'] > 60]
        # start date shifted by 12 hours
        df['start_datetime_noon'] = df['start_datetime'] - dt.timedelta(hours=12)
        df['start_date_noon'] = df["start_datetime_noon"].map(lambda t: t.date())
        # since noon time 
        df['start_datetime_seconds_noon'] = (df['start_datetime'].dt.hour*3600 + df['start_datetime'].dt.minute*60 + df['start_datetime'].dt.second -12 *60*60) % (24 * 3600)
        df['end_datetime_seconds_noon'] = (df['end_datetime'].dt.hour*3600 + df['end_datetime'].dt.minute*60 + df['end_datetime'].dt.second -12 *60*60) % (24 * 3600)
        df['start_datetime_quarters_noon'] = df['start_datetime_seconds_noon'].map(lambda t: math.floor(t/900))
        df['end_datetime_quarters_noon'] = df['end_datetime_seconds_noon'].map(lambda t: math.ceil(t/900))
        # filter sessions that go accross noon (keeping 988808 sessions out of 1224421)
        df = df[df['start_datetime_seconds_noon'] < df['end_datetime_seconds_noon']] # reduces sessions from 66351 to 57577, unique ids from 9939 to 9823

        # correct energy demand to be feasible under perfect information
        tau = timestep/3600
        df["power_capacity"] = df.groupby("CBIDs")["max_power"].transform("max").map(lambda t: math.floor(t))/1000 # using the max power over time per CBID.
        df['energy_kwh_feasibilitybound'] = (1000*tau*df['power_capacity']*(df['end_datetime_quarters_noon'] - df['start_datetime_quarters_noon'])).map(lambda t: math.floor(t))/1000
        df['energy_kwh'] = df['energy'].map(lambda t: math.floor(t))/1000
        df['total_energy'] = df[['energy_kwh', 'energy_kwh_feasibilitybound']].min(axis = 1)
        # FIXME plot sessions per day. df["start_date_noon"].value_counts()
        #@Martijn for now filtering out EVs that have already charged that day
        df = (df.groupby(["start_date_noon", "CBIDs"], as_index=False).first()) # reduces sessions from 57577 to 57355, unique ids stays at 9823

        # nr unique ids
        print('nr sessions vs nr ids: ', len(df), len(df['CBIDs'].unique()))

        # save df as parquet
        df.to_parquet('data/dk_data_processed_full.parquet')
        # for zipcode in df['zipcode'].unique(): # veel voorkomende zips: 4300, 59; 3480, 41; 2791, 50; 4600, 80; 9500, 74; 2720, 49; 7400, 150; 8310, 141; 8700, 185 XX 14039; 8800, 191; 8464, 205; 7500, 191; 8300, 294; 8900, 458 (30k sessions)
            # print(zipcode, len(df[df['zipcode']== zipcode]), len(df[df['zipcode'] == zipcode]['CBIDs'].unique()))
        df[df['zipcode'] == 8300].to_parquet('data/dk_data_processed.parquet')
        df = df[df['zipcode'] == 8300]
        # print(len(df[df['zipcode'] == 8900]))

    # filter for testing NOTE TEST TESTING ASLDKFHASDKLF
    # df = df[df['CBIDs'].isin(df['CBIDs'].unique()[:2])]

    print("Nr final sessions, nr Ids = {}, {}".format(len(df),len(df['CBIDs'].unique())))
    print("Nr sessions with adjusted energy = {}".format(len(df[df['total_energy'] > df['energy_kwh_feasibilitybound']])))

    # get min dwell, max dwell, avg dwell
    print("Dwell time min, max, avg in seconds = {}, {}, {}".format(df["duration_seconds"].min(), df["duration_seconds"].max(), df["duration_seconds"].mean()))
    # get min energy, max energy, avg energy
    print("Energy min, max, avg in seconds = {}, {}, {}".format(df["total_energy"].min(), df["total_energy"].max(), df["total_energy"].mean()))

    # print(df.columns)

    # # dk to multiday
    N = len(df['CBIDs'].unique()) # total number of EVs
    print('N, # sessions = ', N, len(df))
    T = int(3600*24/timestep) # total number of timesteps *(later 96)
    D = len(df["start_date_noon"].unique()) # total number of days
    tau = timestep/3600 #e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    ids = df["CBIDs"].unique()
    arrival_times = (df.set_index(["start_date_noon", "CBIDs"])["start_datetime_quarters_noon"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) #float types now instead of ints. Because of panda nan magic
    departure_times = (df.set_index(["start_date_noon", "CBIDs"])["end_datetime_quarters_noon"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) # float types now
    availabilities = [arrival_times,departure_times] # dimension 2 x D x N
    energyDemands = (df.set_index(["start_date_noon", "CBIDs"])["total_energy"].unstack(fill_value=0).apply(lambda x: x*1000).astype(int).reindex(columns=ids).values.tolist()) # in Wh
    # df_maxlims = df.groupby("CBIDs", as_index=False)["power_capacity"].max().rename(columns={"power_capacity": "max_power_observed"}) # broken. 
    lims = [int(df[df['CBIDs'] == df['CBIDs'].unique()[n]]['power_capacity'].iloc[0]*1000) for n in jobs]
    individualEnergyLimits = [lims for d in range(0,D)] # in Wh (quarterly) 
    # individualEnergyLimits = [df_maxlims['max_power_observed'].apply(lambda x: math.ceil(x*1000*tau)).to_list() for d in range(0,D)] # in Wh (quarterly) # outdated
    individualEnergyMins = [[0 for n in jobs] for d in range(0,D)] # in Wh
    biasESs = [[0 for n in jobs] for d in range(0,D)] # Yn in current overleaf version in Wh
    biasEdemands = [[0 for n in jobs] for d in range(0,D)] # Zn in current overleaf version. in Wh
    alpha = 0
    # define aggregate level based on successrate with sLLF # BUG broken!!
    if calibrate_setpoint:
        setpoint = calibrate_power_limit( T, D, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, biasESs, biasEdemands, arrival_times, departure_times, target_quota = 0.854)
        print('setpoint found by SLLF success calibrator = ', setpoint)
    else:
        # setpoint = int(17000*N) # way too much though?!
        setpoint = int(1130*N) # based on Middelgrunden production, https://www.middelgrunden.dk/middelgrunden-production/ 99000MWh per year --> avg 11.3 MW --> 1.13013 kW per 10000 investors
        setpoint = int(282.5*df["start_date"].value_counts().mean()) # based on Middelgrunden production, https://www.middelgrunden.dk/middelgrunden-production/ 99000MWh per year --> avg 11.3 MW --> 1.13013 kW per 10000 investors
        # setpoint = int(19773/2) # integer enforced. 1 month achieving 0.84375 succesfull days with SLLF before halved. Dataset filtered for ZIP 8300. Successrate when halved at 19% Note that dataset is growing! So this is a severe restriction.
    aggregateEnergyLimits = [[setpoint for x in range(0,T)] for d in range(0,D)] # in Wh

    # # quick histogram
    # print(df['CBIDs'].value_counts())
    # plt.hist(df['CBIDs'].value_counts(), bins=24)
    # plt.show()
    return df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times

"""read and interpret asr data"""
def read_sample(timestep = 900, new_read=False, calibrate_setpoint = False):
    if not new_read:
        try:
            df = pd.read_parquet('data/sample_data_processed.parquet')
        except:
            new_read = True
    if new_read:
        print("[WARNING]: You are running the simulation with sample data. Insert your own data to proceed with meaningful results. See readme.")
        df = pd.read_csv('data/sample.csv', delimiter=';')

        df['start_datetime'] = pd.to_datetime(df['start_datetime'],format = '%Y-%m-%d %H:%M:%S')
        df['end_datetime'] = pd.to_datetime(df['end_datetime'],format = '%Y-%m-%d %H:%M:%S')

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
        df['duration_seconds'] = (df['end_datetime'] - df['start_datetime']).dt.total_seconds()

        # correct energy demand to be feasible under perfect information
        tau = timestep/3600
        df['power_capacity'] = 11 #in Wh
        df['energy_kwh_feasibilitybound'] = tau*df['power_capacity']*(df['end_datetime_quarters'] - df['start_datetime_quarters'])
        df['total_energy_feas'] = df[['total_energy', 'energy_kwh_feasibilitybound']].min(axis = 1)

        #@Martijn for now filtering out EVs that have already charged that day
        df = (df.groupby(["start_date", "EV_id_x"], as_index=False).first())

        # save df as parquet
        df.to_parquet('data/sample_data_processed.parquet')
    
    print("Nr final sessions, nr Ids = {}, {}".format(len(df),len(df['EV_id_x'].unique())))

    print("Nr sessions with adjusted energy = {}".format(len(df[df['total_energy'] != df['total_energy_feas']])))

    # get min dwell, max dwell, avg dwell
    print("Dwell time min, max, avg in seconds = {}, {}, {}".format(df["duration_seconds"].min(), df["duration_seconds"].max(), df["duration_seconds"].mean()))
    # get min energy, max energy, avg energy
    print("Energy min, max, avg in seconds = {}, {}, {}".format(df["total_energy"].min(), df["total_energy"].max(), df["total_energy"].mean()))

    # asr to multiday
    N = len(df['EV_id_x'].unique()) # total number of EVs
    T = int(3600*24/timestep) # total number of timesteps *(later 96)
    D = len(df["start_date"].unique()) # total number of days
    tau = timestep/3600 #e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    ids = df["EV_id_x"].unique()
    arrival_times = (df.set_index(["start_date", "EV_id_x"])["start_datetime_quarters"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) #float types now instead of ints. Because of panda nan magic
    departure_times = (df.set_index(["start_date", "EV_id_x"])["end_datetime_quarters"].unstack(fill_value=None).reindex(columns=ids).values.tolist()) # float types now
    # print(len([0 for x in ends[230] if not math.isnan(x)]))
    availabilities = [arrival_times,departure_times] # dimension 2 x D x N
    energyDemands = (df.set_index(["start_date", "EV_id_x"])["total_energy_feas"].unstack(fill_value=0).apply(lambda x: x*1000).astype(int).reindex(columns=ids).values.tolist()) # in Wh
    # @Martijn energy limit set to 11 for all EVs now. Do we evaluate ens based on what would have been possible, or what was asked?
    individualEnergyLimits = [[11000*tau for n in jobs] for d in range(0,D)] # in Wh (quarterly)
    individualEnergyMins = [[0 for n in jobs] for d in range(0,D)] # in Wh
    biasESs = [[0 for n in jobs] for d in range(0,D)] # Yn in current overleaf version in Wh
    #FIXME could just calculate biasEdemands here? 
    biasEdemands = [[0 for n in jobs] for d in range(0,D)] # Zn in current overleaf version # FIXME add sanity check demand >= energy served for all j. in Wh
    alpha = 0
    setpoint = int((100/400)*1000*df["start_date"].value_counts().max()) # based on 400 kW available for 400 chargers. Max nr of EVs per day 146 in 2023. #FIXME could take 2023/2024 period.
    aggregateEnergyLimits = [[setpoint for x in range(0,T)] for d in range(0,D)] # in Wh

    return df, N, T, D, tau, jobs, availabilities, energyDemands, individualEnergyLimits, individualEnergyMins, aggregateEnergyLimits, biasESs, biasEdemands, alpha, arrival_times, departure_times

