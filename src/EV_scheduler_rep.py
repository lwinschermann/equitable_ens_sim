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

from gurobipy import *
import os 
import numpy as np
from src.shared_functions import g

import logging
logger = logging.getLogger(__name__)
 
logging.basicConfig( # write logger.info for messages and warnings, if for debugging, write logger.debug. Saved to file.
    filename= os.path.join('output/log', 'output.log'),  
    filemode='a',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

###############################################################################
#################### remaining energy proportional algorithm single day #####################
###############################################################################

# """define instance"""
# N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time = generate_single_day_toy()

def rep_charging(N, T, alpha, jobs, availability, individualEnergyLimit,individualEnergyMin,energyDemand, aggregateEnergyLimit, biasES, biasEdemand):
    rate = np.zeros((N,T))
    energy_demand = np.array([energyDemand[n] for n in jobs])
    J = [[n for n in jobs if t in availability[n]] for t in range(int(np.nanmin([i[0] if len(i)>0 else np.nan for i in availability])), int(np.nanmax([i[-1] if len(i)>0 else np.nan for i in availability])+1))]
    aggregateEnergyLimit_remain = aggregateEnergyLimit.copy()
    t_start = np.nanmin([i[0] if len(i)>0 else np.nan for i in availability])
    t_end = np.nanmax([i[-1] if len(i)>0 else np.nan for i in availability])
    # loop over time 
    for t in range(int(t_start), int(t_end+1)):
        # initialize
        for x in range(0,10000):
            # start an iteration
            removals = []
            # determine proportions. Chosen to recalculate proportions if some EVs stopped qualifying. np.where to prevent divide by 0 errors. 
            fraction = [np.where(energy_demand[j] == 0, 0, energy_demand[j] /sum(energy_demand[J[int(t - t_start)]])) for j in J[int(t - t_start)]]
            for j_idx, j in enumerate(J[int(t - t_start)]):
                # assign rate
                slack = min(aggregateEnergyLimit_remain[t]*fraction[j_idx], individualEnergyLimit[j] - rate[j,t], energy_demand[j])
                rate[j,t] += slack
                # update energy demand
                energy_demand[j] = energy_demand[j] - slack
                # remove if necessary
                if (energy_demand[j] <= 0.0000001) or (rate[j,t]>= individualEnergyLimit[j] - 0.0000001):
                    removals += [j]
            # do the removals
            J[int(t - t_start)] = [x for x in J[int(t - t_start)] if x not in removals]
            # check whether slack left
            if (len(J[int(t - t_start)]) == 0) or (sum(rate[:,t]) >= aggregateEnergyLimit[t]-0.0000001):
                break
            aggregateEnergyLimit_remain[t] = aggregateEnergyLimit[t] - sum(rate[:,t])
    return rate, energy_demand

