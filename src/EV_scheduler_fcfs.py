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
#################### first come first serve algorithm single day #####################
###############################################################################

# """define instance"""
# N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time = generate_single_day_toy()

def fcfs_charging(N, T, alpha, jobs, availability, individualEnergyLimit,individualEnergyMin,energyDemand, aggregateEnergyLimit, biasES, biasEdemand):
    rate = np.zeros((N,T))
    energy_demand = np.array([energyDemand[n] for n in jobs])

    # sort 
    indices_sorted = np.argsort([i[0] if len(i)>0 else np.nan for i in availability])
    indices_fcfs = [int(indices_sorted[i]) for i in range(0, len(indices_sorted)) if len(availability[indices_sorted[i]])>0 ]
    logger.debug("indices_FCFS = {}".format(indices_fcfs))
    # init tracker which job we start with
    tracker = 0

    # loop over time
    for t in range(int(np.nanmin([i[0] if len(i)>0 else np.nan for i in availability])), int(np.nanmax([i[-1] if len(i)>0 else np.nan for i in availability])+1)):
        temp_tracker = tracker
        logger.debug('time stamp = {}'.format(t))
        for temp_tracker in range(tracker, len(indices_fcfs)):
            # print('new temp tracker = ', temp_tracker)
            if t in availability[indices_fcfs[temp_tracker]]:
                # print('job avail')
                rate[indices_fcfs[temp_tracker], t] = min(aggregateEnergyLimit[t] - sum(rate[:,t]), individualEnergyLimit[indices_fcfs[temp_tracker]], energy_demand[indices_fcfs[temp_tracker]]) # FIXME take energy min into account.
                # print(energy_demand[indices_fcfs[temp_tracker]])
                energy_demand[indices_fcfs[temp_tracker]] -= rate[indices_fcfs[temp_tracker], t]
                # print(energy_demand[indices_fcfs[temp_tracker]])


            if aggregateEnergyLimit[t] - sum(rate[:,t]) == 0:
                logger.debug('agg energy is 0. This should move us on to the next time stamp.')
                break
        if energy_demand[indices_fcfs[tracker]] == 0:
            logger.debug('increasing tracker')
            tracker += 1
        if tracker >= len(indices_fcfs):
            logger.debug('we have fulfilled all energy demands (hopefully)')
            break
        if aggregateEnergyLimit[t] - sum(rate[:,t]) == 0:
            logger.debug('agg energy is 0 but now in the outer loop. This should move us on to the next time stamp.')
            continue

    return rate, energy_demand

