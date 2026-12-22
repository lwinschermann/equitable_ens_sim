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
#################### optimal offline algorithm single day #####################
###############################################################################

# """define instance"""
# N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time = generate_single_day_toy()

def offline_charging(N, T, alpha, jobs, availability, individualEnergyLimit,individualEnergyMin,energyDemand, aggregateEnergyLimit, biasES, biasEdemand):
    #add division by zero safeguard. If energydemand is zero, have an extra term ready. also applies to energy demand bias.
    safety = [1 if x == 0 else 0 for x in energyDemand]
    safety2 = [1 if x == 0 else 0 for x in [energyDemand[y] + biasEdemand[y] for y in range(0, len(energyDemand))]]
    #FIXME alternatively (faster computation) use jobs as mask. Only consider those that have pos energy demand.

    """initialize model"""
    model = Model("Create EV charging schedule minimizing ens spread")
    # assumption: unit-sized intervals
    model.modelSense = GRB.MINIMIZE
    model.Params.OutputFlag = 0

    """decision variables"""
    x = model.addVars(tuplelist([(n,t) for n in jobs for t in availability[n]]), name = "decision variables x", vtype = GRB.CONTINUOUS) #in energy units
    # upper limits individual energy
    #model.addConstrs((individualEnergyLimit[j] >= x[0][(j,t)] for j in jobs for t in availability[j]), name = 'upper limits individual energy')
    model.setAttr(GRB.Attr.UB, list(x.values()), [individualEnergyLimit[n] for (n,t) in x.keys()])
    # lower limits individual energy (redefined from 0)
    model.setAttr(GRB.Attr.LB, list(x.values()), [individualEnergyMin[n] for (n,t) in x.keys()])
    model.update()

    """objective function"""
    # sum (sum relative ens)^2
    # model.setObjective(quicksum(g(1 - (quicksum(x[(n,t)] for t in availability[n])+biasES[n])/(energyDemand[n]+biasEdemand[n])) for n in jobs), sense = GRB.MINIMIZE) # old version. Suggested to change on 8 Jan 2025. Response pending. 
    # early January version: model.setObjective(quicksum(g((1+alpha) - quicksum(x[(n,t)] for t in availability[n])/energyDemand[n] - alpha*biasES[n]/biasEdemand[n]) for n in jobs), sense = GRB.MINIMIZE)
    model.setObjective(quicksum(g(1 - alpha*quicksum(x[(n,t)] for t in availability[n])/(energyDemand[n]+safety[n]) - (1-alpha)*(quicksum(x[(n,t)] for t in availability[n])+biasES[n])/(energyDemand[n]+biasEdemand[n]+safety2[n])) for n in jobs), sense = GRB.MINIMIZE)
    model.update()

    """constraints"""
    # resource constraint aggregate energy
    model.addConstrs((aggregateEnergyLimit[t] >= quicksum(x[(n,t)] for n in jobs if t in availability[n]) for t in range(0,T)), name='aggregate energy constraint')
    # energy demand constraint.
    model.addConstrs((energyDemand[n] >= quicksum(x[(n,t)] for t in availability[n]) for n in jobs), name='individual energy demand constraint')

    """solve"""
    model.optimize()

    # model.write("debug.lp")

    # """print"""
    # # FIXME only do if solving was succesful
    # i = 0
    # for v in model.getVars():
    #     print("{}: {}".format(v.varName, v.X))
    #     i += 1
    #     if i == 40:
    #         break
    # print objective value
    # print("ObjExpr =", model.getObjective().getValue())

    if abs(model.ObjVal - model.getObjective().getValue()) > 0.000001:
        logger.error('Something funky is happening in the gurobi model. model.ObjVal does not match model.getObjective().getValue(). Manual reconstruction confirmed that the latter is giving the correct value. The cause of the mismatch has not been found.')

    """format output"""
    rate = np.zeros((N,T))
    for n in jobs:
        rate[n][availability[n]] = np.array([x[n, t].X for t in availability[n]])
    # define energy_demand
    energy_demand = np.array([energyDemand[n] - np.sum(rate[n]) for n in jobs])
    energy_demand[energy_demand<0] = 0

    return rate, energy_demand
