from gurobipy import *
import os 

import logging
logger = logging.getLogger(__name__)
 
logging.basicConfig( # write logger.info for messages and warnings, if for debugging, write logger.debug. Saved to file.
    filename= os.path.join('output/log', 'output.log'),  
    filemode='a',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

from shared_functions import g


"""define instance"""
N = 2
T = 10
jobs = [n for n in range(0,N)]
availability = [[0,1,2,3], [0,7,8,9]]
energyDemand = [20,30]
individualEnergyLimit = [3,6]
individualEnergyMin = [0,0]
aggregateEnergyLimit = [5 for x in range(0,T)]
biasES = [300,20] # Yn in current overleaf version
biasEdemand = [300,20] # Zn in current overleaf version # FIXME add sanity check demand >= energy served for all j.
alpha = 1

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
model.setObjective(quicksum(g((1+alpha) - quicksum(x[(n,t)] for t in availability[n])/energyDemand[n] - alpha*biasES[n]/biasEdemand[n]) for n in jobs), sense = GRB.MINIMIZE)
model.update()

"""constraints"""
# resource constraint aggregate energy
model.addConstrs((aggregateEnergyLimit[t] >= quicksum(x[(n,t)] for n in jobs if t in availability[n]) for t in range(0,T)), name='aggregate energy constraint')

"""solve"""
model.optimize()

"""print"""
# FIXME only do if solving was succesful
for v in model.getVars():
    print("{}: {}".format(v.varName, v.X))
# print objective value
print('objective LP = ', model.ObjVal)
