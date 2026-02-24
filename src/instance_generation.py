"""define toy instance"""
def generate_single_day_toy():
    N = 4 # total number of EVs
    T = 10 # total number of timesteps *(later 96)
    tau = 1/4 # timeStep/timeBase, e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    availability = [[0,1,2,3], [6,7,8,9], [0,1,2], [6,7,8,9]]
    energyDemand = [20000,30000,20000,30000] # in Wh
    individualEnergyLimit = [3000,6000,3000,6000] # in Wh
    individualEnergyMin = [0 for n in jobs] # in Wh
    aggregateEnergyLimit = [5000 for x in range(0,T)] # in Wh
    biasES = [300000,20000] # Yn in current overleaf version in Wh
    biasEdemand = [300000,20000] # Zn in current overleaf version # FIXME add sanity check demand >= energy served for all j. in Wh
    alpha = 0

    arrival_time = [min(availability[n]) for n in jobs]
    departure_time = [max(availability[n]) for n in jobs]

    return N, T, tau, jobs, availability, energyDemand, individualEnergyLimit, individualEnergyMin, aggregateEnergyLimit, biasES, biasEdemand, alpha, arrival_time, departure_time