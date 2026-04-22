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
    N = 4 # total number of EVs
    T = 10 # total number of timesteps *(later 96)
    D = 3
    tau = 1/4 # timeStep/timeBase, e.g., 900/3600 for quarterly resolution
    jobs = [n for n in range(0,N)]
    availabilities = [[[0,6,0,6],[0,6,0,6],[0,6,0,6]],[[3,9,2,9],[3,9,2,9],[3,9,2,9]]]
    energyDemands = [[10000,30000,10000,30000], [10000,30000,5000,30000], [10000,30000,2000,30000]] # in Wh
    individualEnergyLimits = [[3000,6000,3000,6000] for d in range(0,D)] # in Wh
    individualEnergyMins = [[0 for n in jobs] for d in range(0,D)] # in Wh
    aggregateEnergyLimits = [[5000 for x in range(0,T)], [10000 for x in range(0,T)], [5000 for x in range(0,T)]] # in Wh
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
            avails_dayd += [[x for x in range(availabilities[0][d][j], availabilities[1][d][j]+1)]]
        except:
            if availabilities[0][d][j] is None:
                print('None confirmed')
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








