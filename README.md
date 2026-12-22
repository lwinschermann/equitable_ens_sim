# Simulator for longterm fairness in electric vehicle charging environments

Codebase accompanying scientific manuscript.  

The thematic context is the following. For large groups of electric vehicles (EVs), controllers may be needed to coordinate the charging of the EV fleet and allocate scarce power capacity. 
Notably, it may not always be possible to fully charge all EVs, resulting in energy not served. 
This study investigates the notion of longterm fairness, where, intuitively, we want to prevent the same EV from receiving energy not served every day if the service to other EVs is significantly better. 

Each EV charging session n has an arrival time, departure time, energy demand and maximum charging power. 
A feasible charging schedule has to:
1) schedule n only between its arrival and departure
2) schedule n to charge at least its energy demand between its arrival and departure (or assign energy not served)
3) charge n at non-negative power (no V2G)
4) charge n at a rate no more than its maximum charging power

Fairness is intuitively defined as how equally the energy not served (as a relative score between 0 and 1 normalized by the energy demand of the EV) is distributed over the EV fleet.
Longterm fairness considers the cumulative energy not served (normlized by the cumulative energy demand).
We refer to the paper manuscript (preprint will be referenced below once available) for a formal definition.

## Code
The code contains implementations for multiple simple control algorithms, as well as a day-ahead implementation of the optimization model corresponding to the proposed fairness objective. The code is run from main.py. It was built as a research tool, not for usability. 

Inputs are read from csv files in data/. We only provide a sample file, and depending on the input format, require a dedicated translation function in scr/instance_generation.py. Before running it yourself, we suggest to either integrate your own data, or get started with the Dutch open access dataset [1] for which the integration has been done by us. To do so, download the dataset, move it to data/, and set data_idx to 0 in main.py. 

Controls are read from individual files in scr/. The investigated fairness objective is integrated in src/EV_scheduler_biased.py, and relies on Gurobi to solve the optimization model [2]. Note that the initial implementation of the smoothed least laxity first controller was provided by an external party and is therefore not included in this repo.

main.py reads the data, and then sequentially simulates and evaluates each considered control algorithm, and performs a small resource augmentation sweep in the end.

Outputs are saved mostly to csvs, saved in various folders in output/. You can customize file prefixes to distinguish between runs. As a default, we save csvs with naming conventions roughly following "[output type]_ [optional_prefix defined in main.py]_ [data identifier]_[algorithm identifier][other if applicable, e.g., sim day or EV id]". Note that some of the evaluation procedures are hard-coded for three data identifiers (nl, uk, dk), and need changing if applied to other datasets.

For questions, feel free to contact Leoni Winschermann (Lewin a t dtu d o t dk).

## References

[1] Kevin de Bont, Gerwin Hoogsteen , Johann Hurink, Richard Kokhuis, Fabian Kusche, Bart Nijenhuis, Baver Ozceylan , Jos de Ruijter, Axel Schubbel, Joep van der Velden, Leoni Winschermann , Marisca Zweistra. 2025. Electric Vehicle Charging Session Data of Large Office Parking Lot
. Dataset. Version 2. https://data.4tu.nl/datasets/80ef3824-3f5d-4e45-8794-3b8791efbd13

[2] Gurobi Optimization, LLC. 2023. Gurobi Optimizer Reference Manual. https://www.gurobi.com <br>

## Related papers

L Winschermann, M Schoot-Uiterkamp. 2027. submission pending. 

## Funding 

Leoni Winschermann received funding from the European Union’s Horizon Europe research and innovation programme under grant agreement no. 101160665 - AHEAD project.

