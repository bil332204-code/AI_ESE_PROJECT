"""ALERT-GSG: Satellite-Alert-Driven Green Security Games.

Patrol planning for forest crime in data-poor regions, using only satellite
deforestation alerts (no historical ranger patrol records).

Pipeline:
    alerts -> grid/weekly bins -> fuzzy reliability -> HMM belief (with
    neighbour coupling and delay-aware observations) -> Stackelberg LP
    coverage -> sampled weekly patrol plan.
"""

__version__ = "0.1.0"

STATE_NAMES = ("Dormant", "Displaced", "Active")
