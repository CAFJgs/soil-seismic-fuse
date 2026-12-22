"""rockml — data, models and figures for "Soil as the Seismic Fuse".

Modules
    cache   reproducibility (seeds, one CPU thread) and a fingerprinted result cache
    data    the two public databases: extraction, tidy tables, physical constraints, soil features, moment–rotation loops
    models  XGBoost, Bayesian hierarchical model (hand-written HMC), CANN macro-element, published laws, uncertainty budget
    plots   colour code, plotting style and one function per figure
"""
import os

for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    # One CPU thread: the order in which threads add numbers changes the last digits of a result.
    # Must be set before numpy is imported, hence here.
    os.environ.setdefault(_v, "1")

SEED = 42
