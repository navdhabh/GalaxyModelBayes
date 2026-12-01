import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
import pickle
import jax
import jax.numpy as jnp
import jax.random as random
from numpyro.infer import MCMC, NUTS
import pandas as pd
import time
import os
import importlib
import diagnostics_plots
import FourDAnalysis_efficient
import thickDiskModel
import dataThickDisk
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
#import logging

#logging.basicConfig(level=logging.WARNING)
#jax.config.update("jax_log_compiles", True)
import time
#importlib.reload(model)
#importlib.reload(data)
jax.config.update("jax_enable_x64", True)
print("imported modules")

def profile_function(name, func):

    
    result = None
    start = time.perf_counter()

    result = func()

    # Wait until GPU computations finish
    jax.block_until_ready(result)
    elapsed = time.perf_counter() - start
    print(f"\n{name}")
    print(f"Runtime: {elapsed:.3f} seconds")
    return result
num_pixels = 25
x = np.linspace(-20,20,num_pixels)
coords = np.meshgrid(x,x)
bounds = {
    "inc": (1e-3,np.radians(90) - 1e-3),
    "v0": (100, 500),
    "sigma0": (1e-4, 50),
    "Rd": (1e-4, 10)
}
bounds_list = [(1e-3,np.radians(90) - 1e-3),
    (100, 500),
    (1e-4, 20),
    (1e-4, 10)
]

with open("true_params_1000_mocks_NUTS",'rb') as f:
    true_params_thick = pickle.load(f)

galaxy = thickDiskModel.GalaxyModel(coords = coords,lam0 = 21e-2,c = 3e5, alpha=0.1,bounds=bounds,HdbyRd=0.15)
#galaxy_thin = model.GalaxyModel(coords = coords,lam0 = 21e-2,c = 3e5, alpha=0.1,bounds=bounds)

with open("AllLamData",'rb') as f:
    AllLamData = pickle.load(f)
with open("AllFluxData",'rb') as f:
    AllFluxData = pickle.load(f)
with open("lamErr",'rb') as f:
    lamErr = pickle.load(f)

analysis = FourDAnalysis_efficient.FullAnalysis(true_params_thick,galaxy,bounds,[AllLamData,AllFluxData],[lamErr,0.005])


params = jnp.asarray(true_params_thick[0])

flux = profile_function(
    "Flux model",
    lambda: galaxy.fluxObs(galaxy.coords, params)
)

lam = profile_function(
    "Wavelength model",
    lambda: galaxy.lamObs(galaxy.coords, params)
)

chi2 = profile_function(
    "Chi-squared",
    lambda: galaxy.chisq(
        params,
        [AllLamData[0], AllFluxData[0]],
        [lamErr[0], 0.005]
    )
)

result = profile_function(
    "NUTS inference",
    lambda: analysis.run(0)
)
