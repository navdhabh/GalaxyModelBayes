#!/usr/bin/env python3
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
import FourDAnalysis
import thickDiskModel
import dataThickDisk
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
#importlib.reload(model)
#importlib.reload(data)
jax.config.update("jax_enable_x64", True)
print("imported modules")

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
t1 = time.time()
gendata = dataThickDisk.GenData(coords=coords,num_points=1000,true_params=true_params_thick,fluxErr=0.005,num_pixels=num_pixels,bounds=bounds,HdbyRd=0.15)

true_params_thick,AllLamData,AllFluxData,lamErr = gendata.generate_data()
t2 = time.time()
print("Time taken for data generation:", t2 - t1)
analysis = FourDAnalysis.FullAnalysis(true_params_thick,galaxy,bounds,[AllLamData,AllFluxData],[lamErr,0.005])
#diagnostics = diagnostics_plots.Diagnostics(true_params,4,0,2,[AllLamData,AllFluxData],[lamErr,0.005],bounds_list,true_params[4],galaxy)

print("Generated data")

samples = []
pits = []
rhats = []
os.makedirs("mock_results", exist_ok=True)

for i in range(294,295):

    filename = f"mock_results/mock_{i}.pkl"

    # Skip mocks already completed
    if os.path.exists(filename):
        print(f"Mock {i} already completed. Skipping.")
        continue

    t1 = time.time()
    sample, pit, rhat = analysis.run(i)
    t2 = time.time()
    print("time taken for one mock= ", t2 - t1)
    # Save each mock separately
    with open(filename + ".tmp", "wb") as f:
        pickle.dump({
            "sample": sample,
            "pit": pit,
            "rhat": rhat
        }, f)

    os.replace(filename + ".tmp", filename)

    print(f"Mock {i} completed and saved.", flush=True)


'''
def run_one(mock_id):
    # Each worker creates its own analysis object.
    # Recreate galaxy, data, and analysis here.

    return analysis.run(mock_id)

def main():
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=mp.get_context("spawn")
    ) as executor:
        results = list(executor.map(run_one, range(2)))

    samples, pits, rhats = map(list, zip(*results))

    with open("thick_disk_samples", "wb") as f:
        pickle.dump(samples, f)
    
    with open("thick_disk_pits","wb") as f:
        pickle.dump(pits,f)
    with open("thick_disk_rhats","wb") as f:
        pickle.dump(rhats,f)

if __name__ == "__main__":
    main()
'''
