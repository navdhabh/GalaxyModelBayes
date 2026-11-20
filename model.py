import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
from scipy import integrate as integrate
import pandas as pd
from scipy.optimize import minimize
import emcee
import pickle
import corner
from scipy import stats
from scipy.special import logsumexp
import jax
import jax.numpy as jnp
import jax.random as random
from numpyro.infer import MCMC, NUTS
import numpyro
from scipy.ndimage import label
from jax import jit, vmap
import arviz as az
from numpyro.infer.initialization import init_to_sample
from scipy.stats import kstest
from numpyro.infer.initialization import init_to_value
from numpyro.infer.initialization import init_to_uniform
from matplotlib.colors import LogNorm
from jax import grad
import time 
from concurrent.futures import ProcessPoolExecutor
from numpyro.diagnostics import summary
import multiprocessing as mp



jax.config.update("jax_enable_x64", True)
# razor thin disk of gas
class GalaxyModel:
    def __init__(self, coords, lam0, c, alpha, bounds,):
        self.coords = coords
        self.lam0 = lam0
        self.c = c
        self.alpha = alpha
        self.bounds = bounds
        self.labels = ["inc", "v0", "sigma0", "Rd"]
        
# physics functions
    def vIntrinsic(self,coords, params):
        x, y = coords
        i, v0, sigma0, Rd = params
        
        r = jnp.sqrt(x**2 + y**2)
        
        return v0 * jnp.arctan(r / Rd)
    def vIntrinsicR(self, r, params):
        i, v0, sigma0, Rd = params.T
        v0 = v0
        Rd = Rd
        print(r,Rd)
        return v0*jnp.arctan(r/Rd)
    def vLOS(self, coords_obs, params):
        xp, yp = coords_obs
        i, v0, sigma0, Rd = params

        x = xp / jnp.cos(i)
        y = yp

        r2 = x**2 + y**2
        safe_r = jnp.sqrt(jnp.where(r2 > 0, r2, 1.0))

        velocity = (
            v0 * jnp.arctan(safe_r / Rd)
            * jnp.sin(i) * y / safe_r
        )


        return jnp.where(r2 > 0, velocity, 0.0)
    def lamObs(self, coords_obs, params):
        return self.lam0 * (1 - self.vLOS(coords_obs, params) / self.c)
    def sigma(self,coords, params):
        x, y = coords
        i, v0, sigma0, Rd = params
        sigma0 = sigma0
        Rd = Rd
        r = jnp.sqrt(x**2 + y**2)
        return sigma0 * jnp.exp(-r / Rd)

    def fluxObs(self,coords_obs, params):
        xp, yp = coords_obs
        i, v0, sigma0, Rd = params
        R2 = (xp / jnp.cos(i))**2 + yp**2
        #so that when R = 0 gradient is 0 instead of undefined
        safe_R = jnp.sqrt(jnp.where(R2 > 0, R2, 1.0))
        R = jnp.where(R2 > 0, safe_R, 0.0)

        log_brightness = -R / Rd
        weights = jax.nn.softmax(log_brightness.ravel())
        total_flux = self.alpha * 2 * jnp.pi * sigma0 * Rd**2
        return total_flux * weights.reshape(xp.shape)
    
# bayesian statistics  

    def chisq(self,params, data, err):
        lamDataObs,fluxDataObs = data
        lamErr, fluxErr = err
        i, v0, sigma0, Rd = params

        lamModel = self.lamObs(self.coords, params)
        fluxModel = self.fluxObs(self.coords, params)

        num1 = lamModel - lamDataObs
        num2 = fluxModel - fluxDataObs

        return jnp.sum((num1 / lamErr)**2) + jnp.sum((num2 / fluxErr)**2)
        

    def lnprior1(self,parameters):
        i, v0, sigma0, Rd = parameters
        theta_min = self.bounds['inc'][0]
        theta_max = self.bounds['inc'][1]
        v0_min = self.bounds['v0'][0]
        v0_max = self.bounds['v0'][1]
        sigma0_min = self.bounds['sigma0'][0]
        sigma0_max = self.bounds['sigma0'][1]
        rd_min = self.bounds['Rd'][0]
        rd_max = self.bounds['Rd'][1]
        valid = ((theta_min <= i) & (i <= theta_max) &
            (v0_min <= v0) & (v0 <= v0_max) &
            (sigma0_min <= sigma0) & (sigma0 <= sigma0_max) &
            (rd_min <= Rd) & (Rd <= rd_max)
        )

        return jnp.where(valid, 0.0, -jnp.inf)


    def log_likelihood(self,parameters, data, err):
        return -0.5 * self.chisq(
            parameters, data, err)


    def log_probability(self,parameters, data, err):
        lp = self.lnprior1(parameters)

        return lp + self.log_likelihood(
            parameters, data, err)



