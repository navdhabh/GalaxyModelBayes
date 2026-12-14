
import matplotlib.pyplot as plt
import numpy as np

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
from matplotlib.colors import LogNorm
from jax import grad
from numpyro.diagnostics import summary

import thickDiskModelv2_transformed
import dataThickDiskv2

#%load_ext autoreload
#%autoreload 2


class FullAnalysis:
    def __init__(self,true_params, galaxy,bounds,data,err):
        self.true = true_params
        self.bounds = bounds
        self.galaxy = galaxy
        self.labels = ['inc', 'v0', 'sigma0', 'Rd']
        self.coords = galaxy.coords
        self.data = data
        self.err = err
    def estimate_inclination(self, fluxData):

        flux = np.asarray(fluxData)

        # Select pixels brighter than 10% of peak flux
        mask = flux > 0.1 * np.max(flux)

        # Measure galaxy extent
        y, x = np.where(mask)

        a = max(np.ptp(x), np.ptp(y))
        b = min(np.ptp(x), np.ptp(y))

        # Axis ratio
        inclination = np.arccos(np.clip(b / a, 0, 1))

        return inclination
    def model1(self,data, err):
        lamDataObs, fluxDataObs = data
        lamErr, fluxErr = err
        #priors sampling
        #flat priors on i, v0, sigma0, Rd
        inc = numpyro.sample('inc', numpyro.distributions.Uniform(self.bounds['inc'][0], self.bounds['inc'][1]))
        v0 = numpyro.sample('v0', numpyro.distributions.Uniform(self.bounds['v0'][0], self.bounds['v0'][1]))
        sigma0 = numpyro.sample('sigma0', numpyro.distributions.Uniform(self.bounds['sigma0'][0], self.bounds['sigma0'][1]))
        Rd = numpyro.sample('Rd', numpyro.distributions.Uniform(self.bounds['Rd'][0], self.bounds['Rd'][1]))

        params = jnp.array([inc,v0,sigma0,Rd])
        #flux_fast = jax.jit(self.galaxy.fluxObs)

        
        lamModel = self.galaxy.lamObs1(self.coords,params)
        fluxModel = self.galaxy.fluxObs1(self.coords,params)
        #plate tells numpyro that the data points are independent 
        
        
        with numpyro.plate('data_lam', lamModel.size):
            numpyro.sample('lam_obs', numpyro.distributions.Normal(lamModel.flatten(), jnp.array(lamErr).flatten()), obs=lamDataObs.flatten())
        with numpyro.plate('data_flux', fluxModel.size):
            numpyro.sample('flux_obs', numpyro.distributions.Normal(fluxModel.flatten(), fluxErr), obs=fluxDataObs.flatten())


    def run(self,mock_id):
        
        #print(f"Starting run {mock_id}/999", flush=True)
        lamData,fluxData = self.data
        lamErr,fluxErr = self.err
        inc_init = self.estimate_inclination(fluxData[mock_id])
        print(inc_init)
        inc_init = np.clip(
            inc_init,
            np.deg2rad(5),
            np.deg2rad(85)
        )
        print(inc_init,self.true[mock_id])
        kernel = NUTS(self.model1,dense_mass=True,init_strategy=init_to_value(
            values={"inc": jnp.asarray(inc_init)}
        ))
        '''
        kernel = NUTS(
            self.model1,
            dense_mass=True,
            init_strategy=init_to_value(
                values=dict(zip(self.labels, self.true[mock_id]))
            )
        )
        '''
        num_samples = 700
        mcmc = MCMC(kernel, num_warmup=200, num_samples=num_samples,num_chains=1,progress_bar=True)
        mcmc.run(
            random.key(mock_id),[lamData[mock_id],fluxData[mock_id]],[lamErr[mock_id],fluxErr],
            extra_fields=("num_steps",)
        )

        mcmc.print_summary()
        leapfrog_steps = mcmc.get_extra_fields()["num_steps"]
        
        print("Mean steps:", jnp.mean(leapfrog_steps))
        samples_1 = mcmc.get_samples()
        idata = az.from_numpyro(mcmc)

        az.plot_trace(idata)
        plt.show()
        
        samples_array = jnp.stack([
        samples_1['inc'],
        samples_1['v0'],
        samples_1['sigma0'],
        samples_1['Rd']
        ], axis=1)
        
        summary_dict = summary(mcmc.get_samples(group_by_chain=True))
        r_hat = []
        for i in self.labels:
            r_hat.append(summary_dict[i]['r_hat'])
        pit = jnp.mean(samples_array <= self.true[mock_id], axis=0)
        #plt.close('all')
        
        return idata,samples_array, pit,r_hat