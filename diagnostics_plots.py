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


import model
import data
import FourDAnalysis

class Diagnostics:

    def __init__(self, all_true_params,index, indx1, indx2,
                 data,err,bounds,best_estimate,galaxy ):
        self.index = index
        self.indx1 = indx1
        self.indx2 = indx2
        self.lamData = data[0][index]
        self.fluxData = data[1][index]
        self.lamErr = err[0][index]
        self.fluxErr = err[1]
        self.bounds = bounds
        self.param1_min = bounds[indx1][0]
        self.param2_min = bounds[indx2][0]
        self.param1_max = bounds[indx1][1]
        self.param2_max = bounds[indx2][1]
        self.best_estim = best_estimate
        self.true = all_true_params[index]
        self.galaxy = galaxy
        self.bounds_list2D = [(self.param1_min,self.param1_max),(self.param2_min,self.param2_max)]
        self.labels = ['inc','v0','sigma0','Rd']
    def chisq2D(self,params):
        param1,param2 = params
        dum_true_params = self.true.copy()
        dum_true_params[self.indx1] = param1
        dum_true_params[self.indx2] = param2
        return self.galaxy.chisq(
                dum_true_params,
                [self.lamData,self.fluxData],
                [self.lamErr,
                self.fluxErr]
            )

    def chi_sq2D(self,params):
        chi_sq_vals = []
        

        for param1, param2 in params:
            dum_true_params = self.true.copy()
            dum_true_params[self.indx1] = param1
            dum_true_params[self.indx2] = param2

            chi_sq_val = self.galaxy.chisq(
                dum_true_params,
                [self.lamData,self.fluxData],
                [self.lamErr,
                self.fluxErr]
            )
            chi_sq_vals.append(chi_sq_val)
        return np.array(chi_sq_vals)
        
        
    def plot2Dchisq(self):
        n_grid = 51
        param1_values = np.linspace(self.param1_min, self.param1_max, n_grid)
        param2_values = np.linspace(self.param2_min, self.param2_max, n_grid)
    
        grid1, grid2 = np.meshgrid(param1_values, param2_values)
        param_values = np.column_stack((grid1.ravel(), grid2.ravel()))
    
        chi_sq_values = self.chi_sq2D(param_values).reshape(n_grid, n_grid)
        min_idx = np.unravel_index(np.argmin(chi_sq_values),
                                chi_sq_values.shape)
    
        print("Minimum chi-squared:", np.min(chi_sq_values))
        print("Best-fit parameters:",
            param1_values[min_idx[1]],
            param2_values[min_idx[0]])
    
        print("True parameters:",
            self.true[self.indx1],self.true[self.indx2])
        extent = [
            self.param2_min, self.param2_max,
            self.param1_min, self.param1_max
        ]
        log_posterior_grid = -0.5 * chi_sq_values
        
        posterior = np.exp(
            log_posterior_grid - logsumexp(log_posterior_grid)
        )
    
        fig1, ax = plt.subplots()
    
        im = ax.imshow(
            np.exp(log_posterior_grid.T - np.max(log_posterior_grid)),
            extent=extent,
            aspect='auto',
            origin='lower',
            cmap='viridis'
        )
    
        ax.scatter(self.true[self.indx2], self.true[self.indx1],
                    c='yellow', marker='x')
        ax.scatter(self.best_estim[self.indx2],self.best_estim[self.indx1],c='yellow')
        ax.set_xlabel(self.labels[self.indx2])
        ax.set_ylabel(self.labels[self.indx1])
        fig1.colorbar(im, ax=ax, label=r'$P/P_{\max}$')
    
        plt.show()

    def model2D(self,data, err):
        lamDataObs,fluxDataObs = data
        lamErr,fluxErr = err
        #priors sampling
        #flat priors on i, v0, sigma0, Rd
        fixed_params = jnp.asarray(self.true)
        param1 = numpyro.sample(self.labels[self.indx1], numpyro.distributions.Uniform(self.param1_min,self.param1_max))
        param2 = numpyro.sample(self.labels[self.indx2], numpyro.distributions.Uniform(self.param2_min, self.param2_max))
        

        params = fixed_params.at[self.indx1].set(param1)
        params = params.at[self.indx2].set(param2)
    
    
    
        lamModel = self.galaxy.lamObs(self.galaxy.coords,params)
        fluxModel = self.galaxy.fluxObs(self.galaxy.coords,params)

        with numpyro.plate('data_lam', lamModel.size):
            numpyro.sample('lam_obs', numpyro.distributions.Normal(lamModel.flatten(), lamErr.flatten()), obs=lamDataObs.flatten())
        with numpyro.plate('data_flux', fluxModel.size):
            numpyro.sample('flux_obs', numpyro.distributions.Normal(fluxModel.flatten(), fluxErr), obs=fluxDataObs.flatten())

    def run2D(self):
        kernel = NUTS(
            self.model2D,
            dense_mass=True)
            
            
        mcmc = MCMC(
        kernel,
        num_warmup=5000,
        num_samples=3000,
        num_chains=1,
        chain_method="sequential"
        )
        mcmc.run(
        random.key(0),
        data=[self.lamData, self.fluxData],
        err=[self.lamErr, self.fluxErr]
        ) 
        mcmc.print_summary()
    
        idata = az.from_numpyro(mcmc)
    
        az.plot_trace(
            idata,
            var_names=[self.labels[self.indx1],self.labels[self.indx2]]
        )
        plt.tight_layout()
        plt.show()

    def plot_residuals(self):
        pt1 = self.best_estim
        
        lam_obs = self.lamData
        lam_pred1 = self.galaxy.lamObs(self.galaxy.coords, pt1)
        
        flux_obs = self.fluxData
        flux_pred1 = self.galaxy.fluxObs(self.galaxy.coords, pt1)  
        
        data = [
            lam_obs, lam_pred1, (lam_obs - lam_pred1)/self.lamErr,
            flux_obs, flux_pred1, (flux_obs - flux_pred1)/self.fluxErr
        ]
    
        titles = [
            'Observed Lambda', 'Predicted Lambda 1 - inclination', 'Lambda Residual',
            'Observed Flux', 'Predicted Flux 1', 'Flux Residual',
            
        ]
    
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    
        for ax, img, title in zip(axes.flat, data, titles):
            im = ax.imshow(img, origin='lower', cmap='viridis')
            ax.set_title(title)
            plt.colorbar(im, ax=ax)
    
        plt.tight_layout()
        plt.show()

    def plot2Dgrad(self):


        n_grid = 50
        param1_values = np.linspace(self.param1_min, self.param1_max, n_grid)
        param2_values = np.linspace(self.param2_min, self.param2_max, n_grid)
    
        grid1, grid2 = np.meshgrid(param1_values, param2_values)
    
        param_values = np.column_stack((
            grid1.ravel(),
            grid2.ravel()
        ))
        print(n_grid)
        chi_sq_values = self.chi_sq2D(param_values).reshape(n_grid, n_grid)
        def chi2_free(p):
            params = jnp.asarray(self.true)
            params = params.at[self.indx1].set(p[0])
            params = params.at[self.indx2].set(p[1])
    
            return self.galaxy.chisq(params,[self.lamData,self.fluxData],[self.lamErr,self.fluxErr])
    
        grad_fn = vmap(grad(chi2_free))
        gradients = np.asarray(grad_fn(jnp.asarray(param_values)))
        
        d1 = -gradients[:, 0].reshape(n_grid, n_grid)
        d2 = -gradients[:, 1].reshape(n_grid, n_grid)
        range1 = self.param1_max - self.param1_min
        range2 = self.param2_max - self.param2_min
    
        u = d1 * range1
        v = d2 * range2
    
        magnitude = np.sqrt(u**2 + v**2)
        u /= np.maximum(magnitude, 1e-12)
        v /= np.maximum(magnitude, 1e-12)
    
        
        fig, ax = plt.subplots()
    
        im = ax.contourf(
        grid2.T, grid1.T,
        np.log10(chi_sq_values.T),
        levels=30,
        cmap='viridis'
        )
        step = 2
    
        ax.quiver(grid2[::step, ::step].T,grid1[::step, ::step].T,
            v[::step, ::step].T,
            u[::step, ::step].T,
            color='white',
            pivot='mid',
            scale=30,angles='uv'
        )
    
        ax.scatter(
        self.true[self.indx2],
        self.true[self.indx1],
        color='red',
        marker='*',
        s=200,
        label='True parameters',
        zorder=5
        )
        #ax.scatter(best_estimate[indx2],best_estimate[indx1],color='yellow',s=200,label='Best fit')
    
        ax.set_xlabel(self.labels[self.indx2])
        ax.set_ylabel(self.labels[self.indx1])
        ax.legend()
        print("True chi2:", chi2_free(jnp.array([
        self.true[self.indx1],
        self.true[self.indx2]
        ]))
        
        )
        plt.colorbar(im)

    def optimize2D(self):

        init = [np.random.uniform(self.param1_min,self.param1_max,1)[0], np.random.uniform(self.param2_min,self.param2_max,1)[0] ] 
        print(minimize(self.chisq2D,init,bounds=self.bounds_list2D))


    