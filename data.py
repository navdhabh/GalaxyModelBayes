
import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import pickle
import model
import thickDiskModel
jax.config.update("jax_enable_x64", True)

class GenData:
    def __init__(self, coords, num_points,  fluxErr, num_pixels,bounds):
        self.coords = coords
        self.num_points = num_points
        self.fluxErr = fluxErr
        self.num_pixels = num_pixels
        self.bounds = bounds   
        
    
    
    def generate_noise_lambda(self,flux):
        flux = np.maximum(flux, 1e-12)
        return np.random.normal(0, 1e-8*np.max(np.sqrt(flux))/np.sqrt(flux), (1,self.num_pixels, self.num_pixels))
    
    def generate_data(self):
        AllLamData = []
        AllFluxData = []
        galaxy = thickDiskModel.GalaxyModel(coords=self.coords,lam0=21e-2,c=3e5,alpha=0.1,bounds = self.bounds)
        true_params = []
        with open('/Users/navdha/Project 1/true_params_1000_mocks_NUTS','rb') as fp:
            true_params = pickle.load(fp)
        lamErr = []
        for params in true_params[:self.num_points]:
            
            gaussian_noise_flux = np.random.normal(0,self.fluxErr,(1,self.num_pixels,self.num_pixels))[0]
            gaussian_noise_lambda = self.generate_noise_lambda(galaxy.fluxObs(self.coords,params))[0]
            AllLamData.append(galaxy.lamObs(self.coords,params) + gaussian_noise_lambda)
            AllFluxData.append(galaxy.fluxObs(self.coords,params) + gaussian_noise_flux)
            flux = galaxy.fluxObs(self.coords,params)
            lamErr.append(1e-8*np.max(np.sqrt(flux))/np.sqrt(flux))
        return true_params,AllLamData,AllFluxData,lamErr