
import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import pickle
import thickDiskModel
#jax.config.update("jax_enable_x64", True)

class GenData:
    def __init__(self, coords, num_points, true_params, fluxErr, num_pixels,bounds,HdbyRd,num_nodes):
        self.coords = coords
        self.num_points = num_points
        self.fluxErr = fluxErr
        self.HdbyRd = HdbyRd
        self.num_pixels = num_pixels
        self.num_nodes = num_nodes
        self.bounds = bounds
        self.true_params = true_params
        
    def generate_noise_lambda(self,flux):
        flux = np.maximum(flux, 1e-12)
        return np.random.normal(0, 1e-8*np.max(np.sqrt(flux))/np.sqrt(flux), (1,self.num_pixels, self.num_pixels))
    def generate_data(self):
        AllLamData = []
        AllFluxData = []
        galaxy = thickDiskModel.GalaxyModel(coords=self.coords,lam0=21e-2,c=3e5,alpha=0.1,bounds = self.bounds,HdbyRd=self.HdbyRd,num_nodes=self.num_nodes)
        lamErr = []
        
        for params in self.true_params[:self.num_points]:
            
            gaussian_noise_flux = np.random.normal(0,self.fluxErr,(1,self.num_pixels,self.num_pixels))[0]
            gaussian_noise_lambda = self.generate_noise_lambda(galaxy.fluxObs(self.coords,params))[0]
            AllLamData.append(galaxy.lamObs(self.coords,params) + gaussian_noise_lambda)
            AllFluxData.append(galaxy.fluxObs(self.coords,params) + gaussian_noise_flux)
            flux = galaxy.fluxObs(self.coords,params)
            flux = np.maximum(flux, 1e-12)
            lamErr.append(1e-8*np.max(np.sqrt(flux))/np.sqrt(flux))
        AllLamData = np.array(AllLamData)
        AllFluxData = np.array(AllFluxData)
        lamErr = np.array(lamErr)
        return self.true_params,AllLamData,AllFluxData,lamErr