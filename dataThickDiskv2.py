
import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import pickle
import thickDiskModelv2
jax.config.update("jax_enable_x64", False)

class GenData:
    def __init__(self, coords, num_points, true_params, fluxErr, num_pixels,bounds,HdbyRd,res,fraction):
        self.coords = coords
        self.num_points = num_points
        self.fluxErr = fluxErr
        self.HdbyRd = HdbyRd
        self.num_pixels = num_pixels
        self.res = res
        self.bounds = bounds
        self.true_params = true_params
        self.fraction = fraction
    def generate_noise_lambda(self,flux):
        flux = np.maximum(flux, 1e-12)
        return np.random.normal(0, 1e-8*np.max(np.sqrt(flux))/np.sqrt(flux), (1,self.num_pixels, self.num_pixels))
    def generate_data(self):

        AllLamData = []
        AllFluxData = []
        lamErr = []

        galaxy = thickDiskModelv2.GalaxyModel(
            coords=self.coords,
            lam0=21e-2,
            c=3e5,
            alpha=0.1,
            bounds=self.bounds,
            HdbyRd=self.HdbyRd,
            num_nodes=100,
            res=self.res,
            fraction=self.fraction
        )

        for params in self.true_params[:self.num_points]:

            flux = np.asarray(
                galaxy.fluxObs1(self.coords, params),
                dtype=np.float32
            )

            # lamObs1 now returns wavelength shift
            delta_lam = np.asarray(
                galaxy.lamObs1(self.coords, params),
                dtype=np.float32
            )

            flux_safe = np.maximum(flux, 1e-12)

            lambda_error = (
                1e-8 * np.max(np.sqrt(flux_safe))
                / np.sqrt(flux_safe)
            ).astype(np.float32)

            gaussian_noise_lambda = np.random.normal(
                0, lambda_error
            ).astype(np.float32)

            gaussian_noise_flux = np.random.normal(
                0, self.fluxErr, size=flux.shape
            ).astype(np.float32)

            AllLamData.append(delta_lam + gaussian_noise_lambda)
            AllFluxData.append(flux + gaussian_noise_flux)
            lamErr.append(lambda_error)

        return (
            np.asarray(self.true_params[:self.num_points]),
            np.asarray(AllLamData),
            np.asarray(AllFluxData),
            np.asarray(lamErr)
        )