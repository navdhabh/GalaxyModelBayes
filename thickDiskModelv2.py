
import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.laguerre import laggauss
jax.config.update("jax_enable_x64", False)
import numpyro
from scipy.special import roots_laguerre

class GalaxyModel:

    def __init__(self, coords, lam0, c, alpha, bounds, HdbyRd,num_nodes,res):

        self.coords = tuple(jnp.asarray(x) for x in coords)
        self.lam0 = lam0
        self.c = c
        self.alpha = alpha
        self.bounds = bounds
        self.HdbyRd = HdbyRd
        self.res = res
        self.labels = ["inc", "v0", "sigma0", "Rd"]
        nodes, weights = roots_laguerre(num_nodes)

        self.lag_nodes = jnp.asarray(nodes)
        self.lag_weights = jnp.asarray(weights)
            

    def vIntrinsic(self, coords, params):

        x, y, z = coords
        i, v0, sigma0, Rd = params

        r = jnp.sqrt(x**2 + y**2)

        return v0 * jnp.arctan(r / Rd)

    def vIntrinsicR(self, r, params):

        i, v0, sigma0, Rd = params.T

        return v0 * jnp.arctan(r / Rd)

    
    def vLOS(self, coords, params):

        x,y,z = coords
        i, v0, sigma0, Rd = params

        
        #z = xp * jnp.sin(i) + zp*jnp.cos(i)
        r2 = x**2 + y**2
        safe_r = jnp.sqrt(jnp.where(r2 > 0, r2, 1.0))

        velocity = (
            v0 * jnp.arctan(safe_r / Rd)
            * jnp.sin(i) * y / safe_r
        )

        return jnp.where(r2 > 0, velocity, 0.0)
    
    '''

    def vLOS(self, coords_obs, params):
    
        xp, yp = coords_obs
        i, v0, sigma0, Rd = params

        x = xp / jnp.cos(i)
        y = yp
        #z = xp * jnp.sin(i) + zp*jnp.cos(i)
        r2 = x**2 + y**2
        safe_r = jnp.sqrt(jnp.where(r2 > 0, r2, 1.0))

        velocity = (
            v0 * jnp.arctan(safe_r / Rd)
            * jnp.sin(i) * y / safe_r
        )

        return jnp.where(r2 > 0, velocity, 0.0)
    '''
    def lamObs(self, coords_obs, params):
        return self.lam0 * (
            1.0 - self.vLOS(coords_obs, params) / self.c
        )

    

    # --------------------------------------------------
    # Three-dimensional density
    # --------------------------------------------------

    def sigma(self, coords, params):

        x, y, z = coords
        i, v0, sigma0, Rd = params

        Hd = self.HdbyRd * Rd

        r2 = x**2 + y**2
        r = jnp.sqrt(jnp.maximum(r2, 1e-12))

        return sigma0 * jnp.exp(
            -r / Rd - jnp.abs(z) / Hd
        )
    def lamObs1(self,coords,params):
    
    
        xp, yp = coords
        i, v0, sigma0, Rd = params

        Hd = self.HdbyRd * Rd

        zp1 = jnp.linspace(-50.0, 50.0, self.res)
        zp2 = jnp.linspace(0.0, 50.0, self.res)

        sin_i = jnp.sin(i)
        cos_i = jnp.cos(i)

        # Negative line of sight
        x1 = xp[None, ...] * cos_i + zp1[:, None, None] * sin_i
        y1 = jnp.broadcast_to(yp, x1.shape)
        z1 = -xp[None, ...] * sin_i + zp1[:, None, None] * cos_i

        density1 = self.sigma((x1, y1, z1), params) * self.lam0 * (1.0 - self.vLOS((x1, y1,z1), params) / self.c)

        # Positive line of sight
        x2 = xp[None, ...] * cos_i + zp2[:, None, None] * sin_i
        y2 = jnp.broadcast_to(yp, x2.shape)
        z2 = -xp[None, ...] * sin_i + zp2[:, None, None] * cos_i

        density2 = self.sigma((x2, y2, z2), params) * self.lam0 * (1.0 - self.vLOS((x2, y2, z2), params) / self.c)
        rho1 = self.sigma((x1, y1, z1), params)
        rho2 = self.sigma((x2, y2, z2), params)

        vlos1 = self.vLOS((x1, y1, z1), params)
        vlos2 = self.vLOS((x2, y2, z2), params)

        numerator = (
            jnp.trapezoid(rho1 * vlos1, zp1, axis=0)
            + jnp.trapezoid(rho2 * vlos2, zp2, axis=0)
        )

        denominator = (
            jnp.trapezoid(rho1, zp1, axis=0)
            + jnp.trapezoid(rho2, zp2, axis=0)
        )

        mean_vlos = numerator / jnp.maximum(denominator, 1e-30)

        return -self.lam0 * mean_vlos / self.c

    '''
    def fluxObs(self, coords_obs, params):

        xp, yp = coords_obs
        ny0, nx0 = xp.shape

        dx = xp[0, 1] - xp[0, 0]
        dy = yp[1, 0] - yp[0, 0]

        # Pad grid by factor of 1, preserving pixel spacing
        nx, ny =  nx0, ny0

        kx = 2 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
        ky = 2 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)

        kx = kx[None, :]
        ky = ky[:, None]

        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd

        sin_i = jnp.sin(i)
        cos_i = jnp.cos(i)

        # FT of rho(x,y,z)

        radial = (1.0 + Rd**2 * (kx**2 * cos_i**2 + ky**2))**1.5
        vertical = (1.0 + Hd**2 * kx**2 * sin_i**2)

        F = 1.0 / (radial * vertical)

        brightness = jnp.real(jnp.fft.ifft2(F))
        brightness = jnp.fft.fftshift(brightness)

        sy = (ny - ny0) 
        sx = (nx - nx0) 

        brightness = brightness[
            sy:sy + ny0,
            sx:sx + nx0
        ]

        brightness = jnp.maximum(brightness, 0.0)

        # Normalize only over original region
        weights = brightness / jnp.sum(brightness)

        total_flux = (self.alpha * 4 * jnp.pi * sigma0 * Rd**2 * Hd
        )

        return total_flux * weights    
    '''
    
    '''
    def lamObs(self, coords_obs2D, params):
        xp, yp = coords_obs2D
        i, v0, sigma0, Rd = params

        sin_i = jnp.sin(i)
        cos_i = jnp.cos(i)
        x = xp * cos_i - s * sin_i
        y = yp
        z = xp * sin_i + s * cos_i
    '''

    '''
    def fluxObs(self, coords_obs, params):

        xp, yp = coords_obs
        i, v0, sigma0, Rd = params

        sin_i = jnp.sin(i)
        cos_i = jnp.cos(i)

        h = self.HdbyRd

        x = xp / (Rd * cos_i)
        y2 = (yp / Rd)**2

        t = self.lag_nodes[:, None, None]
        w = self.lag_weights[:, None, None]

        shift = h * sin_i / cos_i * t

        r_plus = jnp.sqrt((x[None, ...] + shift)**2 + y2)
        r_minus = jnp.sqrt((x[None, ...] - shift)**2 + y2)

        brightness = jnp.sum(
            w * (jnp.exp(-r_plus) + jnp.exp(-r_minus)),
            axis=0
        )

        total_flux = (
            self.alpha * 4 * jnp.pi
            * sigma0 * Rd**3 * h
        )

        return total_flux * brightness / jnp.sum(brightness)
    '''
    
    def fluxObs1(self,coords,params):


        xp, yp = coords
        i, v0, sigma0, Rd = params

        Hd = self.HdbyRd * Rd

        zp1 = jnp.linspace(-50.0, 0.0, self.res)
        zp2 = jnp.linspace(0.0, 50.0, self.res)

        sin_i = jnp.sin(i)
        cos_i = jnp.cos(i)

        # Negative line of sight
        x1 = xp[None, ...] * cos_i + zp1[:, None, None] * sin_i
        y1 = jnp.broadcast_to(yp, x1.shape)
        z1 = -xp[None, ...] * sin_i + zp1[:, None, None] * cos_i

        density1 = self.sigma((x1, y1, z1), params)

        # Positive line of sight
        x2 = xp[None, ...] * cos_i + zp2[:, None, None] * sin_i
        y2 = jnp.broadcast_to(yp, x2.shape)
        z2 = -xp[None, ...] * sin_i + zp2[:, None, None] * cos_i

        density2 = self.sigma((x2, y2, z2), params)

        # Integrate both halves
        brightness1 = jnp.trapezoid(density1, zp1, axis=0)
        brightness2 = jnp.trapezoid(density2, zp2, axis=0)

        brightness = brightness1 + brightness2

        # Normalize
        weights = brightness / jnp.sum(brightness)

        total_flux = (
            self.alpha * 4 * jnp.pi
            * sigma0 * Rd**2 * Hd
        )

        return total_flux * weights

    # --------------------------------------------------
    # Chi-squared
    # --------------------------------------------------

    def chisq(self, params, data, err):

        lamDataObs, fluxDataObs = data
        lamErr, fluxErr = err

        lamModel = self.lamObs1(self.coords, params)
        fluxModel = self.fluxObs1(self.coords, params)

        return (
            jnp.sum(((lamModel - lamDataObs) / lamErr)**2)
            + jnp.sum(((fluxModel - fluxDataObs) / fluxErr)**2)
        )

    # --------------------------------------------------
    # Uniform prior
    # --------------------------------------------------

    def lnprior1(self, parameters):

        i, v0, sigma0, Rd = parameters

        valid = (
            (self.bounds["inc"][0] <= i)
            & (i <= self.bounds["inc"][1])
            & (self.bounds["v0"][0] <= v0)
            & (v0 <= self.bounds["v0"][1])
            & (self.bounds["sigma0"][0] <= sigma0)
            & (sigma0 <= self.bounds["sigma0"][1])
            & (self.bounds["Rd"][0] <= Rd)
            & (Rd <= self.bounds["Rd"][1])
        )

        return jnp.where(valid, 0.0, -jnp.inf)

    # --------------------------------------------------
    # Likelihood
    # --------------------------------------------------

    def log_likelihood(self, parameters, data, err):

        return -0.5 * self.chisq(
            parameters, data, err
        )

    # --------------------------------------------------
    # Posterior
    # --------------------------------------------------

    def log_probability(self, parameters, data, err):

        lp = self.lnprior1(parameters)

        return lp + self.log_likelihood(
            parameters, data, err
        )




    def log_lik_numpyro(self, params, data, err):

        lamDataObs, fluxDataObs = data
        lamErr, fluxErr = err

        lamModel = self.lamObs1(self.coords, params)
        fluxModel = self.fluxObs1(self.coords, params)

        loglik_lam = jnp.sum(
            numpyro.distributions.Normal(
                lamModel.flatten(),
                jnp.asarray(lamErr).flatten()
            ).log_prob(lamDataObs.flatten())
        )

        loglik_flux = jnp.sum(
            numpyro.distributions.Normal(
                fluxModel.flatten(),
                fluxErr
            ).log_prob(fluxDataObs.flatten())
        )

        return loglik_lam + loglik_flux
