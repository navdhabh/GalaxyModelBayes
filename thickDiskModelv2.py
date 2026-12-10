
import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial.laguerre import laggauss
jax.config.update("jax_enable_x64", False)
import numpyro
from scipy.special import roots_laguerre
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
from scipy.optimize import minimize_scalar, brentq

class GalaxyModel:

    def __init__(self, coords, lam0, c, alpha, bounds, HdbyRd,num_nodes,res,fraction):

        self.coords = tuple(jnp.asarray(x) for x in coords)
        self.lam0 = lam0
        self.c = c
        self.alpha = alpha
        self.bounds = bounds
        self.HdbyRd = HdbyRd
        self.res = res
        self.labels = ["inc", "v0", "sigma0", "Rd"]
        nodes, weights = roots_laguerre(num_nodes)
        self.fraction = fraction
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
    '''def integration_limits_pixel(self, coords, params):

        xp, yp = coords
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd

        def density(zp):
            x = xp * np.cos(i) + zp * np.sin(i)
            z = -xp * np.sin(i) + zp * np.cos(i)

            return self.sigma((x, yp, z), params)

        # Search bounds
        width = max(Rd, Hd) * (
            -np.log(float(density(0)) / sigma0)
            - np.log(self.fraction)
        )

        # Find maximum density
        result = minimize_scalar(
            lambda zp: -float(density(zp)),
            bounds=(-width, width),
            method="bounded"
        )

        zp_peak = result.x
        max_rho = density(zp_peak)

        # Find where density equals 1% of maximum
        def F(zp):
            return float(density(zp) - self.fraction * max_rho)

        zp_min = brentq(F, -width, zp_peak)
        zp_max = brentq(F, zp_peak, width)

        return zp_min, zp_peak, zp_max

    def integration_limits(self, coords, params):

        xp, yp = coords
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd

        def g(zp):
            x = xp * jnp.cos(i) + zp * jnp.sin(i)
            z = -xp * jnp.sin(i) + zp * jnp.cos(i)

            r = jnp.sqrt(jnp.maximum(x**2 + yp**2, 1e-12))

            return r / Rd + jnp.abs(z) / Hd

        # Guaranteed search bounds
        width = jnp.maximum(Rd, Hd) * (
            g(0) - jnp.log(self.fraction)
        )

        # Golden-section search for maximum density
        ratio = (jnp.sqrt(5.0) - 1) / 2

        def search(_, bounds):
            lo, hi = bounds

            m1 = hi - ratio * (hi - lo)
            m2 = lo + ratio * (hi - lo)

            left = g(m1) < g(m2)

            return (
                jnp.where(left, lo, m1),
                jnp.where(left, m2, hi)
            )

        lo, hi = jax.lax.fori_loop(
            0, 32, search, (-width, width)
        )

        zp_peak = (lo + hi) / 2

        target = g(zp_peak) - jnp.log(self.fraction)

        # Find threshold crossings
        def find_limit(edge):

            def step(_, bounds):
                inside, outside = bounds
                mid = (inside + outside) / 2

                above = g(mid) < target

                return (
                    jnp.where(above, mid, inside),
                    jnp.where(above, outside, mid)
                )

            inside, outside = jax.lax.fori_loop(
                0, 24, step, (zp_peak, edge)
            )

            return (inside + outside) / 2

        return find_limit(-width), zp_peak, find_limit(width)'''
    def integration_limits(self, coords, params):

        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd

        '''width = -jnp.log(self.fraction) * jnp.maximum(
            Rd * jnp.sin(i),
            Hd * jnp.cos(i)
        )'''
        width = -jnp.log(self.fraction) / (jnp.sin(i)/Rd + jnp.cos(i)/Hd)

        return -width, width
            
    def integration_grid(self, coords, params):
        # this is to make sure that the integration points are concentrated around the region where 
        # density is maximum
        xp, yp = coords
        i = params[0]

        zp_min, zp_max = self.integration_limits(
            coords, params
        )

        zp_split = jnp.clip(
            xp / jnp.tan(i), zp_min, zp_max
        )

        t = jnp.linspace(0, 1, self.res)
        t = t.reshape((-1,) + (1,) * jnp.ndim(xp))

        zp1 = zp_split - (zp_split - zp_min) * (1 - t)**2
        zp2 = zp_split + (zp_max - zp_split) * t**2

        return jnp.concatenate([zp1, zp2[1:]], axis=0)
    
    def lamObs1(self, coords, params):

        xp, yp = coords
        i = params[0]

        zp_min, zp_max = self.integration_limits(coords, params)
        
        zp = jnp.linspace(zp_min, zp_max, self.res)
        zp = zp.reshape((-1,) + (1,) * jnp.ndim(xp))
        zp = self.integration_grid(coords, params)
        x = xp[None, ...] * jnp.cos(i) + zp * jnp.sin(i)
        y = jnp.broadcast_to(yp, x.shape)
        z = -xp[None, ...] * jnp.sin(i) + zp * jnp.cos(i)

        rho = self.sigma((x, y, z), params)
        vlos = self.vLOS((x, y, z), params)

        numerator = jnp.trapezoid(rho * vlos, zp, axis=0)
        denominator = jnp.trapezoid(rho, zp, axis=0)

        mean_vlos = numerator / jnp.maximum(denominator, 1e-15)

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
    
    def fluxObs1(self, coords, params):

        xp, yp = coords
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd

        zp_min, zp_max = self.integration_limits(coords, params)

        zp = jnp.linspace(zp_min, zp_max, self.res)
        zp = zp.reshape((-1,) + (1,) * jnp.ndim(xp))
        zp = self.integration_grid(coords, params)
        x = xp[None, ...] * jnp.cos(i) + zp * jnp.sin(i)
        y = jnp.broadcast_to(yp, x.shape)
        z = -xp[None, ...] * jnp.sin(i) + zp * jnp.cos(i)

        rho = self.sigma((x, y, z), params)

        brightness = jnp.trapezoid(rho, zp, axis=0)

        weights = brightness / jnp.sum(brightness)

        total_flux = self.alpha * 4 * jnp.pi * sigma0 * Rd**2 * Hd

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
    def plot_integration(self, coords, params):

        xp, yp = coords
        i = params[0]
        Rd = params[3]
        zp_min, zp_max = self.integration_limits(
            coords, params
        )

        zp_grid = self.integration_grid(coords, params)

        def density(zp):
            x = xp * jnp.cos(i) + zp * jnp.sin(i)
            z = -xp * jnp.sin(i) + zp * jnp.cos(i)

            return self.sigma((x, yp, z), params)

        zp = jnp.linspace(-10 * Rd, 15 * Rd, 1000)

        
        plt.figure()
        plt.plot(zp, density(zp), 'k-', label='Density profile along the LOS')

        plt.scatter(zp_grid, density(zp_grid),
                    color='blue', s=15, label='Integration points')

        '''plt.axhline(fraction * density(zp_peak),
                    linestyle='--', label='Flux threshold')

        plt.axvline(zp_peak, color='red',
                    linestyle=':', label='Density peak')'''

        plt.axvline(xp * jnp.tan(i), color='grey',
                    linestyle=':', label='Midplane (z=0)')
        plt.axvline(-xp / jnp.tan(i),linestyle=':',label = 'closest radial distance to the center')
        plt.xlabel("Line-of-sight position z'")
        plt.ylabel("Density")
        plt.legend(loc='upper left')
        plt.title(f"Inclination = {i:.2f}, (x',y') = ({xp},{yp}),Rd = {Rd}")
        plt.show()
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
