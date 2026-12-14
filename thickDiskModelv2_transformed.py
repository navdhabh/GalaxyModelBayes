import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import matplotlib.pyplot as plt

from scipy.special import roots_laguerre

jax.config.update("jax_enable_x64", False)

_EPS = 1e-12
_INC_EDGE = 1e-6

class GalaxyModel:

    def __init__(
        self, coords, lam0, c, alpha, bounds,
        HdbyRd, num_nodes, res, fraction
    ):

        self.coords = tuple(
            jnp.asarray(x) for x in coords
        )

        self.lam0 = lam0
        self.c = c
        self.alpha = alpha
        self.bounds = bounds
        self.HdbyRd = HdbyRd
        self.res = int(res)
        self.fraction = fraction

        self.labels = ["inc", "v0", "sigma0", "Rd"]

        # Retain compatibility with the original constructor
        # this bit is no longer needed since no longer doing the Gauss Laguerre integration
        if num_nodes is None:
            self.lag_nodes = jnp.asarray([])
            self.lag_weights = jnp.asarray([])
        else: 
            nodes, weights = roots_laguerre(num_nodes)
            self.lag_nodes = jnp.asarray(nodes)
            self.lag_weights = jnp.asarray(weights)

    # --------------------------------------------------
    # Intrinsic velocity
    # --------------------------------------------------

    def vIntrinsic(self, coords, params):
        x, y, z = coords
        i, v0, sigma0, Rd = params
        r = jnp.sqrt(x**2 + y**2)
        return v0 * jnp.arctan(r / Rd)

    def vIntrinsicR(self, r, params):
        i, v0, sigma0, Rd = params.T
        # in future v(r) = \Sum c_i r^i
        return v0 * jnp.arctan(r / Rd)

    # --------------------------------------------------
    # Line-of-sight velocity
    # --------------------------------------------------

    def vLOS(self, coords, params):
        x, y, z = coords
        i, v0, sigma0, Rd = params
        r2 = x**2 + y**2
        safe_r = jnp.sqrt(jnp.maximum(r2, _EPS))
        velocity = (v0 * jnp.arctan(safe_r / Rd) * jnp.sin(i) * y / safe_r)
        return jnp.where(r2 > 0, velocity, 0.0)

    def lamObs(self, coords_obs, params):
        return self.lam0 * (1.0 - self.vLOS(coords_obs, params) / self.c)

    # --------------------------------------------------
    # Three-dimensional density
    # --------------------------------------------------

    def sigma(self, coords, params):
        x, y, z = coords
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd
        r = jnp.sqrt(jnp.maximum(x**2 + y**2, _EPS))
        return sigma0 * jnp.exp(-r / Rd - jnp.abs(z) / Hd)

    def _log_sigma_shape(self, coords, params):
        # returns log(sigma(x,y,z)/sigma_0)
        x, y, z = coords
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd
        r = jnp.sqrt(jnp.maximum(x**2 + y**2, _EPS))
        return -r / Rd - jnp.abs(z) / Hd

    def _log_density_shape(self, xp, yp, zp, params):
        # returns log(sigma(xp,yp,zp)/sigma_0)
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd
        s = jnp.sin(i)
        c = jnp.cos(i)
        x = xp * c + zp * s
        z = -xp * s + zp * c
        r = jnp.sqrt(jnp.maximum(x**2 + yp**2, _EPS))
        return -r / Rd - jnp.abs(z) / Hd

    # --------------------------------------------------
    # Integration limits
    # --------------------------------------------------

    def integration_limits(self, coords, params):
        '''
        integration limits are based on the optimum limits -z_0, z_0 for the central pixel but 
        are set around the two cusps (when y'=0) so that the integration is done from z_cusp1 - z_0 to z_cusp2 + z_0,
        assuming z_cusp1 < z_cusp2
        '''        
        xp, yp = coords
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd
        s = jnp.sin(i)
        c = jnp.cos(i)
        safe_s = jnp.maximum(jnp.abs(s), _INC_EDGE)
        safe_c = jnp.maximum(jnp.abs(c), _INC_EDGE)
        z_mid = xp * s / safe_c  # Midplane crossing        
        z_rad = -xp * c / safe_s  # Radial closest approach
        # Tail threshold
        frac = jnp.clip(jnp.asarray(self.fraction), 1e-12,0.999999)
        K = -jnp.log(frac)
        k_tail = safe_s / Rd + safe_c / Hd
        tail = K / jnp.maximum(k_tail, _EPS)
        # Include both geometric crossings and tails
        lo = jnp.minimum(z_mid, z_rad) - tail
        hi = jnp.maximum(z_mid, z_rad) + tail
        return lo, hi

    # --------------------------------------------------
    # Split LOS into three intervals - integtate from lo to z_mid (midplane crossing), 
    # z_mid to z_rad (closest radial approach), then z_rad to z_hi
    # --------------------------------------------------

    def integration_edges(self, coords, params):
        xp, yp = coords
        i = params[0]
        s = jnp.sin(i)
        c = jnp.cos(i)
        lo, hi = self.integration_limits(coords, params)
        safe_s = jnp.maximum(jnp.abs(s), _INC_EDGE)
        safe_c = jnp.maximum(jnp.abs(c), _INC_EDGE)
        z_mid = xp * s / safe_c
        z_rad = -xp * c / safe_s
        edges = jnp.stack([lo,z_mid,z_rad,hi], axis=0)
        return jnp.sort(edges, axis=0)

    # --------------------------------------------------
    # coordinate transformation: u -> tau -> z'
    # --------------------------------------------------

    def _grid_parts(self, coords, params, res=None):
        xp, yp = coords
        xp, yp = jnp.broadcast_arrays(jnp.asarray(xp),jnp.asarray(yp))
        coords = (xp, yp)
        edges = self.integration_edges(coords, params)
        a = edges[:-1]
        b = edges[1:]
        # Log density at interval endpoints
        phi_a = self._log_density_shape(xp[None, ...],yp[None, ...],a,params)
        phi_b = self._log_density_shape(
            xp[None, ...],
            yp[None, ...],
            b,
            params
        )
        # Log-density contrast
        D_raw = jnp.abs(phi_a - phi_b)
        D = jnp.clip(D_raw, 0.0, 50.0)
        small = D_raw < 1e-4
        D_safe = jnp.where(small, 1.0, D)
        res_use = self.res if res is None else int(res)
        n = max(3, (res_use + 2) // 3)
        # Uniform transformed coordinate
        u = jnp.linspace(0.0, 1.0, n)
        U = u.reshape((n,) + (1,) * a.ndim)
        # Smooth endpoint transformation - this transformation is only to make sure that 
        tau = ( U - jnp.sin(2.0 * jnp.pi * U) / (2.0 * jnp.pi))        
        V = 1.0 - U
        one_minus_tau = (
            V - jnp.sin(2.0 * jnp.pi * V)
            / (2.0 * jnp.pi)
        )
        dtau_du = 2.0 * jnp.sin(jnp.pi * U)**2
        # Inverse exponential mapping: C = 1 - e^{-kL}, since D = phi_b - phi_a = kL
        C = -jnp.expm1(-D_safe)
        # gives the min value in tau's floating point representation
        tiny = jnp.finfo(tau.dtype).tiny
        log_tau = jnp.log(jnp.maximum(tau, tiny))
        log_one_minus_tau = jnp.log(jnp.maximum(one_minus_tau, tiny))
        # tauC = tau*C
        tauC = tau * C[None, ...]
        use_log1p = tauC < 0.5
        log_den = jnp.where(use_log1p,jnp.log1p(-jnp.where(use_log1p, tauC, 0.0)),
                            jnp.logaddexp(log_one_minus_tau,log_tau - D_safe))
        # log_den = ln(1-tauC) = ln(1 - tau + tau e ^-D) = logaddexp(....)     
        length = jnp.abs(b - a)
        # distance = -L/D ln(1-tau C)
        distance = (-length[None, ...] * log_den / D_safe[None, ...])        
        jac_lin = (length[None, ...] * C[None, ...] / D_safe[None, ...] * dtau_du)
        log_boost = -log_den        
        distance = jnp.where(small[None, ...],length[None, ...] * tau,distance)
        jac_lin = jnp.where(small[None, ...],length[None, ...] * dtau_du,jac_lin)
        log_boost = jnp.where(small[None, ...],0.0,log_boost)        
        high_at_a = phi_a >= phi_b
        z_from_a = a[None, ...] + distance
        z_from_b = b[None, ...] - distance
        z_nodes = jnp.where(
            high_at_a[None, ...],z_from_a,z_from_b)  
        return u, z_nodes, jac_lin, log_boost
    '''def _grid_parts(self, coords, params, res=None):

        # 1. Get pixel coordinates
        xp, yp = jnp.broadcast_arrays(*coords)

        # 2. Get the three integration intervals
        edges = self.integration_edges((xp, yp), params)

        a = edges[:-1]
        b = edges[1:]

        L = b - a

        # 3. Evaluate log-density at interval endpoints
        phi_a = self._log_density_shape(
            xp[None, ...],
            yp[None, ...],
            a,
            params
        )

        phi_b = self._log_density_shape(
            xp[None, ...],
            yp[None, ...],
            b,
            params
        )

        # 4. Calculate exponential density contrast
        D = jnp.abs(phi_a - phi_b)

        small = D < 1e-6
        D_safe = jnp.where(small, 1.0, D)

        # 5. Create uniformly spaced computational coordinates
        res = self.res if res is None else int(res)

        n = max(3, (res + 2) // 3)

        u = jnp.linspace(0.0, 1.0, n)

        U = u.reshape(
            (n,) + (1,) * a.ndim
        )

        # 6. Inverse-exponential transformation
        C = 1.0 - jnp.exp(-D_safe)

        denominator = (
            1.0 - U + U * jnp.exp(-D_safe)
        )

        distance = (
            -L[None, ...]
            / D_safe[None, ...]
            * jnp.log(denominator)
        )

        # 7. Jacobian
        jac = (
            L[None, ...] * C[None, ...]
            / (D_safe[None, ...] * denominator)
        )

        # 8. Constant-density limit
        distance = jnp.where(
            small[None, ...],
            L[None, ...] * U,
            distance
        )

        jac = jnp.where(
            small[None, ...],
            L[None, ...],
            jac
        )

        # 9. Determine higher-density endpoint
        high_at_a = phi_a >= phi_b

        # 10. Construct physical LOS positions
        z_from_a = a[None, ...] + distance
        z_from_b = b[None, ...] - distance

        z_nodes = jnp.where(
            high_at_a[None, ...],
            z_from_a,
            z_from_b
        )

        return u, z_nodes, jac , jac'''

    def transformed_grid(self, coords, params, res=None):
        '''Same interface as before: returns (u, z_nodes, jac).'''
        u, z_nodes, jac_lin, log_boost = self._grid_parts(coords, params, res)
        return u, z_nodes, jac_lin * jnp.exp(log_boost)

    # --------------------------------------------------
    # Integration grid for plotting
    # --------------------------------------------------

    def integration_grid(self, coords, params):
        _, z_nodes, _, _ = self._grid_parts(
            coords, params)
        z_by_interval = jnp.moveaxis(
            z_nodes, 1, 0)
        return z_by_interval.reshape(
            (-1,) + z_nodes.shape[2:])

    # --------------------------------------------------
    # LOS integration
    # --------------------------------------------------

    def integrate_los(self, coords, params):
        xp, yp = jnp.broadcast_arrays(*coords)
        coords = (xp, yp)
        u, zp, jac_lin, log_boost = self._grid_parts(coords, params)
        i = params[0]
        s = jnp.sin(i)
        c = jnp.cos(i)
        # Intrinsic coordinates
        x = (xp[None, None, ...] * c + zp * s)
        y = jnp.broadcast_to(yp[None, None, ...],x.shape)
        z = ( -xp[None, None, ...] * s + zp * c )
        # Physical velocity
        vlos = self.vLOS((x, y, z), params)        
        sigma0 = params[2]
        weighted_rho = (sigma0 * jac_lin * jnp.exp(self._log_sigma_shape((x, y, z), params) + log_boost))
        # Integrate each interval separately
        brightness_by_interval = jnp.trapezoid(weighted_rho,x=u,axis=0)
        numerator_by_interval = jnp.trapezoid(weighted_rho * vlos,x=u,axis=0)
        # Sum interval contributions
        brightness = jnp.sum(brightness_by_interval,axis=0)
        numerator = jnp.sum(numerator_by_interval,axis=0)
        return brightness, numerator

    # --------------------------------------------------
    # Observable predictions
    # --------------------------------------------------

    def observables(self, coords, params):
        brightness, numerator = self.integrate_los(coords, params)
        mean_vlos = numerator / jnp.maximum(brightness, 1e-15)
        lam_shift = (-self.lam0 * mean_vlos / self.c)
        i, v0, sigma0, Rd = params
        Hd = self.HdbyRd * Rd
        weights = brightness / jnp.maximum(jnp.sum(brightness),1e-15)
        total_flux = (self.alpha * 4.0 * jnp.pi * sigma0 * Rd**2 * Hd)
        flux = total_flux * weights
        return lam_shift, flux

    def lamObs1(self, coords, params):
        lam_shift, _ = self.observables(coords, params)
        return lam_shift

    def fluxObs1(self, coords, params):
        _, flux = self.observables(coords, params)
        return flux

    # --------------------------------------------------
    # Chi-squared
    # --------------------------------------------------

    def chisq(self, params, data, err):
        lamDataObs, fluxDataObs = data
        lamErr, fluxErr = err
        lamModel, fluxModel = self.observables(
            self.coords, params)
        return (jnp.sum(((lamModel - lamDataObs) / lamErr)**2)
            +
            jnp.sum(((fluxModel - fluxDataObs) / fluxErr)**2))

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
        parameters = jnp.asarray(parameters)
        lp = self.lnprior1(parameters)
        valid = jnp.isfinite(lp)
        mid = jnp.asarray([
            0.5 * (self.bounds[k][0] + self.bounds[k][1])
            for k in self.labels
        ])
        safe_parameters = jnp.where(valid, parameters, mid)
        ll = self.log_likelihood(
            safe_parameters, data, err
        )
        # Value-level guard against a stray NaN/inf from the model
        ll = jnp.where(jnp.isfinite(ll), ll, -jnp.inf)
        return jnp.where(valid, lp + ll, -jnp.inf)

    # --------------------------------------------------
    # NumPyro likelihood - never really used
    # --------------------------------------------------

    def log_lik_numpyro(self, params, data, err):
        lamDataObs, fluxDataObs = data
        lamErr, fluxErr = err
        lamModel, fluxModel = self.observables(
            self.coords, params
        )
        loglik_lam = jnp.sum(numpyro.distributions.Normal(
            lamModel.flatten(),
                jnp.asarray(lamErr).flatten()
            ).log_prob(
                jnp.asarray(lamDataObs).flatten()
            ))
        loglik_flux = jnp.sum(
            numpyro.distributions.Normal(
                fluxModel.flatten(),
                jnp.asarray(fluxErr).flatten()
            ).log_prob(
                jnp.asarray(fluxDataObs).flatten()
            )
        )
        return loglik_lam + loglik_flux

    # --------------------------------------------------
    # Plot integration nodes and density profile
    # --------------------------------------------------

    def plot_integration(self, coords, params, ax=None, log_scale=False):
        xp, yp = coords
        xp = jnp.asarray(xp)
        yp = jnp.asarray(yp)
        if xp.ndim != 0 or yp.ndim != 0:
            raise ValueError(
                "plot_integration expects one pixel: "
                "coords=(scalar_xp, scalar_yp)."
            )
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 4.5))
        i = params[0]
        Rd = params[3]
        lo, hi = self.integration_limits((xp, yp), params)
        z_nodes = self.integration_grid((xp, yp), params)
        def density(zp):
            x = (xp * jnp.cos(i)+ zp * jnp.sin(i))
            z = (-xp * jnp.sin(i)+ zp * jnp.cos(i))
            y = jnp.zeros_like(zp) + yp
            return self.sigma((x, y, z), params)
        z_fine = jnp.linspace(lo, hi, 2000)
        rho_fine = density(z_fine)
        rho_nodes = density(z_nodes)
        ax.plot(
            np.asarray(z_fine),
            np.asarray(rho_fine),
            "k-",
            lw=1.5,
            label="Density profile"
        )
        ax.scatter(
            np.asarray(z_nodes),
            np.asarray(rho_nodes),
            s=13,
            color="blue",
            label=f"{len(np.asarray(z_nodes))} nodes"
        )
        s = jnp.sin(i)
        c = jnp.cos(i)
        safe_s = jnp.maximum(
            jnp.abs(s), _INC_EDGE
        )
        safe_c = jnp.maximum(
            jnp.abs(c), _INC_EDGE
        )
        z_mid = float(xp * s / safe_c)
        z_rad = float(-xp * c / safe_s)
        ax.axvline(
            z_mid,
            color="grey",
            ls=":",
            label="Midplane crossing"
        )
        ax.axvline(
            z_rad,
            color="tab:blue",
            ls=":",
            label="Radial closest approach"
        )
        ax.set_xlim(float(lo), float(hi))
        if log_scale:
            ax.set_yscale("log")
            positive = np.asarray(rho_fine)
            positive = positive[positive > 0]
            if positive.size:
                ax.set_ylim(
                    max(
                        np.max(positive) * 1e-12,
                        np.min(positive)
                    ),
                    np.max(positive) * 1.5
                )
        ax.set_xlabel("Line-of-sight position z'")
        ax.set_ylabel("Density")
        ax.set_title(
            f"Inclination={float(i):.3f}, "
            f"(x',y')=({float(xp):.2f},"
            f"{float(yp):.2f}), Rd={float(Rd):.2f}"
        )
        ax.legend(fontsize=8)
        return ax