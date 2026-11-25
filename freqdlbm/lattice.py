"""Lattice stencils, liquid relaxation parameters and SI conversion.

Lattice units: node spacing, time step and liquid density are one. The
oscillation frequency in lattice units is ``om = 2 nu / delta**2`` with the
Newtonian lattice viscosity ``nu = 1/6`` and ``delta`` the penetration depth in
nodes. All fields are complex amplitudes with time dependence ``exp(+i om t)``.
"""

from dataclasses import dataclass

import numpy as np

LAMBDA_TRT = 0.25  # TRT magic parameter used for every production run
NU_LATTICE = 1.0 / 6.0


@dataclass(frozen=True)
class Stencil:
    """Discrete velocities ``c``, weights ``w`` and opposite directions ``opposite``."""

    cx: np.ndarray
    cy: np.ndarray
    cz: np.ndarray
    w: np.ndarray
    opposite: np.ndarray
    # One direction of every (i, opposite) pair, used by the TRT collision.
    pair_heads: np.ndarray

    @property
    def nd(self):
        return len(self.w)


D2Q9 = Stencil(
    cx=np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64),
    cy=np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64),
    cz=np.zeros(9, dtype=np.int64),
    w=np.array([4/9] + [1/9] * 4 + [1/36] * 4, dtype=np.float64),
    opposite=np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64),
    pair_heads=np.array([0, 1, 2, 5, 6], dtype=np.int64),
)

D3Q19 = Stencil(
    cx=np.array([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0], dtype=np.int64),
    cy=np.array([0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1], dtype=np.int64),
    cz=np.array([0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1], dtype=np.int64),
    w=np.array([1/3] + [1/18] * 6 + [1/36] * 12, dtype=np.float64),
    opposite=np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17],
                      dtype=np.int64),
    pair_heads=np.array([0, 1, 3, 5, 7, 9, 11, 13, 15, 17], dtype=np.int64),
)


@dataclass(frozen=True)
class Liquid:
    """Liquid parameters in lattice units for one overtone."""

    om: float                # angular frequency
    tau_inv: complex         # inverse relaxation time of the symmetric moments
    z_bulk: complex          # liquid shear-wave impedance

    @property
    def nu(self):
        return (1.0 / self.tau_inv - 0.5) / 3.0


def liquid(config):
    """Return the liquid parameters for ``config`` (Newtonian when tandelBulk -> inf)."""
    delta = config["delta0_nm"] / config["Dx_nm"] / config["n"] ** 0.5
    om = 2.0 * NU_LATTICE / delta**2
    cos = 1.0 / (1.0 + config["tandelBulk"] ** 2) ** 0.5
    sin = cos * config["tandelBulk"]
    eta = (-1j * cos + sin) * (1.0 / 6.0)
    return Liquid(om=om, tau_inv=1.0 / (3.0 * eta + 0.5), z_bulk=(1j * om * eta) ** 0.5)


def trt_coefficients(liq):
    """TRT collision coefficients of the loaded simulation.

    Returned as (tau_inv, tau_inv_asym, pop_coeff, pop_coeff_asym); the collision is
    ``h' = pop_coeff*h + tau_inv*h_eq`` separately for symmetric/antisymmetric parts.
    The ``5/2 om**2`` term is the empirical second-order correction of the
    FreqD-LBM article, applied here to the population coefficient.
    """
    tau_inv = complex(liq.tau_inv)
    tau_inv_asym = (4.0 - 2.0 * tau_inv) / (2.0 - tau_inv + 4 * LAMBDA_TRT * tau_inv)
    second_order = 5.0 / 2.0 * liq.om**2
    return (
        tau_inv,
        tau_inv_asym,
        1 - tau_inv - 1j * liq.om + second_order,
        1 - tau_inv_asym - 1j * liq.om + second_order,
    )


def reference_trt_coefficients(liq, second_order_coefficient=2.5):
    """TRT coefficients of the liquid-only reference (see REFERENCE_EQUATION_AUDIT.md).

    Unlike :func:`trt_coefficients`, the second-order term multiplies the
    equilibrium populations here, as in Johannsmann et al. Eq. 75 and Sec. 6.2.
    """
    tau_inv = liq.tau_inv
    tau_inv_asym = (4.0 - 2.0 * tau_inv) / (2.0 - tau_inv + 4 * LAMBDA_TRT * tau_inv)
    second_order = float(second_order_coefficient) * liq.om**2
    return (
        tau_inv + second_order,
        tau_inv_asym + second_order,
        1.0 - tau_inv - 1j * liq.om,
        1.0 - tau_inv_asym - 1j * liq.om,
    )


def frequency_shift(config, om, stress_lbm):
    """Convert an area-averaged x-stress on the QCM (lattice units) to Delta f_c / n in Hz.

    Returns the complex frequency shift ``Delta f + i Delta Gamma`` per overtone order
    from the small-load approximation ``Delta f_c / n = i f0 Z_load / (pi Z_q n)``.
    """
    dx_si = 1e-9 * config["Dx_nm"]
    mass_si = 1e-24 * config["Dx_nm"] ** 3
    dt_si = om / (2.0 * np.pi * config["n"] * config["f0_SI"])
    stress_si = stress_lbm * mass_si / (dx_si * dt_si**2)
    z_load_si = stress_si / (dx_si / dt_si)
    return config["f0_SI"] * 1j / (np.pi * config["Zq_SI"]) * z_load_si / config["n"]
