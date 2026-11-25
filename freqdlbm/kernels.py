"""Numba kernels: one frequency-domain stream-and-collide step.

``h`` holds the complex population amplitudes (deviation from rest). The
collision is the two-relaxation-time (TRT) operator with the frequency-domain
term ``-i om h``; ``coeff = (tau_inv, tau_inv_asym, pop, pop_asym)`` from
:func:`freqdlbm.lattice.trt_coefficients`.
"""

import numpy as np
from numba import njit

from .links import BOTTOM, BULK, SURFACE, SURFACE_GAP, TOP


@njit(cache=True)
def relax(hl, cx, cy, cz, w, opposite, pair_heads, tau, tau_asym, pop, pop_asym):
    """TRT collision of the populations ``hl`` of one node (in place)."""
    density = np.sum(hl)
    ux = np.sum(hl * cx)
    uy = np.sum(hl * cy)
    uz = np.sum(hl * cz)
    heq = w * (density + 3.0 * (cx * ux + cy * uy + cz * uz))
    for head in pair_heads:
        tail = opposite[head]
        h_sym = (hl[head] + hl[tail]) / 2.0
        h_asym = (hl[head] - hl[tail]) / 2.0
        heq_sym = (heq[head] + heq[tail]) / 2.0
        heq_asym = (heq[head] - heq[tail]) / 2.0
        col_sym = pop * h_sym + tau * heq_sym
        col_asym = pop_asym * h_asym + tau_asym * heq_asym
        hl[head] = col_sym + col_asym
        hl[tail] = col_sym - col_asym
    return hl


@njit(cache=True)
def _wall(h_bar, h_i, h_ahead_bar, q, w_bar, c_dot_u, code):
    """Population leaving a moving wall (interpolated bounce-back, Bouzidi type).

    ``h_ahead_bar`` (node r + c_i) is only used for SURFACE links with q <= 1/2.
    """
    if code == SURFACE:
        if q <= 0.5:
            value = (2.0 * q) * h_bar + (1.0 - 2.0 * q) * h_ahead_bar
            value -= 3.0 * 2.0 * w_bar * c_dot_u
        else:
            value = 1.0 / (2.0 * q) * h_bar + (1.0 - 1.0 / (2.0 * q)) * h_i
            value -= 3.0 / q * w_bar * c_dot_u
        return value
    return h_bar - 6 * w_bar * c_dot_u


@njit(cache=True)
def step_3d(h, codes, link_id, q, wall_u, top_u, cx, cy, cz, w, opposite, pair_heads,
            tau, tau_asym, pop, pop_asym):
    """One D3Q19 step with QCM bottom, Fourier top and moving rigid solids.

    ``wall_u`` is the solid velocity (ux, uy, uz); ``top_u`` the top-boundary
    velocity field (3, nx, nz). Returns the new populations, the x-momentum
    exchanged with the QCM per column and the momentum exchanged on every
    solid link (force on the liquid, per component).
    """
    nx, ny, nz, nd = h.shape
    n_links = len(q)
    h_str = np.zeros_like(h)
    wall_force = np.zeros((nx, nz), dtype=np.complex128)
    fx = np.zeros(n_links, dtype=np.complex128)
    fy = np.zeros(n_links, dtype=np.complex128)
    fz = np.zeros(n_links, dtype=np.complex128)
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                for i in range(nd):
                    code = codes[x, y, z, i]
                    if code == 0:
                        continue
                    bar = opposite[i]
                    if code == BULK:
                        h_str[x, y, z, i] = h[(nx + x - cx[i]) % nx, y - cy[i], (nz + z - cz[i]) % nz, i]
                    elif code == BOTTOM:
                        h_str[x, y, z, i] = h[x, y, z, bar] - 6 * w[bar] * cx[bar]
                        wall_force[x, z] += (h_str[x, y, z, i] + h[x, y, z, bar]) * cx[i]
                    elif code == TOP:
                        h_str[x, y, z, i] = (h[x, y, z, bar]
                                             - 6 * w[bar] * cx[bar] * top_u[0, x, z]
                                             - 6 * w[bar] * cy[bar] * top_u[1, x, z]
                                             - 6 * w[bar] * cz[bar] * top_u[2, x, z])
                    else:
                        link = link_id[x, y, z, i]
                        c_dot_u = cx[bar] * wall_u[0] + cy[bar] * wall_u[1] + cz[bar] * wall_u[2]
                        ahead = 0j
                        if code == SURFACE and q[link] <= 0.5:
                            ahead = h[(nx + x + cx[i]) % nx, y + cy[i], (nz + z + cz[i]) % nz, bar]
                        h_str[x, y, z, i] = _wall(h[x, y, z, bar], h[x, y, z, i], ahead,
                                                  q[link], w[bar], c_dot_u, code)
                        momentum = h_str[x, y, z, i] + h[x, y, z, bar]
                        fx[link] = momentum * cx[i]
                        fy[link] = momentum * cy[i]
                        fz[link] = momentum * cz[i]
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                if codes[x, y, z, 0] != 0:
                    h[x, y, z] = relax(h_str[x, y, z], cx, cy, cz, w, opposite, pair_heads,
                                       tau, tau_asym, pop, pop_asym)
    return h, wall_force, fx, fy, fz


@njit(cache=True)
def step_2d_periodic(h, codes, link_id, q, wall_u, cx, cy, w, opposite, pair_heads,
                     tau, tau_asym, pop, pop_asym):
    """One D2Q9 step on a doubly periodic lattice around a moving rigid solid."""
    nx, ny, nd = h.shape
    n_links = len(q)
    cz = np.zeros(nd, dtype=np.int64)
    h_str = np.zeros_like(h)
    fx = np.zeros(n_links, dtype=np.complex128)
    fy = np.zeros(n_links, dtype=np.complex128)
    for x in range(nx):
        for y in range(ny):
            for i in range(nd):
                code = codes[x, y, i]
                if code == 0:
                    continue
                bar = opposite[i]
                if code == BULK:
                    h_str[x, y, i] = h[(nx + x - cx[i]) % nx, (ny + y - cy[i]) % ny, i]
                else:
                    link = link_id[x, y, i]
                    c_dot_u = cx[bar] * wall_u[0] + cy[bar] * wall_u[1]
                    ahead = 0j
                    if code == SURFACE and q[link] <= 0.5:
                        ahead = h[(nx + x + cx[i]) % nx, (ny + y + cy[i]) % ny, bar]
                    h_str[x, y, i] = _wall(h[x, y, bar], h[x, y, i], ahead,
                                           q[link], w[bar], c_dot_u, code)
                    momentum = h_str[x, y, i] + h[x, y, bar]
                    fx[link] = momentum * cx[i]
                    fy[link] = momentum * cy[i]
    for x in range(nx):
        for y in range(ny):
            if codes[x, y, 0] != 0:
                h[x, y] = relax(h_str[x, y], cx, cy, cz, w, opposite, pair_heads,
                                tau, tau_asym, pop, pop_asym)
    return h, fx, fy


@njit(cache=True)
def step_reference(h, z_bulk, cx, cy, cz, w, opposite, pair_heads, ups, downs,
                   tau, tau_asym, pop, pop_asym):
    """One step of the laterally uniform liquid column (QCM below, impedance top).

    Returns the new populations and the x-momentum exchanged with the QCM.
    """
    ny, nd = h.shape
    top_u = 2 * (h[-1, 7] - h[-1, 14]) / (z_bulk + 1.0 / 3.0)
    h_str = np.zeros((ny, nd), dtype=np.complex128)
    wall_force = np.complex128(0)
    for y in range(1, ny - 1):
        for i in range(nd):
            h_str[y, i] = h[y - cy[i], i]
    for i in range(nd):
        if cy[i] != 1:   # arriving from above at the bottom layer
            h_str[0, i] = h[0 - cy[i], i]
        if cy[i] != -1:  # arriving from below at the top layer
            h_str[ny - 1, i] = h[ny - 1 - cy[i], i]
    for i in ups:
        bar = opposite[i]
        h_str[0, i] = h[0, bar] - 6 * w[bar] * cx[bar]
        wall_force += (h_str[0, i] + h[0, bar]) * cx[i]
    for i in downs:
        bar = opposite[i]
        h_str[ny - 1, i] = h[ny - 1, bar] - 6 * w[bar] * cx[bar] * top_u
    for y in range(ny):
        h[y] = relax(h_str[y], cx, cy, cz, w, opposite, pair_heads, tau, tau_asym, pop, pop_asym)
    return h, wall_force
