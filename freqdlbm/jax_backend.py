"""Optional JAX implementation of the stream-and-collide steps in ``kernels.py``.

Double precision is enabled; ``device`` is ``"auto"``, ``"cpu"`` or ``"gpu"``
(CUDA). The solver fails rather than silently falling back to another device.
"""

import os

import numpy as np

from .links import BOTTOM, BULK, SURFACE, SURFACE_GAP, TOP


def _runtime(device, preallocate):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true" if preallocate else "false")
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as error:
        raise RuntimeError("ComputeBackend='jax' requires the optional JAX dependency") from error
    jax.config.update("jax_enable_x64", True)
    # The generic "gpu" alias may initialize ROCm as well; Pelle has NVIDIA GPUs.
    platform = "cuda" if device == "gpu" else device
    devices = jax.devices() if platform == "auto" else jax.devices(platform)
    if not devices:
        raise RuntimeError(f"No JAX {device!r} device is available")
    return jax, jnp, devices[0]


class JaxStepper:
    """Jitted step for a 3D (QCM + Fourier top) or 2D (doubly periodic) lattice.

    ``step(h, top_u)`` returns ``(h, wall_force, fx, fy, fz)`` in 3D and
    ``(h, fx, fy)`` in 2D, matching the Numba kernels.
    """

    def __init__(self, stencil, links, coefficients, wall_u, top_matrices=None,
                 device="auto", preallocate=False):
        jax, jnp, self.device = _runtime(device, preallocate)
        self.jax, self.jnp = jax, jnp
        self.three_d = links.codes.ndim == 4
        self.c = [tuple(int(v) for v in comp) for comp in (stencil.cx, stencil.cy, stencil.cz)]
        self.opposite = tuple(int(v) for v in stencil.opposite)
        self.nd = stencil.nd
        self.shape = links.codes.shape[:-1]
        self.n_links = links.count
        if self.n_links == 0 and np.isin(links.codes, (SURFACE, SURFACE_GAP)).any():
            raise ValueError("Solid boundary nodes require link data")
        put = lambda value: jax.device_put(np.asarray(value), self.device)
        self.w = put(np.asarray(stencil.w, dtype=np.float64))
        self.codes = put(links.codes)
        self.link_id = put(links.link_id)
        self.q = put(np.asarray(links.q, dtype=np.float64))
        self.coefficients = tuple(complex(c) for c in coefficients)
        self.wall_u = tuple(complex(u) for u in wall_u)
        self.link_positions, self.link_ids = [], []
        codes_np = np.asarray(links.codes)
        for i in range(self.nd):
            positions = np.flatnonzero(np.isin(codes_np[..., i], (SURFACE, SURFACE_GAP)))
            self.link_positions.append(put(positions.astype(np.int32)))
            self.link_ids.append(put(links.link_id[..., i].reshape(-1)[positions]))
        if self.three_d:
            nx, _, nz = self.shape
            jqmax = nx // 2
            modes = np.arange(-jqmax, jqmax + 1)
            qx, qz = 2.0 * np.pi * modes / nx, 2.0 * np.pi * modes / nz
            self.forward_x = put(np.exp(-1j * np.outer(qx, np.arange(nx))) / nx)
            self.forward_z = put(np.exp(-1j * np.outer(qz, np.arange(nz))) / nz)
            self.inverse_x = put(np.exp(1j * np.outer(qx, np.arange(nx))))
            self.inverse_z = put(np.exp(1j * np.outer(qz, np.arange(nz))))
            wrapped = modes % np.asarray(top_matrices).shape[0]
            self.top_matrices = put(np.asarray(top_matrices)[wrapped[:, None], wrapped[None, :]])
        self._step = jax.jit(self._build_step(), donate_argnums=(0,))
        self._batches = {}
        self._velocity = jax.jit(lambda h: jnp.einsum(
            "...i,ic->...c", h, jnp.asarray(np.stack(self.c, axis=1), dtype=jnp.float64)))
        self._fields = jax.jit(lambda h: (jnp.sum(h, axis=-1), self._velocity(h)))

    @property
    def platform(self):
        return self.device.platform

    @property
    def device_description(self):
        return getattr(self.device, "device_kind", str(self.device))

    def to_device(self, h):
        return self.jax.device_put(h, self.device)

    def velocity(self, h):
        """Velocity moments ``(..., 3)`` reduced on the device, returned on the host."""
        return np.asarray(self.jax.device_get(self._velocity(h)))

    def fields(self, h, selection=None):
        """Reduce density and velocity on-device; transfer only the requested region."""
        if selection is not None:
            h = h[selection]
        density, velocity = self.jax.device_get(self._fields(h))
        return np.asarray(density), np.asarray(velocity)

    def _top_velocity(self, h):
        jnp = self.jnp
        top = h[:, -1, :, :]
        stresses = jnp.stack((
            2.0 * (top[..., 7] - top[..., 14]),
            2.0 * (top[..., 7] + top[..., 14] + top[..., 11] + top[..., 17] + top[..., 3]),
            2.0 * (top[..., 11] - top[..., 17]),
        ), axis=-1)
        stress_modes = jnp.einsum("ax,xzc,bz->abc", self.forward_x, stresses, self.forward_z)
        velocity_modes = jnp.einsum("abij,abj->abi", self.top_matrices, stress_modes)
        return jnp.einsum("ax,abi,bz->xzi", self.inverse_x, velocity_modes, self.inverse_z)

    def _build_step(self):
        jnp = self.jnp
        w, codes, link_id, q = self.w, self.codes, self.link_id, self.q
        cx, cy, cz = self.c
        axes = (0, 1, 2) if self.three_d else (0, 1)
        opposite = jnp.asarray(self.opposite)
        tau, tau_asym, pop, pop_asym = self.coefficients
        ux, uy, uz = self.wall_u

        def step(h):
            if self.three_d:
                top_u = self._top_velocity(h)
                wall_forces = []
            streamed = []
            fx = jnp.zeros(self.n_links, dtype=jnp.complex128)
            fy = jnp.zeros(self.n_links, dtype=jnp.complex128)
            fz = jnp.zeros(self.n_links, dtype=jnp.complex128)
            for i in range(self.nd):
                shift = (cx[i], cy[i], cz[i])[:len(axes)]
                bar = self.opposite[i]
                code = codes[..., i]
                h_bar = h[..., bar]
                value = jnp.where(code == BULK, jnp.roll(h[..., i], shift, axis=axes), 0.0j)
                if self.three_d:
                    bottom = h_bar - 6.0 * w[bar] * cx[bar]
                    top = (h_bar
                           - 6.0 * w[bar] * cx[bar] * top_u[:, None, :, 0]
                           - 6.0 * w[bar] * cy[bar] * top_u[:, None, :, 1]
                           - 6.0 * w[bar] * cz[bar] * top_u[:, None, :, 2])
                    value = jnp.where(code == BOTTOM, bottom, value)
                    value = jnp.where(code == TOP, top, value)
                if self.n_links:
                    qi = q[link_id[..., i]]
                    c_dot_u = cx[bar] * ux + cy[bar] * uy + (cz[bar] * uz if self.three_d else 0)
                    h_ahead = jnp.roll(h_bar, tuple(-s for s in shift), axis=axes)
                    far = jnp.where(
                        qi <= 0.5,
                        2.0 * qi * h_bar + (1.0 - 2.0 * qi) * h_ahead - 6.0 * w[bar] * c_dot_u,
                        h_bar / (2.0 * qi) + (1.0 - 1.0 / (2.0 * qi)) * h[..., i]
                        - 3.0 / qi * w[bar] * c_dot_u,
                    )
                    value = jnp.where(code == SURFACE, far, value)
                    value = jnp.where(code == SURFACE_GAP, h_bar - 6.0 * w[bar] * c_dot_u, value)
                streamed.append(value)
                if self.three_d:
                    wall_forces.append(jnp.where(code == BOTTOM, (value + h_bar) * cx[i], 0.0j))
                if self.link_positions[i].size:
                    momentum = (value + h_bar).reshape(-1)[self.link_positions[i]]
                    ids = self.link_ids[i]
                    fx = fx.at[ids].set(momentum * cx[i])
                    fy = fy.at[ids].set(momentum * cy[i])
                    fz = fz.at[ids].set(momentum * cz[i])

            hs = jnp.stack(streamed, axis=-1)
            c = [jnp.asarray(comp) for comp in self.c]
            density = jnp.sum(hs, axis=-1)
            u = [jnp.einsum("...i,i->...", hs, comp) for comp in c]
            if self.three_d:
                c_dot = u[0][..., None] * c[0] + u[1][..., None] * c[1] + u[2][..., None] * c[2]
            else:
                c_dot = u[0][..., None] * c[0] + u[1][..., None] * c[1]
            heq = w * (density[..., None] + 3.0 * c_dot)
            hs_bar, heq_bar = hs[..., opposite], heq[..., opposite]
            relaxed = (pop * ((hs + hs_bar) / 2.0) + tau * ((heq + heq_bar) / 2.0)
                       + pop_asym * ((hs - hs_bar) / 2.0) + tau_asym * ((heq - heq_bar) / 2.0))
            h_next = jnp.where(codes[..., :1] != 0, relaxed, h)
            if self.three_d:
                wall_force = jnp.sum(jnp.stack(wall_forces, axis=-1), axis=(1, 3))
                return h_next, wall_force, fx, fy, fz
            return h_next, fx, fy

        return step

    def step(self, h):
        """Advance one step; forces are returned as host arrays, ``h`` stays on device."""
        h_next, *forces = self._step(h)
        return (h_next, *(np.asarray(f) for f in forces))

    def step_batch(self, h, count):
        """Advance ``count`` 2D steps on device; returns h and per-step link forces."""
        if self.three_d:
            raise ValueError("Batched steps are implemented for Cylinder2D only")
        if count not in self._batches:
            jax, step = self.jax, self._build_step()

            def run(h):
                def advance(state, _):
                    state, fx, fy = step(state)
                    return state, (fx, fy)
                return jax.lax.scan(advance, h, None, length=count)

            self._batches[count] = jax.jit(run, donate_argnums=(0,))
        h_next, (fx, fy) = self._batches[count](h)
        return h_next, np.asarray(fx), np.asarray(fy)
