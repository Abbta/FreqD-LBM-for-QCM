"""Fourier top boundary: the liquid above the box is treated as semi-infinite.

For every lateral wave vector the populations arriving at the top layer fix a
stress amplitude; a 3x3 response matrix of the semi-infinite liquid converts
it to the top velocity.
"""

import numpy as np


def response_matrices(nx, nz, nu, om):
    """Response matrices indexed ``[jx, jz]`` with negative modes wrapped (numpy style).

    Note: the wave vectors here use ``2 pi j / (n - 1)`` whereas the transform of
    the top stresses uses ``2 pi j / n``; this reproduces the original solver.
    """
    jqmax = int(nx / 2)
    matrices = np.zeros((2 * jqmax + 1, 2 * jqmax + 1, 3, 3), dtype=np.complex128)
    z_liq = (1j * om * nu) ** 0.5  # rho = 1
    k0 = (1j * om / nu) ** 0.5
    for jx in range(-jqmax, jqmax + 1):
        for jz in range(-jqmax, jqmax + 1):
            qx = 2.0 * np.pi * jx / (nx - 1)
            qz = 2.0 * np.pi * jz / (nz - 1)
            phi = np.arctan2(qz, qx)
            q = qx * np.cos(phi) + qz * np.sin(phi)
            xi = (q**2 + k0**2) ** 0.5 / k0
            rotation = np.array([[np.cos(phi), 0, np.sin(phi)],
                                 [0, 1, 0],
                                 [-np.sin(phi), 0, np.cos(phi)]])
            sq = np.sign(q)
            fq = np.zeros((3, 3), dtype=np.complex128)
            if jx == 0 and jz == 0:
                fq[0, 0] = 1.0 / (z_liq + 1.0 / 3.0)
                fq[2, 2] = 1.0 / (z_liq + 1.0 / 3.0)
            else:
                e = (((q**2 - 2 * k0 * q * sq * xi + k0**2 * xi**2) * z_liq**2)
                     / ((q - k0 * sq * xi) * (-q + k0 * sq * xi))
                     + (1 - (k0**2 * xi * z_liq) / (q**2 - k0 * q * sq * xi))
                     * (1.0 / 3 + (sq * (-q**2 + k0**2 * xi**2) * z_liq) / (k0 * (-q + k0 * sq * xi))))
                fq[0, 0] = 1.0 / e * (1 - (k0**2 * xi * z_liq) / (q**2 - k0 * q * sq * xi))
                fq[0, 1] = (1.0 / e * 1j * (q**2 - 2 * k0 * q * sq * xi + k0**2 * xi**2) * z_liq
                            / (k0 * (-q + k0 * sq * xi)))
                fq[1, 0] = 1.0 / e * (1j * k0 * z_liq) / (q - k0 * sq * xi)
                fq[1, 1] = 1.0 / e * (1.0 / 3.0 + (sq * (-q**2 + k0**2 * xi**2) * z_liq)
                                      / (k0 * (-q + k0 * sq * xi)))
                fq[2, 2] = 1.0 / (1.0 / 3.0 + xi * z_liq)
            matrices[jx, jz] = np.dot(np.linalg.inv(rotation), np.dot(fq, rotation))
    return matrices


class FourierTop:
    """Top-layer velocity ``(3, nx, nz)`` from the top-layer populations (D3Q19)."""

    def __init__(self, nx, nz, nu, om):
        if nx != nz:
            raise ValueError("The Fourier top boundary requires nx == nz")
        self.matrices = response_matrices(nx, nz, nu, om)
        jqmax = int(nx / 2)
        modes = np.arange(-jqmax, jqmax + 1)
        self.nx, self.nz = nx, nz
        # For even n both +n/2 and -n/2 are summed (the original solver's mode set).
        self.kx = np.repeat(modes % nx, len(modes))
        self.kz = np.tile(modes % nz, len(modes))
        wrapped = modes % len(modes)
        self.mode_matrices = self.matrices[wrapped[:, None], wrapped[None, :]].reshape(-1, 3, 3)

    def __call__(self, h):
        top = h[:, -1, :, :]
        stress = 2 * np.stack((
            top[..., 7] - top[..., 14],
            top[..., 7] + top[..., 14] + top[..., 11] + top[..., 17] + top[..., 3],
            top[..., 11] - top[..., 17],
        ))
        modes = np.fft.fft2(stress, axes=(1, 2)) / (self.nx * self.nz)
        velocity_modes = np.einsum("mij,jm->im", self.mode_matrices, modes[:, self.kx, self.kz])
        spectrum = np.zeros((3, self.nx, self.nz), dtype=np.complex128)
        np.add.at(spectrum, (slice(None), self.kx, self.kz), velocity_modes)
        return np.fft.ifft2(spectrum, axes=(1, 2)) * (self.nx * self.nz)
