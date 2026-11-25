"""Liquid-only reference: the planar QCM in contact with the same liquid column.

The reference load is subtracted from the loaded response. It is obtained
either by ring-in of a single D3Q19 column (``ReferenceMethod="ring_in"``) or,
with ``"direct"``, by solving the stationary update of that column exactly.
The laterally uniform, x-polarized flow is an invariant subspace of three
x-momentum groups (``c_y = -1, 0, +1``), which keeps the linear system small.
"""

import numpy as np
from scipy.sparse import coo_matrix, eye, kron
from scipy.sparse.linalg import spsolve

from . import kernels
from .lattice import D3Q19, reference_trt_coefficients

# Directions entering the first layer from the QCM (c_y = +1) and the top layer
# from above (c_y = -1); the order fixes the summation order of the wall force.
UPS = np.array([3, 7, 14, 11, 17], dtype=np.int64)
DOWNS = np.array([4, 8, 13, 12, 18], dtype=np.int64)


class ColumnStepper:
    """Ring-in step of the liquid column; ``step()`` returns the QCM wall force."""

    def __init__(self, ny, liq):
        self.h = np.zeros((ny, D3Q19.nd), dtype=np.complex128)
        self.z_bulk = liq.z_bulk
        self.coefficients = reference_trt_coefficients(liq)

    def step(self):
        s = D3Q19
        self.h, wall_force = kernels.step_reference(
            self.h, self.z_bulk, s.cx, s.cy, s.cz, s.w, s.opposite, s.pair_heads,
            UPS, DOWNS, *self.coefficients)
        return wall_force


def _shear_basis():
    pack = np.zeros((D3Q19.nd, 3), dtype=np.complex128)
    unpack = np.zeros((3, D3Q19.nd), dtype=np.complex128)
    cx, cy, w = D3Q19.cx, D3Q19.cy, D3Q19.w
    for group, y_velocity in enumerate((-1, 0, 1)):
        mask = cy == y_velocity
        pack[mask, group] = w[mask] * cx[mask] / np.sum(w[mask] * cx[mask] ** 2)
        unpack[group, mask] = cx[mask]
    return pack, unpack


def solve_direct(ny, liq):
    """Stationary QCM wall force of the liquid column and the solve residual."""
    if ny < 2:
        raise ValueError("Direct reference needs at least two y nodes")
    s = D3Q19
    pack, unpack = _shear_basis()
    coefficients = reference_trt_coefficients(liq)
    collision_full = np.column_stack([
        kernels.relax(pack[:, j].copy(), s.cx, s.cy, s.cz, s.w, s.opposite, s.pair_heads,
                      *coefficients)
        for j in range(3)
    ])
    collision = unpack @ collision_full
    if not np.allclose(collision_full, pack @ collision, atol=1e-12, rtol=0):
        raise RuntimeError("Reference collision left the uniform shear subspace")

    # Streaming of the groups m_-, m_0, m_+ per layer. QCM: m_+(0) = 1/3 - m_-(0).
    # Top: m_-(ny-1) = (1 - 3Z)/(1 + 3Z) m_+(ny-1) for the liquid impedance Z.
    if abs(1 + 3 * liq.z_bulk) < 1e-14:
        raise ValueError("Singular reference top impedance")
    reflection = (1 - 3 * liq.z_bulk) / (1 + 3 * liq.z_bulk)
    rows, columns, values = [], [], []
    for y in range(ny):
        terms = (
            (3 * (y + 1), 1) if y < ny - 1 else (3 * y + 2, reflection),
            (3 * y + 1, 1),
            (3 * (y - 1) + 2, 1) if y > 0 else (3 * y, -1),
        )
        for group, (column, value) in enumerate(terms):
            rows.append(3 * y + group)
            columns.append(column)
            values.append(value)
    streaming = coo_matrix((values, (rows, columns)), shape=(3 * ny, 3 * ny),
                           dtype=np.complex128).tocsr()
    drive = np.zeros(3 * ny, dtype=np.complex128)
    drive[2] = 1 / 3
    block = kron(eye(ny, format="csr"), collision, format="csr")
    update, drive = block @ streaming, block @ drive
    solution = spsolve(eye(3 * ny, format="csr") - update, drive)
    residual = float(np.max(np.abs(update @ solution + drive - solution)))
    if not np.all(np.isfinite(solution)) or not np.isfinite(residual) or residual > 1e-9:
        raise RuntimeError(f"Direct reference solve failed: residual={residual}")
    return 1 / 3 - 2 * solution[0], residual
