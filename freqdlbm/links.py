"""Classification of lattice links for streaming and boundary conditions.

For every liquid node and direction ``i`` the population arriving along ``c_i``
comes from node ``r - c_i``. Its code selects the update in the kernels:

    0  no update (solid node)
    1  bulk streaming from ``r - c_i``
    2  bounce-back from the QCM surface below the first layer (3D only)
    3  Fourier (semi-infinite liquid) top boundary (3D only)
    4  interpolated bounce-back from a moving solid; node ``r + c_i`` is liquid
    5  simple bounce-back from a moving solid; ``r + c_i`` is solid or outside
"""

from dataclasses import dataclass

import numpy as np

BULK, BOTTOM, TOP, SURFACE, SURFACE_GAP = 1, 2, 3, 4, 5


@dataclass
class Links:
    codes: np.ndarray       # int8, shape (*lattice, nd)
    link_id: np.ndarray     # int32, shape (*lattice, nd); index into the link arrays
    q: np.ndarray           # wall distance along each solid link, fraction of a lattice step
    position: tuple         # integer node coordinates of each link's liquid node
    direction: np.ndarray   # direction index of each link

    @property
    def count(self):
        return len(self.q)


def build_3d(geometry, stencil):
    """Codes and wall links of a 3D lattice: periodic x, z; QCM below y=0; Fourier top."""
    solid = geometry.solid
    nx, ny, nz = solid.shape
    if solid[:, -1, :].any():
        raise ValueError("The top lattice layer must be liquid")
    y = np.arange(ny)[None, :, None]
    codes = np.zeros((nx, ny, nz, stencil.nd), dtype=np.int8)
    for i in range(stencil.nd):
        shift = (int(stencil.cx[i]), int(stencil.cy[i]), int(stencil.cz[i]))
        y_from = y - shift[1]
        # np.roll wraps y as well; wrapped rows are overridden by BOTTOM/TOP or,
        # for y + c_y = -1, reproduce the original solver's negative indexing.
        solid_from = np.roll(solid, shift, axis=(0, 1, 2))
        solid_ahead = np.roll(solid, tuple(-s for s in shift), axis=(0, 1, 2))
        surface = np.where((y + shift[1] > ny - 1) | solid_ahead, SURFACE_GAP, SURFACE)
        codes[..., i] = np.select(
            [solid, y_from < 0, y_from > ny - 1, ~solid_from],
            [0, BOTTOM, TOP, BULK],
            surface,
        )
    # Link ids follow C order over (x, y, z, i), as in the original nested loops.
    positions = np.flatnonzero((codes == SURFACE) | (codes == SURFACE_GAP))
    x, yy, z, direction = np.unravel_index(positions, codes.shape)
    link_id = np.zeros(codes.shape, dtype=np.int32)
    link_id.flat[positions] = np.arange(len(positions), dtype=np.int32)
    cx, cy, cz = stencil.cx[direction], stencil.cy[direction], stencil.cz[direction]
    q = geometry.link_fractions(x, yy, z, cx, cy, cz)
    return Links(codes, link_id, q, (x, yy, z), direction)


def build_2d(geometry, stencil):
    """Codes and wall links of a doubly periodic D2Q9 lattice."""
    fluid = ~geometry.solid
    nx, ny = fluid.shape
    codes = np.zeros((nx, ny, stencil.nd), dtype=np.int8)
    link_id = np.zeros((nx, ny, stencil.nd), dtype=np.int32)
    xs, ys, directions = [], [], []
    offset = 0
    for i in range(stencil.nd):
        shift = (int(stencil.cx[i]), int(stencil.cy[i]))
        fluid_from = np.roll(fluid, shift, axis=(0, 1))
        fluid_ahead = np.roll(fluid, (-shift[0], -shift[1]), axis=(0, 1))
        codes[..., i] = np.where(
            fluid, np.where(fluid_from, BULK, np.where(fluid_ahead, SURFACE, SURFACE_GAP)), 0)
        # Link ids are ordered by direction, then node (original 2D ordering).
        positions = np.flatnonzero(fluid & ~fluid_from)
        link_id[..., i].flat[positions] = np.arange(offset, offset + len(positions))
        offset += len(positions)
        x, y = np.unravel_index(positions, (nx, ny))
        xs.append(x)
        ys.append(y)
        directions.append(np.full(len(positions), i))
    x, y, direction = (np.concatenate(v) for v in (xs, ys, directions))
    cx, cy = stencil.cx[direction], stencil.cy[direction]
    q = geometry.link_fractions(x, y, None, cx, cy, None)
    return Links(codes, link_id, q, (x, y), direction)
