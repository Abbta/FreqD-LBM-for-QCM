"""Solid geometries on the lattice.

Lattice nodes sit at integer coordinates. In 3D, ``y`` is the height above the
QCM (node ``y=0`` is the first liquid layer next to the plate) and ``x, z`` are
periodic. In 2D (``Cylinder2D``) the lattice is ``(x, y)`` with the code's
``y`` being the physical ``z``; both directions are periodic.

Each geometry provides the solid mask and the fraction ``q`` along a lattice
link from a liquid node to the first solid crossing (for interpolated bounce-back).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_BISECTION_STEPS = 12


@dataclass
class Geometry:
    problem: str
    nx: int
    ny: int
    nz: int
    solid: np.ndarray                 # bool, shape (nx, ny, nz) or (nx, ny) in 2D
    info: dict = field(default_factory=dict)  # scalars recorded in the .cfg output

    @property
    def shape(self):
        return self.solid.shape

    def link_fractions(self, x, y, z, cx, cy, cz):
        """Wall distance q in (0, 1] for links from liquid node (x,y,z) towards -c."""
        raise NotImplementedError


def _lattice_count(length_nm, dx_nm, name):
    count = length_nm / dx_nm
    rounded = int(np.round(count))
    if not np.isclose(count, rounded):
        raise ValueError(f"{name} must be an integer multiple of Dx_nm")
    return rounded


def _bisect(inside, x, y, z, cx, cy, cz, nx, nz):
    """Locate the wall along each link by bisection of a vectorized inside-test.

    Starting at the liquid node and stepping towards ``-c``; returns the final
    midpoint after a fixed number of halvings, as in the original solver.
    """
    lower = np.zeros(len(x))
    upper = np.ones(len(x))
    for _ in range(_BISECTION_STEPS):
        q = (lower + upper) / 2.0
        xt = (nx + x + q * ((x - cx) - x)) % nx
        yt = y + q * ((y - cy) - y)
        zt = (nz + z + q * ((z - cz) - z)) % nz
        solid = inside(xt, yt, zt)
        upper = np.where(solid, q, upper)
        lower = np.where(solid, lower, q)
    return q


class CylinderQCM3D(Geometry):
    """Finite upright circular cylinder standing on the QCM, axis along y."""

    def __init__(self, config):
        dx_nm = float(config["Dx_nm"])
        nx = _lattice_count(float(config["CylBoxWidth_nm"]), dx_nm, "CylBoxWidth_nm")
        ny = _lattice_count(float(config["CylBoxHeight_nm"]), dx_nm, "CylBoxHeight_nm")
        self.radius = float(config["RCyl_nm"]) / dx_nm
        self.height = float(config["HCyl_nm"]) / dx_nm
        if 2.0 * self.radius >= nx:
            raise ValueError("Cylinder diameter must be smaller than the lateral period")
        if self.height >= ny - 1:
            raise ValueError("Cylinder top must leave at least one liquid node below the top")
        self.xc = self.zc = (nx - 1) / 2.0
        x = np.arange(nx, dtype=np.float64)[:, None]
        y = np.arange(ny, dtype=np.float64)[None, :, None]
        z = np.arange(nx, dtype=np.float64)[None, :]
        ddx = np.minimum(np.abs(x - self.xc), nx - np.abs(x - self.xc))
        ddz = np.minimum(np.abs(z - self.zc), nx - np.abs(z - self.zc))
        radial = (ddx**2 + ddz**2)[:, None, :] <= self.radius**2
        solid = radial & (0.0 <= y) & (y <= self.height)
        super().__init__("CylinderQCM3D", nx, ny, nx, solid, {
            "Width_nm": float(config["CylBoxWidth_nm"]), "Height_nm": float(config["CylBoxHeight_nm"]),
            "RCyl": self.radius, "HCyl": self.height,
            "CoverageTrue": np.pi * self.radius**2 / nx**2,
        })

    def inside(self, x, y, z):
        ddx = np.abs(x - self.xc)
        ddx = np.minimum(ddx, self.nx - ddx)
        ddz = np.abs(z - self.zc)
        ddz = np.minimum(ddz, self.nz - ddz)
        return (ddx**2 + ddz**2 <= self.radius**2) & (0.0 <= y) & (y <= self.height)

    def link_fractions(self, x, y, z, cx, cy, cz):
        return _bisect(self.inside, x, y, z, cx, cy, cz, self.nx, self.nz)


class SphereCapArray(Geometry):
    """Periodic union of spheres or spherical caps bonded to the QCM (``y >= 0``)."""

    def __init__(self, config):
        path = Path(config["GeometryFile"]).expanduser().resolve()
        geometry = json.loads(path.read_text(encoding="utf-8"))
        is_cap = geometry.get("schema") == "periodic-spherical-cap-array-v1"
        if not is_cap and geometry.get("schema") != "periodic-hemisphere-array-v1":
            raise ValueError("Unsupported periodic sphere/cap geometry schema")
        if geometry.get("units") != "nm":
            raise ValueError("Particle geometry units must be nm")
        width_x_nm, width_z_nm = map(float, geometry["box_xz_nm"])
        if not np.isclose(width_x_nm, width_z_nm):
            raise ValueError("The 3D periodic lattice requires a square x-z cell")
        if not np.isclose(float(config["CylBoxWidth_nm"]), width_x_nm):
            raise ValueError("CylBoxWidth_nm must match the geometry periodic width")
        dx_nm = float(config["Dx_nm"])
        nx = _lattice_count(width_x_nm, dx_nm, "Geometry width")
        nz = _lattice_count(width_z_nm, dx_nm, "Geometry width")
        ny = _lattice_count(float(config["CylBoxHeight_nm"]), dx_nm, "CylBoxHeight_nm")

        particles = geometry["particles"]
        if not particles:
            raise ValueError("GeometryFile contains no particles")
        radius_key, center_key = (
            ("sphere_radius_nm", "sphere_center_nm") if is_cap else ("radius_nm", "center_nm"))
        radii_nm = np.asarray([float(p[radius_key]) for p in particles])
        centres_nm = np.asarray([p[center_key] for p in particles], dtype=float)
        centre_y_nm = centres_nm[:, 1] if is_cap else np.zeros(len(particles))
        heights_nm = centre_y_nm + radii_nm
        if is_cap:
            footprint = np.asarray([p["footprint_radius_nm"] for p in particles], dtype=float)
            if (not np.all(np.isfinite(centres_nm)) or not np.all(np.isfinite(radii_nm))
                    or np.any(centre_y_nm > 0) or np.any(heights_nm <= 0)
                    or not np.allclose(footprint**2, radii_nm**2 - centre_y_nm**2)
                    or not np.allclose(heights_nm, [p["cap_height_nm"] for p in particles])):
                raise ValueError("Invalid spherical cap dimensions")
        if np.any(radii_nm <= 0):
            raise ValueError("GeometryFile contains non-positive radii")

        top_boundary_nm = (ny - 0.5) * dx_nm
        clearance_nm = top_boundary_nm - float(heights_nm.max())
        if clearance_nm <= 0:
            raise ValueError("Particle tops must lie below the upper boundary")
        required_nm = float(config["TopClearanceDeltaFactor"]) * float(config["delta0_nm"])
        if clearance_nm < required_nm:
            raise ValueError(f"Top clearance {clearance_nm:g} nm is below required {required_nm:g} nm")

        # One canonical centre per physical particle: the file may list periodic
        # images, and periodicity is applied by the inside-test. Coordinates are
        # measured from the cell edge, nodes sit at half-cell offsets.
        ids = [p.get("particle_id", index) for index, p in enumerate(particles)]
        keep = np.sort(np.unique(ids, return_index=True)[1])
        self.centres_x = np.mod(centres_nm[keep, 0], width_x_nm) / dx_nm - 0.5
        self.centres_z = np.mod(centres_nm[keep, 2], width_z_nm) / dx_nm - 0.5
        self.centres_y = centre_y_nm[keep] / dx_nm
        self.radii = radii_nm[keep] / dx_nm

        x = np.arange(nx, dtype=np.float64)[:, None, None]
        y = np.arange(ny, dtype=np.float64)[None, :, None]
        z = np.arange(nz, dtype=np.float64)[None, None, :]
        solid = np.zeros((nx, ny, nz), dtype=bool)
        for x0, z0, y0, radius in zip(self.centres_x, self.centres_z, self.centres_y, self.radii):
            ddx = np.abs(x - x0)
            ddz = np.abs(z - z0)
            ddx = np.minimum(ddx, nx - ddx)
            ddz = np.minimum(ddz, nz - ddz)
            solid |= (y >= 0) & (ddx**2 + (y - y0)**2 + ddz**2 <= radius**2)
        super().__init__("HemiSphereArrayQCM3D", nx, ny, nz, solid, {
            "Width_nm": width_x_nm, "Height_nm": float(config["CylBoxHeight_nm"]),
            "RSph": float(radii_nm.max()) / dx_nm, "HCyl": float(heights_nm.max()) / dx_nm,
            "HemiSphereArrayMaxHeight_nm": float(heights_nm.max()),
            "HemiSphereArrayGeometryPath": str(path),
            "CoverageTrue": float(geometry["statistics"]["summed_projected_area_fraction"]),
        })

    def inside(self, x, y, z):
        solid = np.zeros(np.shape(x), dtype=bool)
        nx, nz = self.nx, self.nz
        for x0, z0, y0, radius in zip(self.centres_x, self.centres_z, self.centres_y, self.radii):
            ddx = np.abs((x - x0 + nx / 2) % nx - nx / 2)
            ddz = np.abs((z - z0 + nz / 2) % nz - nz / 2)
            solid |= ddx * ddx + (y - y0)**2 + ddz * ddz <= radius * radius
        return solid & (y >= 0)

    def link_fractions(self, x, y, z, cx, cy, cz):
        return _bisect(self.inside, x, y, z, cx, cy, cz, self.nx, self.nz)


class Cylinder2D(Geometry):
    """Infinite circular or elliptical cylinder centred in a doubly periodic cell."""

    def __init__(self, config):
        dx_nm = float(config["Dx_nm"])
        radius = float(config["RCyl_nm"]) / dx_nm
        self.radius_x = float(config["CylRadiusX_nm"] or config["RCyl_nm"]) / dx_nm
        self.radius_z = float(config["CylRadiusZ_nm"] or config["RCyl_nm"]) / dx_nm
        nx = _lattice_count(float(config["CylBoxWidth_nm"]), dx_nm, "CylBoxWidth_nm")
        ny = _lattice_count(float(config["CylBoxHeight_nm"]), dx_nm, "CylBoxHeight_nm")
        if 2.0 * self.radius_x >= nx or 2.0 * self.radius_z >= ny:
            raise ValueError("The cylinder semi-axes must fit inside the periodic box")
        self.xc, self.yc = (nx - 1) / 2.0, (ny - 1) / 2.0
        x = np.arange(nx, dtype=np.float64)[:, None]
        y = np.arange(ny, dtype=np.float64)[None, :]
        ddx = (x - self.xc + nx / 2.0) % nx - nx / 2.0
        ddy = (y - self.yc + ny / 2.0) % ny - ny / 2.0
        solid = (ddx / self.radius_x)**2 + (ddy / self.radius_z)**2 <= 1.0
        super().__init__("Cylinder2D", nx, ny, 1, solid, {
            "Width_nm": float(config["CylBoxWidth_nm"]), "Height_nm": float(config["CylBoxHeight_nm"]),
            "RCyl": radius, "CylRadiusX": self.radius_x, "CylRadiusZ": self.radius_z,
            "CoverageTrue": np.pi * self.radius_x * self.radius_z / (nx * ny),
        })

    def link_fractions(self, x, y, z, cx, cy, cz):
        """Exact intersection of each link with the ellipse (periodic images included)."""
        nx, ny, rx2, rz2 = self.nx, self.ny, self.radius_x**2, self.radius_z**2
        # Use the periodic image containing the solid end point, then unwrap back
        # to the liquid node; across a seam this can differ from the nearest image.
        ddx = (x - cx - self.xc + nx / 2.0) % nx - nx / 2.0 + cx
        ddy = (y - cy - self.yc + ny / 2.0) % ny - ny / 2.0 + cy
        a = cx**2 / rx2 + cy**2 / rz2
        b = -2.0 * (ddx * cx / rx2 + ddy * cy / rz2)
        c = ddx**2 / rx2 + ddy**2 / rz2 - 1.0
        discriminant = b**2 - 4.0 * a * c
        # A link grazing the surface can give a round-off negative discriminant
        # and a root just outside [0, 1] (error ~ sqrt(eps)); clamp those.
        tolerance = 1e-12 * np.maximum(b**2, 1.0)
        if np.any(discriminant < -tolerance):
            raise ValueError("Cylinder surface link does not intersect the cylinder")
        root = np.sqrt(np.maximum(discriminant, 0.0))
        roots = ((-b - root) / (2.0 * a), (-b + root) / (2.0 * a))
        within = lambda q, tol: (q >= -tol) & (q <= 1.0 + tol)
        q = np.select([within(roots[0], 0), within(roots[1], 0), within(roots[0], 1e-6),
                       within(roots[1], 1e-6)], [roots[0], roots[1], roots[0], roots[1]], np.nan)
        if np.any(np.isnan(q)):
            raise ValueError("Cylinder surface intersection lies outside its lattice link")
        return np.clip(q, 0.0, 1.0)


def build(config):
    problem = config["ProblemType"]
    builders = {"Cylinder2D": Cylinder2D, "CylinderQCM3D": CylinderQCM3D,
                "HemiSphereArrayQCM3D": SphereCapArray}
    return builders[problem](config)
