"""One FreqD-LBM simulation: geometry, liquid reference, loaded ring-in and output.

Physical setting: a QCM oscillating along x with unit
velocity amplitude drives the liquid; rigid solids attached to it move with it.
The complex frequency shift per overtone ``Delta f_c / n`` follows from the
area-averaged x-stress on the QCM, including the force transmitted through the
attached solids, minus the shift of the bare QCM in the same liquid. For
``Cylinder2D`` the cylinder moves with ``(CylUx_LBM, CylUz_LBM)`` in a doubly
periodic cell and the result is the force per length on the cylinder by the liquid.
"""

import numpy as np

from . import geometry as geometry_module
from . import kernels, links as links_module, output, reference, ringin
from .fitting import extrapolate_fields, relative_difference
from .lattice import D2Q9, D3Q19, frequency_shift, liquid, trt_coefficients
from .top import FourierTop, response_matrices


class Loaded3D:
    """QCM with rigid attached solids on a D3Q19 lattice (Numba or JAX)."""

    def __init__(self, config, geometry, liq):
        self.config, self.geometry = config, geometry
        self.links = links_module.build_3d(geometry, D3Q19)
        self.coefficients = trt_coefficients(liq)
        self.wall_u = np.array([1, 0, 0], dtype=np.complex128)  # solids move with the QCM
        self.area = geometry.nx * geometry.nz
        self.h = np.zeros((*geometry.shape, D3Q19.nd), dtype=np.complex128)
        self.jax = None
        if config["ComputeBackend"] == "jax":
            from .jax_backend import JaxStepper
            self.jax = JaxStepper(D3Q19, self.links, self.coefficients, self.wall_u,
                                  response_matrices(geometry.nx, geometry.nz, liq.nu, liq.om),
                                  config["JAXDevice"], config["JAXPreallocate"])
            self.h = self.jax.to_device(self.h)
        else:
            self.top = FourierTop(geometry.nx, geometry.nz, liq.nu, liq.om)
        self.om = liq.om
        self.force_on_solid = np.nan

    def advance(self, step, check_interval):
        if self.jax is not None:
            self.h, wall_force, fx, _, _ = self.jax.step(self.h)
        else:
            s, links = D3Q19, self.links
            self.h, wall_force, fx, _, _ = kernels.step_3d(
                self.h, links.codes, links.link_id, links.q, self.wall_u, self.top(self.h),
                s.cx, s.cy, s.cz, s.w, s.opposite, s.pair_heads, *self.coefficients)
        # Force on the solid by the liquid: minus the momentum it gives the liquid,
        # summed sequentially in link order as in the original solver.
        self.force_on_solid = np.cumsum(-fx)[-1] if len(fx) else 0
        # The QCM carries the solids: stress = (wall drag + support force) / area.
        stress = (np.sum(wall_force) + -self.force_on_solid) / self.area
        return frequency_shift(self.config, self.om, stress), self.force_on_solid

    def velocity(self):
        """Complex velocity (nx, ny, nz, 3) of the current populations."""
        if self.jax is not None:
            return self.jax.velocity(self.h)
        return np.einsum("xyzi,ic->xyzc", self.h, np.stack((D3Q19.cx, D3Q19.cy, D3Q19.cz), axis=1))

    def fields(self, selection=None):
        """Density and velocity; inside solids the rigid-body velocity (1, 0, 0)."""
        region = selection if selection is not None else (...,)
        fluid = ~self.geometry.solid[region]
        if self.jax is not None:
            density, velocity = self.jax.fields(self.h, selection)
        else:
            h = self.h[region]
            density = np.sum(h, axis=-1)
            velocity = np.einsum("...i,ic->...c", h, np.stack(
                (D3Q19.cx, D3Q19.cy, D3Q19.cz), axis=1))
        dr = np.where(fluid, density, 0.0 + 0.0j)
        u = [np.where(fluid, velocity[..., i], 0.0 + 0.0j) for i in range(3)]
        for component, value in zip(u, self.wall_u):
            component[~fluid] = value
        return dr, *u


class Loaded2D:
    """Cylinder moving in a doubly periodic D2Q9 cell (Numba or JAX)."""

    def __init__(self, config, geometry, liq):
        self.config, self.geometry = config, geometry
        self.links = links_module.build_2d(geometry, D2Q9)
        self.coefficients = trt_coefficients(liq)
        self.wall_u = np.array([config["CylUx_LBM"], config["CylUz_LBM"], 0], dtype=np.complex128)
        self.h = np.zeros((*geometry.shape, D2Q9.nd), dtype=np.complex128)
        self.jax = None
        self.force_z = np.nan
        if config["ComputeBackend"] == "jax":
            from .jax_backend import JaxStepper
            self.jax = JaxStepper(D2Q9, self.links, self.coefficients, self.wall_u,
                                  device=config["JAXDevice"], preallocate=config["JAXPreallocate"])
            self.h = self.jax.to_device(self.h)
            self.batch, self.cursor = None, 0

    def advance(self, step, check_interval):
        if self.jax is not None:
            if self.batch is None or self.cursor >= len(self.batch[0]):
                # Batches end on the next convergence check so no step is wasted.
                next_check = (step // check_interval + 1) * check_interval
                count = min(self.config["JAXBatchSteps"], next_check - step + 1)
                self.h, fx, fy = self.jax.step_batch(self.h, count)
                self.batch, self.cursor = (fx, fy), 0
            fx, fy = self.batch[0][self.cursor], self.batch[1][self.cursor]
            self.cursor += 1
        else:
            s, links = D2Q9, self.links
            self.h, fx, fy = kernels.step_2d_periodic(
                self.h, links.codes, links.link_id, links.q, self.wall_u,
                s.cx, s.cy, s.w, s.opposite, s.pair_heads, *self.coefficients)
        self.force_z = -np.sum(fy)
        return -np.sum(fx), None  # force per length on the cylinder by the liquid


def _reference(config, ny, liq, record, log):
    """Bare-QCM response (Hz/n) for the reference subtraction."""
    if config["ReferenceMethod"] == "direct":
        wall_force, residual = reference.solve_direct(ny, liq)
        response = frequency_shift(config, liq.om, np.sum(wall_force))
        record.update(StdErr_Ref=np.nan, ReferenceResidual_LBM=residual)
        log(f"Direct liquid reference: Dfcbyn_Ref={response} Hz/n residual={residual:.3g}")
    else:
        column = reference.ColumnStepper(ny, liq)
        advance = lambda step, check: (frequency_shift(config, liq.om, np.sum(column.step())), None)
        result = ringin.run(config, ny, advance, is_reference=True, subtract=0.0, role="reference",
                            log=log)
        if not result.converged or result.failure:
            raise RuntimeError(f"Reference ring-in failed before the loaded simulation: "
                               f"{result.failure or 'not converged'}")
        response = result.response
        record["StdErr_Ref"] = result.stderr
    record.update(Dfcbyn_Ref=response, Dfratio_Ref=response.imag / (-response.real))
    log(f"Dfcbyn_Ref {np.round(response, 3)} Dfratio_Ref {np.round(record['Dfratio_Ref'], 3)}")
    return response


class _FieldSnapshots:
    """Velocity snapshots at the fit times for the field extrapolation (CylinderQCM3D)."""

    def __init__(self, config, loaded):
        self.loaded = loaded
        self.limit = config["Cylinder3DFieldFitSnapshots"]
        self.volume = config["ExtrapolateCylinder3DVolume"]
        g = loaded.geometry
        self.z_mid = g.nz // 2
        self.y_top = min(g.ny - 1, int(round(config["HCyl_nm"] / config["Dx_nm"])))
        self.fluid = ~g.solid
        self.times, self.xy, self.xz, self.volumes = [], [], [], []

    def __call__(self, step, time, om_complex):
        if self.volume:
            velocity = self.loaded.velocity()
            if self.volume:
                velocity = np.where(self.fluid[..., None], velocity, 0.0j)
                self.volumes.append(velocity)
            xy, xz = velocity[:, :, self.z_mid, 0], velocity[:, self.y_top, :, 0]
        elif self.loaded.jax is not None:
            xy = self.loaded.fields((slice(None), slice(None), self.z_mid))[1]
            xz = self.loaded.fields((slice(None), self.y_top, slice(None)))[1]
        else:
            h = self.loaded.h
            xy = np.einsum("xyi,i->xy", h[:, :, self.z_mid, :], D3Q19.cx)
            xz = np.einsum("xzi,i->xz", h[:, self.y_top, :, :], D3Q19.cx)
        self.times.append(time)
        self.xy.append(np.where(self.fluid[:, :, self.z_mid], xy, 0.0j))
        self.xz.append(np.where(self.fluid[:, self.y_top, :], xz, 0.0j))
        if len(self.times) > self.limit:
            for history in (self.times, self.xy, self.xz) + ((self.volumes,) if self.volume else ()):
                history.pop(0)

    def extrapolate(self, om_complex, ux, uy, uz, raw_slices=None):
        """Extrapolated x-velocity on the two cuts (and optionally the full velocity)."""
        g = self.loaded.geometry
        xy, xz = np.asarray(self.xy), np.asarray(self.xz)
        combined = np.concatenate((xy.reshape(len(self.times), -1), xz.reshape(len(self.times), -1)), axis=1)
        values, _, diagnostics = extrapolate_fields(self.times, combined, om_complex)
        ux_xy = values[:g.nx * g.ny].reshape(g.nx, g.ny)
        ux_xz = values[g.nx * g.ny:].reshape(g.nx, g.nz)
        fluid_xy, fluid_xz = self.fluid[:, :, self.z_mid], self.fluid[:, self.y_top, :]
        raw_xy, raw_xz = (raw_slices if raw_slices is not None else
                          (ux[:, :, self.z_mid], ux[:, self.y_top, :]))
        arrays = {
            "ux_xy_lbm_complex_extrapolated": ux_xy,
            "ux_xz_lbm_complex_extrapolated": ux_xz,
            "field_extrapolation_times_tbytRI": np.asarray(self.times),
            "field_extrapolation_ux_xy_snapshots": xy,
            "field_extrapolation_ux_xz_snapshots": xz,
            "field_extrapolation_om_complex": np.asarray(om_complex),
            "field_extrapolation_snapshots": np.asarray(diagnostics["snapshots"]),
            "field_extrapolation_relative_residual": np.asarray(diagnostics["relative_residual"]),
            "field_extrapolation_condition_number": np.asarray(diagnostics["condition_number"]),
            "field_extrapolation_raw_xy_relative_difference": np.asarray(
                relative_difference(ux_xy, raw_xy, fluid_xy)),
            "field_extrapolation_raw_xz_relative_difference": np.asarray(
                relative_difference(ux_xz, raw_xz, fluid_xz)),
            "field_extrapolation_xy_z_index": np.asarray(self.z_mid),
            "field_extrapolation_xz_y_index": np.asarray(self.y_top),
            "field_extrapolation_model": np.asarray(
                "u(t)=u_inf+A*exp(i*om_complex*t); om_complex from force ring-in fit"),
        }
        if self.volume:
            velocity, _, diagnostics = extrapolate_fields(self.times, np.asarray(self.volumes), om_complex)
            arrays.update({
                "ux_lbm_complex_extrapolated": velocity[..., 0],
                "uy_lbm_complex_extrapolated": velocity[..., 1],
                "uz_lbm_complex_extrapolated": velocity[..., 2],
                "field_extrapolation_volume_relative_residual": np.asarray(diagnostics["relative_residual"]),
                "field_extrapolation_volume_condition_number": np.asarray(diagnostics["condition_number"]),
                "field_extrapolation_raw_volume_relative_difference": np.asarray(relative_difference(
                    velocity, np.stack((ux, uy, uz), axis=-1), self.fluid)),
            })
        return arrays


def run(config, log=print):
    """Run one configuration; returns the record written to the .cfg file."""
    problem = config["ProblemType"]
    geometry = geometry_module.build(config)
    liq = liquid(config)
    g = geometry
    record = dict(config)
    record.update(g.info)
    record.update(nx=g.nx, ny=g.ny, nz=g.nz, nNodes=g.nx * g.ny * g.nz,
                  delta=config["delta0_nm"] / config["Dx_nm"] / config["n"] ** 0.5,
                  om=liq.om, tauInvBulk=liq.tau_inv, ZBulk=liq.z_bulk)
    path = output.result_path(config)
    record["fname"] = str(path)
    log(f"nx,ny,nz {g.nx} {g.ny} {g.nz} n {config['n']}")

    if problem == "Cylinder2D":
        loaded = Loaded2D(config, geometry, liq)
        record.update(Dfcbyn_Ref=0, Dfratio_Ref=np.nan)
        subtract, scale, secondary = 0.0, None, None
    else:
        loaded = Loaded3D(config, geometry, liq)
        subtract = _reference(config, g.ny, liq, record, log)
        scale = float(np.abs(subtract)) if np.isfinite(subtract) and np.abs(subtract) > 0 else None
        secondary = (frequency_shift(config, liq.om, (np.sum(0.0) + -1.0) / (g.nx * g.nz))
                     if config["ExtrapolateCylinder3DForce"] else None)
    if loaded.jax is not None:
        record.update(ComputeBackendResolved="jax", JAXPlatformResolved=loaded.jax.platform,
                      JAXDeviceResolved=loaded.jax.device_description)
    snapshots = _FieldSnapshots(config, loaded) if config["ExtrapolateCylinder3DFields"] else None

    result = ringin.run(config, g.ny, loaded.advance, is_reference=False, subtract=subtract,
                        scale=scale, role="loaded", secondary_scale=secondary, on_fit=snapshots, log=log)
    record.update(ResponseRawLast=result.last_raw, RingInResponseScale=result.response_scale,
                  RingInResponseLimit=(None if result.response_scale is None else
                                       config["RingInResponseLimitFactor"] * result.response_scale),
                  ProblemFlag=result.flag)
    if result.failure:
        record["RingInFailureReason"] = result.failure
    if problem != "Cylinder2D":
        record["CylinderForceXOnCylinderByLiquid_LBM_Last"] = loaded.force_on_solid

    if secondary is not None:
        fit = result.secondary
        output.save_npz(
            config, "cylinder3d-direct-force-history.npz",
            t_over_t_ring_in=result.times,
            force_on_cylinder_lbm=fit.raw.data[:len(result.times)] / secondary,
            fit_time_over_t_ring_in=result.fit_times,
            extrapolated_force_on_cylinder_lbm=fit.fits.data[1:result.fit_count + 1] / secondary,
            force_to_response_hz_per_n=secondary, fitted_omega=fit.om_complex,
            fit_relative_residual=fit.residual, converged=result.secondary_converged,
            overall_converged=result.flag == 0)
        if result.flag == 0:
            record.update(CylinderForceXOnCylinderByLiquid_LBM_Extrapolated=fit.offset / secondary,
                          CylinderDirectForceFitRelativeResidual=float(fit.residual),
                          CylinderDirectForceFitOm=fit.om_complex,
                          CylinderDirectForceFitStdErr_HzPerN=fit.stderr)
    if result.flag != 0:
        log(f"No result written: ring-in {result.failure or 'did not converge'}")
        return record

    response = result.response
    record.update(steps=result.steps, tbytRI=result.steps / g.ny**2, CompTimeMins=result.comp_time_mins)
    if problem == "Cylinder2D":
        _finish_2d(config, loaded, response, record)
        label = "CylinderForcePerLengthXOnCylinderByLiquid_LBM"
    else:
        record.update(Dfcbyn_Extrapol=response, Dfratio=response.imag / (-response.real))
        _finish_3d(config, loaded, result, snapshots, record)
        label = "Dfcbyn"
    log(f"{label} {np.round(response, 3)} CompTimeMins {record['CompTimeMins']}")
    output.write_record(path, record)
    output.write_table(path, record)
    return record


def _finish_2d(config, loaded, response, record):
    record.update(CylinderForcePerLengthXOnCylinderByLiquid_LBM=response, Dfratio=np.nan,
                  CylinderForcePerLengthZOnCylinderByLiquid_LBM_Last=loaded.force_z,
                  CylinderFrictionPerLength_LBM=(-response / config["CylUx_LBM"]
                                                 if config["CylUx_LBM"] != 0 else np.nan))
    if config["FieldOutput"] == "none":
        return
    if loaded.jax is not None:
        dr, velocity = loaded.jax.fields(loaded.h)
        ux, uz = velocity[..., 0], velocity[..., 1]
    else:
        h = loaded.h
        dr = np.sum(h, axis=2, dtype=np.complex128)
        ux = np.sum(h * D2Q9.cx, axis=2, dtype=np.complex128)
        uz = np.sum(h * D2Q9.cy, axis=2, dtype=np.complex128)
    g = loaded.geometry
    if config["FieldOutput"] != "none":
        output.save_npz(config, "cylinder2d-fields.npz",
                        x_nm=output.centred_nm(g.nx, config["Dx_nm"]),
                        z_nm=output.centred_nm(g.ny, config["Dx_nm"]),
                        ux_lbm_complex=ux, uz_lbm_complex=uz, delta_rho_lbm_complex=dr,
                        solid_mask=g.solid,
                        field_convention=np.asarray("exp(+i omega t); code y is physical z"))


def _finish_3d(config, loaded, result, snapshots, record):
    if config["FieldOutput"] == "none":
        return
    if config["FieldOutput"] == "slices":
        _save_3d_slices(config, loaded, result, snapshots)
        return
    g, dx_nm = loaded.geometry, config["Dx_nm"]
    dr, ux, uy, uz = loaded.fields()
    axes = {"x_nm": output.centred_nm(g.nx, dx_nm), "y_nm": np.arange(g.ny) * dx_nm,
            "z_nm": output.centred_nm(g.nz, dx_nm)}
    fields = {"ux_lbm_complex": ux, "uy_lbm_complex": uy, "uz_lbm_complex": uz,
              "delta_rho_lbm_complex": dr, "solid_mask": g.solid}
    if g.problem == "HemiSphereArrayQCM3D":
        output.save_npz(config, "hemisphere-array3d-fields.npz", **axes, **fields,
                        axes=np.asarray("x,y,z"),
                        field_convention=np.asarray(
                            "exp(+i omega t); sphere/cap union attached at y=0; periodic x,z"),
                        geometry_file=np.asarray(g.info["HemiSphereArrayGeometryPath"]))
    if g.problem == "CylinderQCM3D":
        extrapolated = (snapshots.extrapolate(result.om_complex, ux, uy, uz)
                        if snapshots is not None else {})
        output.save_npz(config, "cylinder3d-fields.npz", **axes, **fields,
                        cylinder_mask=g.solid, axes=np.asarray("x,y,z"),
                        field_convention=np.asarray(
                            "exp(+i omega t); y=0 is QCM; x,z centered at the periodic-cell center"),
                        **extrapolated)


def _save_3d_slices(config, loaded, result, snapshots):
    """Central vertical cut and horizontal cut at sample-top height, in lattice units."""
    g, dx = loaded.geometry, config["Dx_nm"]
    z_mid = g.nz // 2
    sample_height = g.info.get("HemiSphereArrayMaxHeight_nm", config["HCyl_nm"])
    y_top = min(g.ny - 1, int(round(sample_height / dx)))
    xy_region = (slice(None), slice(None), z_mid)
    xz_region = (slice(None), y_top, slice(None))
    xy, xz = loaded.fields(xy_region), loaded.fields(xz_region)
    arrays = dict(
        x_nm=output.centred_nm(g.nx, dx), y_nm=np.arange(g.ny) * dx,
        z_nm=output.centred_nm(g.nz, dx), xy_z_index=z_mid, xz_y_index=y_top,
        xy_z_nm=output.centred_nm(g.nz, dx)[z_mid], xz_y_nm=y_top * dx,
        solid_xy_mask=g.solid[xy_region], solid_xz_mask=g.solid[xz_region],
        field_convention=np.asarray("exp(+i omega t); y=0 is QCM; x,z centred"),
        velocity_units=np.asarray("lattice velocity; QCM amplitude=1"),
        density_units=np.asarray("lattice density perturbation; reference density=1"),
    )
    for plane, values in (("xy", xy), ("xz", xz)):
        for name, value in zip(("delta_rho", "ux", "uy", "uz"), values):
            arrays[f"{name}_{plane}_lbm_complex"] = value
    if snapshots is not None:
        arrays.update(snapshots.extrapolate(
            result.om_complex, None, None, None, raw_slices=(xy[1], xz[1])))
    stem = "cylinder3d" if g.problem == "CylinderQCM3D" else "hemisphere-array3d"
    output.save_npz(config, f"{stem}-slices.npz", **arrays)
