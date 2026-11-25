"""Ring-in: iterate the frequency-domain step until the extrapolated response is stationary.

Every ``fit_interval`` steps the recent response history is fitted with a
decaying spiral (:func:`fitting.fit_spiral`); its offset is the extrapolated
response. Every ``check_interval`` steps the drift of those offsets is checked:
the ring-in has converged when the real and imaginary slopes over the last 40 %
and 20 % of fits are all below ``TargetSlopeFitResults`` (Hz/n per ring-in time,
ten times stricter for the reference). It stops unsuccessfully when the raw
response becomes non-finite or exceeds ``RingInResponseLimitFactor`` times its
scale, after ``MaxtbytRI`` ring-in times, at ``RingInDeadlineEpoch`` or after
``MaxRingInSteps`` steps.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .fitting import drift, fit_spiral


class _History:
    """Growable complex/float history indexed by step or fit number."""

    def __init__(self, dtype):
        self.data = np.full(1024, np.nan, dtype=dtype)

    def __setitem__(self, index, value):
        if index >= len(self.data):
            grown = np.full(max(1024, 2 * len(self.data), index + 1), np.nan, dtype=self.data.dtype)
            grown[:len(self.data)] = self.data
            self.data = grown
        self.data[index] = value


@dataclass
class Series:
    """A response history with its periodic spiral fits."""

    raw: _History = field(default_factory=lambda: _History(complex))
    fits: _History = field(default_factory=lambda: _History(complex))
    offset: complex = np.nan
    stderr: complex = np.nan
    amplitude: complex = np.nan
    om_complex: complex = np.nan
    curve: object = np.nan
    residual: float = np.nan

    def fit(self, t, data):
        try:
            self.offset, stderr, self.amplitude, self.om_complex, self.curve = fit_spiral(t, data)
            self.stderr = stderr
        except Exception:  # a failed fit must not abort the ring-in
            self.offset = self.amplitude = self.om_complex = self.curve = np.nan
        return self.offset


@dataclass
class RingInResult:
    converged: bool = False
    failure: str = None
    steps: int = 0
    response: complex = np.nan          # extrapolated (fitted) response R_inf
    stderr: complex = np.nan
    om_complex: complex = np.nan
    comp_time_mins: float = np.nan
    last_raw: complex = np.nan
    response_scale: float = None
    secondary: Series = None             # fitted secondary series (cylinder force)
    secondary_converged: bool = False
    times: np.ndarray = None             # t / t_RI of every recorded step
    fit_times: np.ndarray = None         # t / t_RI of every fit
    fit_count: int = 0

    @property
    def flag(self):
        return 0 if self.converged and self.failure is None else 1


def _unstable(raw, scale, limit_factor):
    if not np.isfinite(raw.real) or not np.isfinite(raw.imag):
        return True
    return scale is not None and np.abs(raw) > limit_factor * max(float(scale), 1.0)


def _below(slopes, limit):
    return all(abs(v) < limit for s in slopes for v in (s.real, s.imag))


def run(config, ny, advance, *, is_reference, subtract=0.0, scale=None, role,
        secondary_scale=None, on_fit=None, log=print):
    """Ring in a stepper.

    ``advance(step, check_interval)`` performs one lattice step and returns the
    raw response (and, if ``secondary_scale`` is given, the secondary quantity
    that is converted by that factor, fitted alongside and must also converge).
    ``subtract`` is removed from the raw response before fitting (reference load).
    ``on_fit(step, t_over_tri, om_complex)`` is called after each successful fit.
    """
    t_ri = ny**2
    fit_interval = config["RingInFitIntervalSteps"] or max(int(t_ri * 0.05), 10)
    check_interval = max(fit_interval, int(t_ri * config["PrintIntervalFac"]))
    limit = config["TargetSlopeFitResults"] * (0.1 if is_reference else 1)
    smoothing = config["SigSmoothDfcbynsFac"]
    limit_factor = float(config["RingInResponseLimitFactor"])
    deadline = float(config["RingInDeadlineEpoch"])
    checkpoint = config["RingInCheckpointIntervalSteps"]

    times = _History(float)
    raw_history = _History(complex)
    fit_times = _History(float)
    main = Series()
    second = Series() if secondary_scale is not None else None
    result = RingInResult(response_scale=scale, secondary=second)
    force_history = (_History(complex) if config["SaveRingInHistory"] and not is_reference
                     and config["ProblemType"] != "Cylinder2D" else None)
    start = time.time()
    step = 0

    def save_history(count, fits):
        if config["SaveRingInHistory"]:
            save_ring_in_history(config, role, times.data, raw_history.data, main.raw.data,
                                 fit_times.data, main.fits.data, count, fits, result.response_scale,
                                 limit_factor, force=None if force_history is None else
                                 force_history.data[:count])

    while True:
        raw, secondary = advance(step, check_interval)
        if force_history is not None:
            force_history[step] = secondary
        result.last_raw = raw
        if result.response_scale is None and np.isfinite(raw):
            result.response_scale = max(float(np.abs(raw)), 1.0)
        times[step] = float(step) / t_ri
        raw_history[step] = raw
        main.raw[step] = raw - subtract if subtract is not None else raw
        if second is not None:
            second.raw[step] = secondary * secondary_scale
        if checkpoint > 0 and step % checkpoint == 0:
            save_history(step + 1, result.fit_count + 1)

        stop = None
        if _unstable(raw, result.response_scale, limit_factor):
            stop = "raw_response_unstable"
        elif deadline > 0 and time.time() >= deadline:
            stop = "wall_time_limit"
        elif config["MaxRingInSteps"] > 0 and step + 1 >= config["MaxRingInSteps"]:
            stop = "max_ring_in_steps"
        if stop:
            log(f"Ring-in stopped: reason={stop} reference={is_reference} step={step} "
                f"raw_response={raw!r} fit_response={main.offset!r}")
            result.failure = stop
            break

        if step % fit_interval == 0 and step >= max(fit_interval, 2):
            if smoothing > 0 and step > 2 * t_ri:
                sigma = step * smoothing
                first, last = int(np.max([10 * sigma, step / 3.0])), step - int(10 * sigma)
                t_fit = times.data[first:last]
                prepare = lambda h: gaussian_filter(h.data[:step + 1], sigma=sigma)[first:last]
            else:
                first = int(step / 3.0)
                t_fit = times.data[first:step]
                prepare = lambda h: h.data[first:step]
            result.fit_count += 1
            fit_times[result.fit_count] = step / t_ri
            main.fits[result.fit_count] = main.fit(t_fit, prepare(main.raw))
            if second is not None:
                data = prepare(second.raw)
                second.fits[result.fit_count] = second.fit(t_fit, data)
                second.residual = (np.nan if not np.isfinite(second.offset) else
                                   np.linalg.norm(second.curve - data)
                                   / max(np.linalg.norm(data), np.finfo(float).tiny))
            if on_fit is not None and np.isfinite(main.om_complex):
                on_fit(step, step / t_ri, main.om_complex)

        if step % check_interval == 0 and step > 10:
            slopes = drift(fit_times.data, main.fits.data, main.amplitude, main.om_complex,
                           result.fit_count)
            converged = _below(slopes, limit)
            if second is not None:
                second_slopes = drift(fit_times.data, second.fits.data, second.amplitude,
                                      second.om_complex, result.fit_count)
                result.secondary_converged = bool(
                    np.isfinite(second.offset) and np.isfinite(second.om_complex)
                    and second.om_complex.imag > 0 and _below(second_slopes, limit))
                log(f"Secondary fit drift per t_RI: {second_slopes} "
                    f"converged={result.secondary_converged}")
                converged = converged and result.secondary_converged
            if not is_reference:
                log(f"t/t_RI {step / t_ri:.2f} drift40% {np.abs(slopes[0]):.3g} "
                    f"drift20% {np.abs(slopes[1]):.3g}")
            if converged:
                result.converged = True
                result.steps = step
                result.response = main.offset
                result.stderr = main.stderr
                result.om_complex = main.om_complex
                result.comp_time_mins = np.round((time.time() - start) / 60, 2)
            reasons = []
            if _unstable(raw, result.response_scale, limit_factor):
                reasons.append("raw_response_unstable")
            if step / t_ri > config["MaxtbytRI"]:
                reasons.append("max_ring_in_time_exceeded")
            if reasons:
                result.failure = "+".join(reasons)
                log(f"Ring-in stopped: reason={result.failure} reference={is_reference} "
                    f"step={step} tbytRI={step / t_ri:.6g} raw_response={raw!r} "
                    f"fit_response={main.offset!r} fits={result.fit_count} drift={slopes}")
                break
            if converged:
                step += 1  # the original loop advanced once more before exiting
                break
        step += 1

    # As in the original solver the saved fit history starts at the unused index 0
    # and omits the latest fit; the result table and .cfg hold the converged value.
    save_history(step + 1, result.fit_count)
    result.times = times.data[:step + 1]
    result.fit_times = fit_times.data[1:result.fit_count + 1]
    return result


def save_ring_in_history(config, role, times, raw, response, fit_times, fits, count, fit_count,
                         scale, limit_factor, force=None):
    """Compact response histories for convergence and divergence diagnosis."""
    folder = Path(config["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / f"{config['fname0']}_ring_in_{role}.npz",
        t_over_t_ring_in=times[:count],
        raw_response_hz_per_n=raw[:count],
        reference_subtracted_response_hz_per_n=response[:count],
        fit_time_over_t_ring_in=fit_times[:fit_count],
        extrapolated_response_hz_per_n=fits[:fit_count],
        response_scale_hz_per_n=np.nan if scale is None else scale,
        response_limit_hz_per_n=np.nan if scale is None else limit_factor * scale,
        **({"force_on_solid_lbm": force} if force is not None else {}),
    )
