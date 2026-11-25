"""Ring-in extrapolation: fit ``R(t) = R_inf + A exp(i om_c t)`` to a response history.

Times are in units of the ring-in time ``t_RI = ny**2`` lattice steps.
"""

import lmfit
import numpy as np

_NAMES = ("offset_Re", "offset_Im", "ampl_Re", "ampl_Im", "omc_Re", "omc_Im")


def _spiral(t, p):
    return (p[0] + 1j * p[1]) + (p[2] + 1j * p[3]) * np.exp(1j * (p[4] + 1j * p[5]) * t)


def fit_spiral(t, response):
    """Least-squares spiral fit.

    Returns (R_inf, stderr of R_inf, A, om_c, fitted curve).
    """
    def residuals(params):
        p = np.array([params[name].value for name in _NAMES])
        model = _spiral(t, p)
        return np.hstack((response.real, response.imag)) - np.hstack((model.real, model.imag))

    guess = (response[-1].real, response[-1].imag,
             response[0].real - response[-1].real, response[0].imag - response[-1].imag,
             1 / t[-1], 1 / t[-1])
    params = lmfit.Parameters()
    for name, value in zip(_NAMES, guess):
        params.add(name=name, value=value)
    result = lmfit.Minimizer(residuals, params, nan_policy="omit").minimize(method="least_squares")
    values = np.array([result.params[name].value for name in _NAMES], dtype=float)
    errors = np.array([np.nan if result.params[name].stderr is None else result.params[name].stderr
                       for name in _NAMES], dtype=float)
    return (values[0] + 1j * values[1], errors[0] + 1j * errors[1],
            values[2] + 1j * values[3], values[4] + 1j * values[5], _spiral(t, values))


def drift(fit_times, fit_values, amplitude, om_complex, count):
    """Slopes d(R_inf)/d(t/t_RI) over the last 40 % and 20 % of the ``count`` fits.

    Fit ``k`` (1-based) is stored at index ``k``; as in the original solver the
    window ``[low, count)`` excludes the latest fit, while the 20 % mean of the
    values runs to the end of the array. Returns ``(nan, nan)`` until more than
    five fits exist or when the transient amplitude/decay is degenerate.
    """
    if not (count > 5 and np.abs(amplitude) > 1e-22 and np.abs(om_complex.imag) < 1e12):
        return np.nan, np.nan
    slopes = []
    for fraction, value_end in ((0.6, count), (0.8, None)):
        low = int(count * fraction)
        t = fit_times[low:count]
        mean_t = np.nanmean(t)
        mean_value = np.nanmean(fit_values[low:value_end])
        slopes.append(np.nanmean((fit_values[low:count] - mean_value) * (t - mean_t))
                      / np.nanmean((t - mean_t) ** 2))
    return slopes[0], slopes[1]


def extrapolate_fields(times, fields, om_complex):
    """Fit ``field(t) = field_inf + amplitude exp(i om_c t)`` with ``om_c`` fixed.

    ``fields`` has shape (snapshots, ...). Returns (field_inf, amplitude, diagnostics).
    """
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(fields, dtype=np.complex128)
    if values.shape[0] != times.size or times.size < 3:
        raise ValueError("Field extrapolation requires at least three matched snapshots")
    if not np.isfinite(om_complex) or om_complex.imag <= 0:
        raise ValueError("Field extrapolation requires a finite, decaying fitted transient")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
        raise ValueError("Field extrapolation requires finite snapshots and times")
    design = np.column_stack((np.ones(times.size), np.exp(1j * om_complex * times)))
    flat = values.reshape(times.size, -1)
    coefficients, _, rank, singular_values = np.linalg.lstsq(design, flat, rcond=None)
    if rank < 2:
        raise ValueError("Field extrapolation design matrix is rank deficient")
    residual = np.linalg.norm(design @ coefficients - flat) / max(np.linalg.norm(flat), np.finfo(float).tiny)
    return (coefficients[0].reshape(values.shape[1:]), coefficients[1].reshape(values.shape[1:]),
            {"relative_residual": float(residual),
             "condition_number": float(singular_values[0] / singular_values[-1]),
             "snapshots": int(times.size)})


def relative_difference(a, b, mask=Ellipsis):
    """``|a - b| / |a|`` over ``mask`` (Frobenius norms)."""
    return np.linalg.norm((a - b)[mask]) / max(np.linalg.norm(a[mask]), np.finfo(float).tiny)
