"""JSON configuration: defaults, problem-type defaults and validation.

A configuration is a flat JSON object of scalars. Omitted entries take the
defaults below; unknown entries are rejected. Entries that only affected
problem types removed from this version are accepted and ignored so that saved
configurations of the reported studies still load (see ``LEGACY_IGNORED``).
"""

import json
import math
import warnings
from pathlib import Path

PROBLEM_TYPES = ("Cylinder2D", "CylinderQCM3D", "HemiSphereArrayQCM3D")

DEFAULTS = {
    "ProblemType": "CylinderQCM3D",
    "folder": "results",
    "fname0": "test",
    # Liquid, quartz and overtone
    "Dx_nm": 5.0,
    "n": 7,
    "f0_SI": 5e6,
    "Zq_SI": 8.8e6,
    "etaabsBulk": 1.0,
    "tandelBulk": 1e33,
    "delta0_nm": None,  # None: 252 nm * sqrt(etaabsBulk)
    # Geometry
    "RCyl_nm": 100.0,
    "CylRadiusX_nm": None,
    "CylRadiusZ_nm": None,
    "HCyl_nm": 200.0,
    "CylBoxWidth_nm": 4000.0,
    "CylBoxHeight_nm": 4000.0,
    "CylBoundaryCondition": None,  # fixed by the problem type
    "GeometryFile": None,
    "TopClearanceDeltaFactor": 5.0,
    "CylUx_LBM": 1.0,
    "CylUz_LBM": 0.0,
    # Collision
    "Lambda_TRT": 0.25,
    # Ring-in and convergence
    "TargetSlopeFitResults": 20.0,
    "MaxtbytRI": 100.0,
    "SigSmoothDfcbynsFac": 1e-2,
    "PrintIntervalFac": 1.0,
    "RingInFitIntervalSteps": 0,
    "MaxRingInSteps": 0,
    "RingInCheckpointIntervalSteps": 0,
    "RingInDeadlineEpoch": 0.0,
    "RingInResponseLimitFactor": 1e4,
    "ReferenceMethod": "ring_in",
    # Backend
    "ComputeBackend": "numba",
    "JAXDevice": "auto",
    "JAXPreallocate": False,
    "JAXBatchSteps": 1,
    # Output
    "SaveRingInHistory": True,
    "FieldOutput": "slices",
    "SaveCylinder2DFields": False,
    "SaveCylinder3DFields": False,
    "ExtrapolateCylinder3DFields": False,
    "ExtrapolateCylinder3DVolume": False,
    "ExtrapolateCylinder3DForce": False,
    "Cylinder3DFieldFitSnapshots": 20,
}

PROBLEM_DEFAULTS = {
    "Cylinder2D": {"CylBoundaryCondition": "PeriodicXY"},
    "CylinderQCM3D": {"CylBoundaryCondition": "PeriodicXZ"},
    # The original generic default Dx_nm = 1 nm applied to this type.
    "HemiSphereArrayQCM3D": {"CylBoundaryCondition": "PeriodicXZ", "SaveCylinder3DFields": True,
                             "Dx_nm": 1.0},
}

# Settings that were configurable in the original multi-problem solver but are
# fixed for the retained problem types. Saved configs may repeat them only with
# the value the original solver used.
FIXED = {
    "Cylinder2D": {"dimensions": 2, "Do_OscBnd": True, "OscBndLocked": True,
                   "OscBndLockedTo": "Prescribed", "nSph": 1},
    "CylinderQCM3D": {"dimensions": 3, "Do_OscBnd": True, "OscBndLocked": True,
                      "OscBndLockedTo": "Substrate", "nSph": 1},
    "HemiSphereArrayQCM3D": {"dimensions": 3, "Do_OscBnd": True, "OscBndLocked": True,
                             "OscBndLockedTo": "Substrate", "nSph": 1},
}
FIXED_EVERYWHERE = {"Do_from_GUI": False, "ReferenceStabilityDiagnostic": False}

# Accepted and ignored: no effect on the rigid, QCM-locked bodies retained here
# (sphere elasticity, removed problem types, plots, removed diagnostics).
LEGACY_IGNORED = {
    "VEPars_Choice", "Gap_P2P", "rhoSph", "Gap2TopbyR", "betap_Sph", "betapp_Sph",
    "Jp_FacSph", "Jpp_FacSph", "MaxwellRelaxRate_MHz", "UpdateMotionFac",
    "Do_Plot_MotionPars", "Do_Plot_RingIns", "Do_SavePlots", "Roughn_VertScale_nm", "Roughn_HoriScale_nm",
    "Roughn_Width_nm", "Single_Wave", "FilmThickness_nm", "RSph_nm", "ySphbyR", "CovTarget",
    "etaabscenSphmPas", "tandelcenSph", "Do_UseQuadraticTerm", "Do_Allow_rhoUneq1",
    "ReferenceStabilityWarmupSteps", "ReferenceStabilityMeasurementSteps",
    "ReferenceStabilityPerturbationRelative", "ReferenceStabilitySeed",
    "ReferenceStabilitySecondOrderCoefficients",
}

BOOLEAN = {
    "JAXPreallocate", "SaveRingInHistory", "SaveCylinder2DFields",
    "SaveCylinder3DFields", "ExtrapolateCylinder3DFields", "ExtrapolateCylinder3DVolume",
    "ExtrapolateCylinder3DForce",
}
POSITIVE = {"Dx_nm", "f0_SI", "Zq_SI", "delta0_nm", "etaabsBulk", "RCyl_nm", "HCyl_nm",
            "CylBoxWidth_nm", "CylBoxHeight_nm", "MaxtbytRI"}
NONNEGATIVE = {"RingInDeadlineEpoch", "TopClearanceDeltaFactor", "SigSmoothDfcbynsFac",
               "TargetSlopeFitResults", "PrintIntervalFac"}
INTEGER_MIN = {"n": 1, "JAXBatchSteps": 1, "Cylinder3DFieldFitSnapshots": 3,
               "RingInFitIntervalSteps": 0, "MaxRingInSteps": 0,
               "RingInCheckpointIntervalSteps": 0}
CHOICES = {"ReferenceMethod": ("ring_in", "direct"), "ComputeBackend": ("numba", "jax"),
           "JAXDevice": ("auto", "cpu", "gpu"), "FieldOutput": ("none", "slices", "volume")}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path):
    """Read a JSON configuration and return the fully resolved, validated dict."""
    with Path(path).open(encoding="utf-8-sig") as handle:
        overrides = json.load(handle)
    return resolve_config(overrides)


def resolve_config(overrides):
    """Apply defaults to ``overrides`` and validate the result."""
    if not isinstance(overrides, dict):
        raise ValueError("The configuration root must be a JSON object")
    problem = overrides.get("ProblemType", DEFAULTS["ProblemType"])
    if problem not in PROBLEM_TYPES:
        raise ValueError(f"Unknown ProblemType {problem!r}; choose from {list(PROBLEM_TYPES)}")

    fixed = {**FIXED_EVERYWHERE, **FIXED[problem]}
    unknown = set(overrides) - set(DEFAULTS) - set(fixed) - LEGACY_IGNORED
    if unknown:
        raise ValueError(f"Unknown configuration entries: {sorted(unknown)}")
    for key in set(overrides) & set(fixed):
        if overrides[key] != fixed[key]:
            raise ValueError(f"{key} must be {fixed[key]!r} for {problem}")
    ignored = sorted(set(overrides) & LEGACY_IGNORED)
    if ignored:
        warnings.warn(f"Ignoring legacy entries without effect: {ignored}", stacklevel=2)
    collections = sorted(k for k, v in overrides.items() if isinstance(v, (list, dict)))
    if collections:
        raise ValueError(f"Configuration entries must be scalar: {collections}")

    config = dict(DEFAULTS)
    config.update(PROBLEM_DEFAULTS[problem])
    config.update({k: v for k, v in overrides.items() if k in DEFAULTS})
    # Explicit historical flags retain their full-field/no-field meaning.
    legacy_field_key = "SaveCylinder2DFields" if problem == "Cylinder2D" else "SaveCylinder3DFields"
    if "FieldOutput" not in overrides and legacy_field_key in overrides:
        config["FieldOutput"] = "volume" if overrides[legacy_field_key] else "none"
    if config["delta0_nm"] is None:
        config["delta0_nm"] = 252.0 * config["etaabsBulk"] ** 0.5
    _validate(config)
    return config


def _validate(config):
    problem = config["ProblemType"]
    for key in BOOLEAN:
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be boolean")
    for key in POSITIVE:
        if not _is_number(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in NONNEGATIVE:
        if not _is_number(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key, minimum in INTEGER_MIN.items():
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key, choices in CHOICES.items():
        if config[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")
    if config["Lambda_TRT"] != 0.25 or isinstance(config["Lambda_TRT"], bool):
        raise ValueError("Lambda_TRT must be 0.25")
    if not _is_number(config["RingInResponseLimitFactor"]) or config["RingInResponseLimitFactor"] <= 1:
        raise ValueError("RingInResponseLimitFactor must be finite and greater than one")
    if config["CylBoundaryCondition"] != PROBLEM_DEFAULTS[problem]["CylBoundaryCondition"]:
        raise ValueError(
            f"{problem} requires CylBoundaryCondition="
            f"{PROBLEM_DEFAULTS[problem]['CylBoundaryCondition']!r}"
        )

    axes = (config["CylRadiusX_nm"], config["CylRadiusZ_nm"])
    if (axes[0] is None) != (axes[1] is None):
        raise ValueError("CylRadiusX_nm and CylRadiusZ_nm must be set together")
    if any(a is not None and (not _is_number(a) or a <= 0) for a in axes):
        raise ValueError("Cylinder semi-axes must be positive")
    if axes[0] is not None and problem != "Cylinder2D":
        raise ValueError("Elliptical semi-axes are only supported by Cylinder2D")
    if problem == "HemiSphereArrayQCM3D" and not config["GeometryFile"]:
        raise ValueError("HemiSphereArrayQCM3D requires GeometryFile")
    if problem == "Cylinder2D" and config["ReferenceMethod"] == "direct":
        raise ValueError("Direct reference requires a D3Q19 problem")

    if config["ExtrapolateCylinder3DForce"] and problem != "CylinderQCM3D":
        raise ValueError("ExtrapolateCylinder3DForce requires CylinderQCM3D")
    if config["ExtrapolateCylinder3DFields"] and (
        problem != "CylinderQCM3D" or config["FieldOutput"] == "none"
    ):
        raise ValueError("ExtrapolateCylinder3DFields requires CylinderQCM3D and field output")
    if config["ExtrapolateCylinder3DVolume"] and not config["ExtrapolateCylinder3DFields"]:
        raise ValueError("ExtrapolateCylinder3DVolume requires ExtrapolateCylinder3DFields")
    if config["ExtrapolateCylinder3DVolume"] and config["FieldOutput"] != "volume":
        raise ValueError("ExtrapolateCylinder3DVolume requires FieldOutput='volume'")
