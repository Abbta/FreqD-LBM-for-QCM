"""Result files: one-row result table (.txt), run record (.cfg) and field NPZs.

The .txt and .cfg layouts follow the original solver so that existing study
scripts keep working; their file name is ``<fname0>_<timestamp>``.
"""

import configparser
import datetime
from pathlib import Path

import numpy as np

# Columns 'iavg'.. 'in' and the three parameter columns are sweep metadata from
# the original multi-case solver; one configuration is one case, so indices are 0.
TABLE_PARAMETERS = {
    "Cylinder2D": ("RCyl_nm", "CylBoxWidth_nm", "CylBoxHeight_nm"),
    "CylinderQCM3D": ("RCyl_nm", "HCyl_nm", "CylBoxWidth_nm"),
    "HemiSphereArrayQCM3D": ("GeometryFile", "CylBoxWidth_nm", "CylBoxHeight_nm"),
}


def result_path(config):
    folder = Path(config["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H_%M_%S")
    return Path(f"{config['folder']}/{config['fname0']}_{stamp}.txt")


def write_table(path, record):
    problem = record["ProblemType"]
    parameters = TABLE_PARAMETERS[problem]
    if problem == "Cylinder2D":
        value = record["CylinderForcePerLengthXOnCylinderByLiquid_LBM"]
        names = ("CylinderForcePerLengthXOnCylinderByLiquid_LBM_Re",
                 "CylinderForcePerLengthXOnCylinderByLiquid_LBM_Im")
    else:
        value = record["Dfcbyn_Extrapol"]
        names = ("Dfbyn", "DGbyn")
    columns = {"iavg": 0, **{f"i{p}": 0 for p in parameters}, "in": 0,
               **{p: record[p] for p in parameters}, "n": record["n"],
               names[0]: value.real, names[1]: value.imag,
               "nNodes": record["nNodes"], "steps": record["steps"],
               "tbytRI": np.round(record["tbytRI"], 1), "CompTimeMins": record["CompTimeMins"],
               "ProblemFlag": record["ProblemFlag"], "CoverageTrue": record["CoverageTrue"],
               "Dfratio_Ref": record["Dfratio_Ref"], "Dx_nm": record["Dx_nm"]}
    with open(path, "w") as handle:
        handle.write("".join(f"{k}\t" for k in columns) + "\n")
        handle.write("".join(f"{v}\t" for v in columns.values()) + "\n")


def write_record(path, record):
    """All scalar inputs, derived quantities and results as ``[Main] key = value``."""
    parser = configparser.RawConfigParser()
    parser.optionxform = str
    parser["Main"] = {k: str(v) for k, v in record.items()
                      if v is None or isinstance(v, (str, bool, int, float, complex, np.number))}
    with open(path.with_suffix(".cfg"), "w") as handle:
        parser.write(handle)


def save_npz(config, name, **arrays):
    np.savez_compressed(f"{config['folder']}/{name}", **arrays)


def centred_nm(count, dx_nm):
    return (np.arange(count) - (count - 1) / 2.0) * dx_nm


