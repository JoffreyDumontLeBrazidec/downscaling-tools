"""No top-level folder of this repository may carry the name of a third-party package that the stack imports.

``distributed/`` (renamed ``ds_distributed/`` on 2026-12-16) made xarray believe that dask's ``distributed`` was
installed: netCDF writes then failed with an AttributeError on newer xarray.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAKEN = ("distributed", "dask", "xarray", "numpy", "scipy", "torch", "zarr", "pandas", "yaml", "netCDF4")


def test_no_top_level_folder_shadows_a_library():
    # a folder left with only __pycache__ after a pull still imports as a namespace package: it counts too
    found = [n for n in TAKEN if (ROOT / n).is_dir()]
    assert found == [], f"move these folders aside: {[str(ROOT / n) for n in found]}"
