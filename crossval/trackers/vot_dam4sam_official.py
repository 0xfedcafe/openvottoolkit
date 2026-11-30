"""Runs the VOT wrapper published with DAM4SAM, unchanged, against the current toolkit.

Used only to check vot_dam4sam.py against it. The published wrapper reads its
configuration from the DAM4SAM folder and imports a region API that toolkit 0.9 no longer
has, so this loads the shim and changes into that folder first.
"""
import importlib.util
import os
import runpy
from pathlib import Path

import vot_legacy  # noqa: F401

spec = importlib.util.find_spec("dam4sam_tracker")
assert spec is not None and spec.origin is not None, "DAM4SAM is not on the path"
os.chdir(Path(spec.origin).parent)
runpy.run_module("vot_wrapper_dam4sam", run_name="__main__")
