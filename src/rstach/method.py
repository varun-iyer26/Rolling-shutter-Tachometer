"""The plug-in point for the estimator.

An estimator is any object with

    name: str
    version: str
    def estimate(self, video: VideoData, cfg: dict, log=print) -> list[Window]

It receives a `VideoData` (data.py) and nothing else: no gyro, no eRPM, no file paths. It must
return one `Window` per analyzed time span, including spans it declines to call (called=False,
why="..."). Windows must not overlap, because the null tests treat them as separate.

To use another method without editing this package:

    rstach run flights --method /path/to/my_method.py:MyEstimator
"""

import hashlib
import importlib
import importlib.util
import inspect
import os
import sys

from .errors import StopRun

BUILTIN = {"path": "rstach.path:PathTracker", "glrt": "rstach.glrt:BlindGLRT"}


def load(spec):
    """Create an estimator.

    Parameters
    ----------
    spec : str
        'path', 'glrt', 'module:Class' or '/path/file.py:Class'.

    Returns
    -------
    object
        The estimator, with the hash of its source file in `source_sha256`.
    """
    spec = BUILTIN.get(spec, spec)
    module_name, _, class_name = spec.rpartition(":")
    if not module_name:
        raise StopRun(f"unknown method {spec!r}: use 'path', 'glrt' or /path/file.py:Class")
    if module_name.endswith(".py"):
        if not os.path.isfile(module_name):
            raise StopRun(f"no such file: {module_name}")
        module = _load_file(os.path.abspath(module_name))
    else:
        module = importlib.import_module(module_name)
    if not hasattr(module, class_name):
        raise StopRun(f"{module_name} has no class {class_name}")
    estimator = getattr(module, class_name)()
    for attribute in ("name", "version", "estimate"):
        if not hasattr(estimator, attribute):
            raise TypeError(f"{spec} has no attribute {attribute}")
    with open(inspect.getsourcefile(type(estimator)), "rb") as f:
        estimator.source_sha256 = hashlib.sha256(f.read()).hexdigest()
    return estimator


def _load_file(path):
    """Import a Python file; modules beside it can be imported by it."""
    sys.path.insert(0, os.path.dirname(path))
    name = "rstach_plugin_" + os.path.basename(path)[:-3]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
