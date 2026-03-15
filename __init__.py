import importlib.util
import importlib.metadata
import warnings
from .common import *
from .build_engine import build_tensorrt_engine


__all__ = [
    'cuda_call',
    'check_cuda_err',
    'GiB',
    'build_tensorrt_engine',
]


def is_installed(package):
    try:
        dist = importlib.metadata.distribution(package)
    except importlib.metadata.PackageNotFoundError:
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            return False

        return spec is not None

    return dist is not None


INSTALLED = is_installed('torch')
if not INSTALLED:
    warnings.warn('torch is not installed, the tensorrt_module will not be initialized', category=UserWarning)
else:
    from .tensorrt_module import TRTModule
    __all__.append('TRTModule')