"""Define DiFfRG models in Python: hooks are traced symbolically and compiled to C++.

See `Model` for the declaration, `cpp` for raw C++ inside a hook and `DiFfRG.model.physics` for the
DiFfRG-specific functions (Litim threshold functions, distribution functions).
"""

from DiFfRG.model.escape import cpp
from DiFfRG.model.model import Model
from DiFfRG.model.trace import TraceError, supported_numpy_functions

__all__ = ["Model", "cpp", "TraceError", "supported_numpy_functions"]
