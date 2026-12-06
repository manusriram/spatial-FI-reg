from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

MAIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MAIN))

RESULTS = MAIN / "results"
FIGURES = MAIN / "paper" / "figures"


def outdir(name: str) -> Path:
    p = RESULTS / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def environment():
    import ot
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pot": ot.__version__, "machine": platform.machine(), "system": platform.system(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


# json cannot encode NumPy scalars, arrays or bools; converting at dump time lets run records hold
# solver outputs without casting at every call site.
def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1, default=_default))


def run_record(res, prob, **extra):
    rec = res.summary()
    rec.update({"N": prob.grid.N, "d": prob.grid.d, "T": prob.T, "beta": prob.beta,
                "profile": prob.profile.describe(), "weighted": prob.weights is not None})
    rec.update(extra)
    return rec
