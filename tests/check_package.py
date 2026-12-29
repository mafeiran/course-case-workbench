import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def run(executable, operation, **arguments):
    payload = json.dumps({"operation":operation, "arguments":arguments})
    output = subprocess.run([executable, "run", "-"], input=payload, text=True,
                            capture_output=True, encoding="utf-8", timeout=120)
    if output.returncode:
        raise RuntimeError(output.stderr)
    return json.loads(output.stdout)


if __name__ == "__main__":
    executable = str(Path(sys.argv[1]).resolve())
    rng = np.random.default_rng(35)
    table = [{"x":x, "d":int(d), "y":x + 2*d + rng.normal(0,.1)}
             for x,d in zip(rng.normal(size=160), rng.binomial(1,.5,size=160))]
    forest = run(executable, "causal_forest", table=table, treatment="d", outcome="y",
                 features=["x"], trees=24, new_table=[{"x":.2}])
    assert abs(forest["sample_ate"]-2) < .6, forest
    xgb = run(executable, "experiment", table=table, features=["x"], target="y", task="regression",
              models=[{"name":"xgboost","params":{"n_estimators":4}}])
    assert len(xgb["models"][0]["predicted"]) == 40
    quantile = run(executable, "quantile", table=table, features=["x"], target="y", quantiles=[.5])
    assert "0.5" in quantile["quantiles"]
    print("Packaged scientific libraries OK")
