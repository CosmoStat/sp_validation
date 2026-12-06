"""Rule cv_additive_bias: additive bias (c1, c2) and its errors per version."""

import json

from cv_runner import _unbuffer_streams, make_cv, verify_outputs

_unbuffer_streams()
cv = make_cv(snakemake)
additive_bias = cv.calculate_additive_bias()
with open(snakemake.output["additive_bias"], "w") as f:
    json.dump(additive_bias, f, indent=2)
verify_outputs(snakemake)
