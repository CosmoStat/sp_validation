"""Engine validation: hat basis vs direct CCL NLA, reference sigma(S8), partition closure."""
import json, time
import numpy as np, pyccl as ccl
from pahia_engine import *
from scenarios import *

inp = load_inputs(); B = Basis(inp)
out = {}
# 1. hat basis reproduces constant-A NLA from CCL directly
cos = cosmology(FID_COSMO); P = B.pieces(FID_COSMO, [0]*5, [0]*4)
ones = np.ones(len(ZK))
errs = []
for j in range(4):
    nz = inp["sources"][j]["nz"]
    tG = ccl.WeakLensingTracer(cos, dndz=(ZF, nz))
    zt = np.where(ZF <= 2.5, 1.0, 0.0)
    tI = ccl.WeakLensingTracer(cos, dndz=(ZF, nz), has_shear=False, ia_bias=(ZF, zt), use_A_ia=True)
    gi = ccl.angular_cl(cos, tG, tI, B.ell); ii = ccl.angular_cl(cos, tI, tI, B.ell)
    errs.append([float(np.max(np.abs(ones @ P["GI"][j, j] / gi - 1))),
                 float(np.max(np.abs(np.einsum("k,q,kqe->e", ones, ones, P["II"][j, j]) / ii - 1)))])
out["hat_basis_max_frac_err_GI_II"] = errs
print("hat basis frac err (GI, II):", errs)

T = TRUTHS["C0_closure_nla"]
for fam, nm in [(("gg", "gl", "ll"), "3x2pt"), (("ll",), "shear")]:
    cfg = Config("pooled", part_pooled(), lenses_default(), families=fam)
    sv = Survey(inp, B, cfg); fc = Forecast(inp, B, sv)
    t = time.time()
    r = fc.run(model_pooled_nla(), sv.ia_coeffs(truth_amp(T)))
    print(nm, "pooled NLA closure: sigma_S8 %.5f bias %.3f sigma chi2 %.2e n=%d (%.1fs)" % (r["sigma_S8"], r["bias_S8_sigma"], r["chi2"], sv.n, time.time() - t))
    out[f"pooled_nla_{nm}"] = dict(sigma_S8=r["sigma_S8"], bias=r["bias_S8_sigma"], chi2=r["chi2"], n=sv.n, sigma_Om=r["sigma"]["Omega_m"])
    # closure: colour+size partition, one shared NLA amplitude -> identical sigma(S8)
    cfg2 = Config("split", part_colour(size_split=True), lenses_default(), families=fam)
    sv2 = Survey(inp, B, cfg2); fc2 = Forecast(inp, B, sv2)
    r2 = fc2.run(model_pooled_nla(), sv2.ia_coeffs(truth_amp(T)))
    print(nm, "split-closure: sigma_S8 %.5f bias %.3f chi2 %.2e n=%d" % (r2["sigma_S8"], r2["bias_S8_sigma"], r2["chi2"], sv2.n))
    out[f"split_closure_{nm}"] = dict(sigma_S8=r2["sigma_S8"], bias=r2["bias_S8_sigma"], chi2=r2["chi2"])
json.dump(out, open("results/validation.json", "w"), indent=1)
