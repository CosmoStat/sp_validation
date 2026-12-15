# UNIONS 3x2pt Estimator Comparison (Wave 4)

Apples-to-apples synthetic 3x2pt comparison of **real-space $\xi_\pm + \gamma_t + w$**, **harmonic pseudo-$C_\ell$ (Master bandpowers on the patchy UNIONS mask)**, **real-space-derived bandpowers (KiDS-1000 / Becker & Rozo 2016)**, and **logarithmic COSEBIs ($E_n, B_n$, Schneider et al. 2010)** on the shared UNIONS v2.0.0 4-bin source × LSx v0.92 5-bin lens setup.

## Reproducing

1. **Precompute exact curved-sky spin-0 / spin-0×2 / spin-2 mode-coupling matrices and `healpy` pure-E MC audit** (requires `healpy`):
   ```bash
   /Users/midna/Documents/work/unions_3x2pt/.venv/bin/python \
       papers/tomographic/3x2pt/theory/estimator_comparison/eb_purity_and_masks.py
   ```
2. **Run the 16-estimator Fisher + 2-mode Baryonic PCA + Blue-IA + 20 full nonlinear MAP cross-checks** (requires `pyccl` + `camb`):
   ```bash
   /Users/midna/Documents/work/unions_forecasts/.venv/bin/python \
       papers/tomographic/3x2pt/theory/estimator_comparison/run_estimator_comparison.py
   ```
3. **Generate diagnostic figures and run unit tests**:
   ```bash
   /Users/midna/Documents/work/unions_forecasts/.venv/bin/python \
       papers/tomographic/3x2pt/theory/estimator_comparison/plot_estimator_comparison.py
   /Users/midna/Documents/work/unions_3x2pt/.venv/bin/pytest -v \
       papers/tomographic/3x2pt/theory/estimator_comparison/test_estimator_comparison.py
   ```

## Headline Findings

1. **Patchy-mask $E/B$ purity:** On the patchy UNIONS mask (12% CFIS tile/star holes + NGC/SGC lobes), raw pseudo-$C_\ell$ $E \to B$ leakage at $\ell=100$ jumps 4.1× over an equal-area cap (8.05% vs 1.97%; verified to 0.994× by `healpy` MC), leaving 0.62% residual Master-decoupled B-mode variance. C2 apodizing ($0.5^\circ$) around the holes **backfires**: it drops $f_{\rm sky,eff}$ by 7.6% (`4807 -> 4439 deg²`), cuts FoM by 4.3%, and worsens mid-$\ell$ leakage to 10.94%. Real-space bandpowers and COSEBIs have **exact zero mask leakage**; COSEBIs achieve $<10^{-12}$ continuous $E/B$ leakage (requiring $N_\theta \ge 400$ fine log-$\theta$ bins to keep discrete binning leakage $<0.1\text{--}1\%$).
2. **Scale-cut sharpness & $S_8$ FoM:** `COSEBIs_5_RS` ($E_1\dots E_5$ on $[2.5', 250']$ + real-space $w/\gamma_t$ at $R_{\min}=6\,\text{Mpc}/h$) beats the Wave 1 real-space baseline `RS_W1` in $\sigma(S_8)$ (`0.0177` vs `0.0181`, $-2.2\%$) with less than half the data vector (`N=199` vs `449`) and exact $E/B$ purity; $n=1\dots 5$ saturates $>99\%$ of cosmic-shear information (`COSEBIs_8_RS`: `0.0176`). `PseudoCl_l1500` has razor-sharp $\ell$-space localization (only 2.0% kernel weight above $\ell=1500$ vs 80.9% for `RS_W1`), cutting nonlinear MAP `FLAMINGO_strong` bias by 30% (`-1.08σ` vs `-1.54σ`) at matched $\sigma(S_8) = 0.0183$.
3. **2-mode Baryonic PCA penalty & Blue-IA zero-crossing:** Neither COSEBIs nor harmonic bandpowers reduce the 2-mode PCA $\sigma(S_8)$ penalty (`+70.8%` `RS_W1`, `+73.0%` `COSEBIs_5_RS`, `+84.1%` `PseudoCl_l1500`, `+113.6%` `RealBP_l1500`) because `FLAMINGO_strong` suppresses $P(k)$ already at $k \sim 0.25\,h/\text{Mpc}$. Likewise, the UNIONS blue-source IA size zero-crossing stealth bias is **100% estimator-invariant** (`+0.89σ` to `+0.95σ` Fisher; `+0.98σ` to `+1.29σ` nonlinear MAP across all four flagships under NLA-$z$) because it is a redshift-tomographic effect, not an angular/harmonic scale effect.
