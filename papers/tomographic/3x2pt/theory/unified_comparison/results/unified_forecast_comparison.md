# Unified UNIONS 3x2pt Forecast Comparison vs Planck CMB & DES Y6

All 2D contours are centered on the shared Planck 2018 fiducial cosmology ($\Omega_m = 0.3153$, $S_8 = 0.8317$).

## 1. Flat $\Lambda$CDM Precision Ladder

| Configuration | Group | $\sigma(S_8)$ | $\sigma(\Omega_m)$ | $\mathrm{FoM}(\Omega_m, S_8)$ | $r(\Omega_m, S_8)$ | Spec / Notes |
|---|---|---:|---:|---:|---:|---|
| Planck PR4 CMB (HiLLiPoP + lensing) | `benchmark` | 0.0100 | 0.0061 | 32,578 | +0.86 | Published PR4 TT+TE+EE+lowE+PR4 lensing (Tristram+24, A&A 682, A37) |
| Planck 2018/PR4 CMB (+lensing, Fisher) | `benchmark` | 0.0112 | 0.0067 | 26,362 | +0.86 | Matched CAMB Fisher: Chen+19 TTTEEE+lowE + 2.5% PR4 lensing |
| Planck 2018 CMB (TT+TE+EE+lensing) | `benchmark` | 0.0130 | 0.0073 | 20,942 | +0.86 | Published Planck 2018 VI Table 2 (Plik TT,TE,EE+lowE+lensing) |
| Planck 2018 primary (TT+TE+EE, no lens) | `benchmark` | 0.0165 | 0.0084 | 17,539 | +0.91 | Matched CAMB Fisher: Chen+19 TTTEEE+lowE (matches Planck18 VI 0.016/0.0084) |
| DES Y6-like 3x2pt (matched Fisher) | `benchmark` | 0.0117 | 0.0192 | 5,210 | -0.52 | 4500 deg^2, n_eff=8.0, 6 MagLim-like lenses, HMCode2020 + NLA |
| DES Y6 3x2pt (published, lin. bias + TATT) | `benchmark` | 0.0120 | 0.0255 | 3,708 | -0.47 | Published DES Y6 3x2pt (arXiv:2601.14559 Tab. IV; FoM_sig8_Om=3907) |
| KiDS-Legacy-like 3x2pt (matched Fisher) | `benchmark` | 0.0135 | 0.0361 | 2,246 | -0.41 | 1347 deg^2 shear (n_eff=8.8), 750 deg^2 BOSS/2dFLenS lenses, HMCode2020 |
| UNIONS 3x2pt (LSx, R_min=6 EFT+HMCode) | `unions_hmcode` | 0.0153 | 0.0220 | 3,087 | -0.26 | 4099 deg^2 LSx 5-bin, R_min=6 Mpc/h 1-loop coev EFT, HMCode2020, NLA |
| UNIONS 3x2pt (frostz DeepOpt, R_min=6 EFT) | `unions_hmcode` | 0.0117 | 0.0167 | 5,172 | -0.14 | 4582 deg^2 frostz 5-bin (0.2<z<0.85), R_min=6 Mpc/h EFT, HMCode2020 |
| UNIONS 3x2pt + AMICO Clusters (N+WL+w_cg) | `unions_hmcode` | 0.0149 | 0.0150 | 4,995 | -0.44 | LSx+frostz 6-bin (k_max=0.10) + AMICO lambda>=20, free 3-param b_sel |
| UNIONS 3x2pt + 3D Full-Shape (LSx + high-z) | `unions_hmcode` | 0.0132 | 0.0108 | 7,060 | -0.12 | 2D shear+GGL + 3D P_0,2,4 (LSx + high-z sigma_NMAD=0.01), zero double-count |
| UNIONS 3x2pt + Peaks & Wavelets (frostz, Balrog18) | `unions_hmcode` | 0.0100 | 0.0154 | 6,515 | -0.12 | frostz R_min=6 EFT + HMCode + Cheb-1 IA + peaks+wavelets (Balrog18, audited) |
| UNIONS 6x2pt (frostz + PR4/ACT/SPT CMB lens) | `unions_hmcode` | 0.0096 | 0.0108 | 10,648 | +0.42 | frostz R_min=6 EFT + PR4 kappa-g/gamma + 3-patch PR4+ACT+SPT kappa-kappa |
| UNIONS 6x2pt (full-footprint LSx + PR4/ACT/SPT) | `unions_hmcode` | 0.0096 | 0.0092 | 12,135 | +0.35 | LSx R_min=6 EFT + PR4 in-footprint + out-of-UNIONS LSx x PR4/ACT/SPT |
| UNIONS 3x2pt + 2-mode Baryonic PCA (LSx) | `unions_pca2` | 0.0258 | 0.0288 | 1,736 | -0.63 | LSx R_min=6 EFT + 2-mode baryonic PCA (<0.23 sigma bias on FLAMINGO-strong) |
| UNIONS 3x2pt + 2-mode Baryonic PCA (frostz) | `unions_pca2` | 0.0216 | 0.0230 | 2,587 | -0.62 | frostz R_min=6 EFT + 2-mode baryonic PCA (<0.31 sigma bias on FLAMINGO-strong) |
| UNIONS PCA2 + Peaks & Wavelets (LSx, Balrog18) | `unions_pca2` | 0.0187 | 0.0222 | 2,649 | -0.42 | LSx PCA2+Cheb-1 + peaks+wavelets (Balrog18, post-Wave-3-audit shape noise) |
| UNIONS PCA2 + Peaks & Wavelets (frostz, Balrog18) | `unions_pca2` | 0.0166 | 0.0181 | 3,768 | -0.47 | frostz PCA2+Cheb-1 + peaks+wavelets (Balrog18, post-Wave-3-audit) |
| UNIONS 6x2pt + PCA2 (frostz + PR4/ACT/SPT) | `unions_pca2` | 0.0176 | 0.0119 | 5,725 | +0.55 | frostz PCA2_EFT_R6 + 6x2pt CMB lensing (-50% PCA2 S_8 penalty; -0.01 sigma bias) |
| UNIONS 6x2pt + PCA2 (full LSx + PR4/ACT/SPT) | `unions_pca2` | 0.0173 | 0.0102 | 6,623 | +0.52 | full-LSx PCA2_EFT_R6 + 6x2pt CMB lensing (matches 3x2pt HMCode precision!) |

## 2. Dynamic Dark Energy $(w_0, w_a)$

| Configuration | Regime | $\sigma(w_0)$ | $\sigma(w_a)$ | DETF $\mathrm{FoM}(w_0, w_a)$ | $r(w_0, w_a)$ |
|---|---|---:|---:|---:|---:|
| UNIONS 2D 3x2pt alone | `standalone` | 0.405 | 1.623 | 2.99 | -0.861 |
| KiDS-Legacy-like 2D alone | `standalone` | 0.487 | 1.562 | 2.21 | -0.803 |
| DES Y6-like 2D 3x2pt alone | `standalone` | 0.390 | 1.540 | 3.77 | -0.898 |
| UNIONS Joint 2D+3D alone | `standalone` | 0.261 | 1.154 | 8.35 | -0.917 |
| Planck 2018 + DESI DR2 BAO | `plus_planck_desi` | 0.091 | 0.304 | 121.41 | -0.954 |
| KiDS-Legacy-like + Planck + DESI DR2 | `plus_planck_desi` | 0.085 | 0.268 | 150.98 | -0.957 |
| DES Y6-like + Planck + DESI DR2 | `plus_planck_desi` | 0.084 | 0.264 | 155.11 | -0.957 |
| UNIONS Joint + Planck + DESI DR2 (29% ov.) | `plus_planck_desi` | 0.086 | 0.275 | 147.45 | -0.958 |
| UNIONS Joint + Planck + DESI DR2 (indep.) | `plus_planck_desi` | 0.082 | 0.261 | 159.66 | -0.957 |

## 3. Neutrino Mass $\sum m_\nu$ ($\Lambda$CDM + $\sum m_\nu$)

| Configuration | Regime | $\sigma(\sum m_\nu)$ [meV] | $\sigma(S_8)$ |
|---|---|---:|---:|
| Planck (prim.) + DESI DR2 | `primary_cmb` | 268.3 | 0.0785 |
| UNIONS 2D + Planck + DESI DR2 | `primary_cmb` | 61.6 | 0.0145 |
| UNIONS 2D+3D + Pl + DESI (ov.) | `primary_cmb` | 59.1 | 0.0136 |
| UNIONS 2D+3D + Pl + DESI DR2 | `primary_cmb` | 58.3 | 0.0136 |
| KiDS-Legacy-like + Pl + DESI | `primary_cmb` | 57.1 | 0.0129 |
| DES Y6-like + Pl + DESI DR2 | `primary_cmb` | 51.3 | 0.0104 |
| Planck (+lens) + DESI DR2 | `with_cmb_lensing` | 44.8 | 0.0106 |
| UNIONS 2D+3D + Pl(+lens) + DESI | `with_cmb_lensing` | 41.0 | 0.0083 |

## 4. Modified Gravity $(\mu_0, \Sigma_0)$

| Configuration | Regime | $\sigma(\mu_0)$ | $\sigma(\Sigma_0)$ | $\mathrm{FoM}(\mu_0, \Sigma_0)$ | $r(\mu_0, \Sigma_0)$ |
|---|---|---:|---:|---:|---:|
| DES Y6-like 2D alone | `self_contained` | 1.4725 | 0.2029 | 5.7 | -0.807 |
| UNIONS Joint 2D+3D alone | `self_contained` | 0.2768 | 0.0797 | 56.2 | +0.590 |
| DES Y6-like 2D + Planck | `self_contained` | 1.4702 | 0.1702 | 19.0 | -0.978 |
| UNIONS Joint + Planck | `self_contained` | 0.1426 | 0.0402 | 182.9 | -0.299 |
| KiDS-Legacy-like + Pl + DESI BAO+RSD | `desi_rsd_parity` | 0.0960 | 0.0329 | 317.3 | -0.033 |
| UNIONS Joint + Pl + DESI BAO+RSD (29% ov.) | `desi_rsd_parity` | 0.0907 | 0.0333 | 331.9 | -0.060 |
| UNIONS Joint + Pl + DESI BAO+RSD | `desi_rsd_parity` | 0.0833 | 0.0325 | 369.6 | -0.022 |
| DES Y6-like + Pl + DESI BAO+RSD | `desi_rsd_parity` | 0.0958 | 0.0261 | 400.6 | -0.080 |
