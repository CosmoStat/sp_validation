# 7-bin lens n(z): LSx v0.92 (L1–L5) + frostz dense SLR (M3–M4)

Canonical 7-bin lens redshift distributions for `config/unions_full_area_lsx_m34.yaml` (`full_area_m34`):

- **Bins 0–4 (LSx L1–L5):** identical to `../nz_v2.0.1_elais_n1/nz_lenses.txt` (photo-z stacks calibrated against DESI DR1 clustering).
- **Bins 5–6 (frostz M3–M4):** recommended dense SLR distributions (`M3` in `[0.55, 0.70]`, `M4` in `[0.70, 0.85]`) from the 2027-01-01 canonical 7-lens 3x2pt input bundle (`nz_lenses_7bin_20270101.txt`, SHA-256 `625929aef4a90c50cbcdd4544f44781eaa2cada3f626d62be572f06643f77f85`).

Format: 400 rows on the common UNIONS redshift grid `z = 0.005 .. 3.995` (`dz = 0.01`), 8 whitespace-separated columns (`z`, then bins 0–6).

Mean redshifts: `[0.1133, 0.2028, 0.2998, 0.3949, 0.4920, 0.6221, 0.7882]`.
