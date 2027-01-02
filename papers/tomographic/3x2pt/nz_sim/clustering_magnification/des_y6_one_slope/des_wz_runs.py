import numpy as np
RUNS = {
    "des-boss": dict(edges=np.round(np.arange(0.05, 1.10 + 1e-9, 0.05), 4), eta=20,
                     tracers=["LOWZ", "CMASS", "LRG", "ELG"], des=True),
    "des-boss-shift": dict(edges=np.round(np.arange(0.06, 1.11 + 1e-9, 0.05), 4), eta=20,
                           tracers=["LOWZ", "CMASS", "LRG", "ELG"], des=True),
    "des-qso": dict(edges=np.round(np.arange(0.8, 2.2 + 1e-9, 0.1), 4), eta=20,
                    tracers=["QSO"], des=True),
    "unions-desi": dict(des=False, slices={"BGS_BRIGHT": (0.05, 0.40, 0.05),
                                           "LRG": (0.40, 0.80, 0.05),
                                           "ELG_LOPnotqso": (0.80, 1.60, 0.05),
                                           "QSO": (1.60, 3.00, 0.10)}),
    # variants fixed 5 Dec after the unions-desi result, before running them:
    # LRG carries 0.8-1.1 instead of ELG; and the recipe's slices on DES's 1.5-5 Mpc
    "unions-desi-lrg11": dict(des=False, slices={"BGS_BRIGHT": (0.05, 0.40, 0.05),
                                                 "LRG": (0.40, 1.10, 0.05),
                                                 "ELG_LOPnotqso": (1.10, 1.60, 0.05),
                                                 "QSO": (1.60, 3.00, 0.10)}),
    # Calum, 7 Dec: LSx v0.92's ten zsed shells as the low-z reference, in DES's configuration
    "des-lsx": dict(edges=np.round(np.arange(0.05, 0.55 + 1e-9, 0.05), 4), eta=5,
                    tracers=["LSX"], des=True),
    "unions-desi-desscales": dict(des=False, des_scales=True,
                                  slices={"BGS_BRIGHT": (0.05, 0.40, 0.05),
                                          "LRG": (0.40, 0.80, 0.05),
                                          "ELG_LOPnotqso": (0.80, 1.60, 0.05),
                                          "QSO": (1.60, 3.00, 0.10)}),
}
