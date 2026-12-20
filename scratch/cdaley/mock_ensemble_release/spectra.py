"""Solve and cache the seed-independent shell spectra every mock reads."""

from settings import ROOT, glass_config

from sp_validation.mocks.painted import prepare_lensing_spectra

if __name__ == "__main__":
    _, shells, spectra, path = prepare_lensing_spectra(
        glass_config(), ROOT / "cache", workers=150
    )
    print(path, len(shells), "shells, residual", spectra["solver_residual"])
