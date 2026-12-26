# Development image with more bells and whistles
FROM ghcr.io/cosmostat/shapepipe:develop

# liblapack-dev: cosmosis's MultiNest links -llapack, and the base image ships
# only the runtime liblapack.so.3 (no dev symlink). The gsl/cfitsio/fftw3 dev
# packages are what the CosmoSIS Standard Library's C sources compile against
# (they are the headers CSL's own CI installs); git is for cloning it.
RUN apt-get update -y --quiet --fix-missing && \
    apt-get dist-upgrade -y --quiet --fix-missing && \
    apt-get install -y --quiet \
        autoconf \
        automake \
        libtool \
        pkg-config \
        git \
        htop \
        npm \
        tmux \
        liblapack-dev \
        libgsl-dev \
        libcfitsio-dev \
        libfftw3-dev \
        perl \
        curl \
        ghostscript \
        swarp && \
    rm -rf /var/lib/apt/lists/* && \
    (command -v swarp >/dev/null || ln -sf "$(command -v SWarp)" /usr/local/bin/swarp) && \
    swarp --version

# TinyTeX pinned to a TeX Live year (frozen tlnet-final mirror); bump both once a year.
# The packages serve matplotlib's usetex figures; sfmath gives them sans-serif
# maths (`\usepackage[cm]{sfmath}`).
ENV TEXLIVE_YEAR=2025 \
    TINYTEX_VERSION=2026.02 \
    TINYTEX_DIR=/opt \
    PATH=/opt/.TinyTeX/bin/x86_64-linux:$PATH
RUN set -eux; \
    curl -fsSL https://yihui.org/tinytex/install-bin-unix.sh | sh; \
    tlmgr option sys_bin /usr/local/bin; \
    tlmgr option repository \
      "https://ftp.math.utah.edu/pub/tex/historic/systems/texlive/${TEXLIVE_YEAR}/tlnet-final/"; \
    tlmgr option docfiles 0; \
    tlmgr option srcfiles 0; \
    tlmgr install \
        type1cm \
        cm-super \
        dvipng \
        underscore \
        ulem \
        amsmath \
        amsfonts \
        geometry \
        sfmath \
        xcolor; \
    tlmgr path add; \
    latex --version >/dev/null; dvipng --version >/dev/null

# The base shapepipe image provides a uv-managed venv at /app/.venv (exported as
# VIRTUAL_ENV); install sp_validation's deps into that same venv rather than
# spawning a second one under /sp_validation.
ENV UV_PROJECT_ENVIRONMENT=/app/.venv
# $HOME is bind-mounted under apptainer, so uv would otherwise discover the
# host's managed CPythons -- including newer ones that satisfy requires-python
# -- and build a venv against an interpreter carrying none of this stack.
ENV UV_PYTHON=/app/.venv/bin/python \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /sp_validation

# uv.lock is the SSOT: `uv sync --frozen` installs exactly what it pins, so an
# image build can never silently re-resolve and drift a base-image version (the
# numpy-past-numba drift this lockfile exists to prevent). `--inexact` keeps the
# base image's ShapePipe stack (shapepipe, ngmix, galsim, …) — packages not in
# our lock — instead of pruning them. Copy the lock + manifest first so this
# layer caches independently of source edits. Extras: test (CI unit suite),
# narcissus (narcissus lightcone mock engine + ducc0/jaxbind/fitsio),
# workflow (mpi4py, CosmoSIS and the other rule-script runners), cloe (the CLOE
# JAX likelihood: jax, cloelib, cloerun). cs_util and a
# numba-safe numpy come straight from the lock.
COPY pyproject.toml uv.lock /sp_validation/

# cosmosis builds MPI-enabled polychord/multinest only when MPIFC is set: its
# setup.py exports MPIFC for conda builds only, and the sampler Makefiles gate on
# `which $(MPIFC)`. Absolute path, not a bare name: /opt/ompi/bin is not always on
# PATH, and a miss silently omits libchord_mpi.so while the install still succeeds,
# and `cosmosis --mpi` fails at load time -- which is how the pipeline runs, since
# the --smp pool is broken upstream. Must precede the sync that builds cosmosis.
ENV MPIFC=/opt/ompi/bin/mpif90

RUN uv sync --frozen --inexact --no-install-project \
    --extra test --extra narcissus --extra workflow --extra cloe

# The CosmoSIS Standard Library: the module files (camb interface, projection,
# 2pt likelihood, ...) the cosmo_inference pipelines name. The `workflow` extra
# above installs cosmosis itself; CSL is a separate tree of modules that is not
# on PyPI and has to be built against that install, so it is cloned and compiled
# here rather than left to each user (which is what the .ini templates used to
# assume, hard-coding one person's home directory).
#
# CSL_REF pins UNIONS-WL fork main: Sacha's four UNIONS commits reapplied
# on current upstream, including the scipy lpn fix.
ARG CSL_REPO=https://github.com/UNIONS-WL/cosmosis-standard-library.git
ARG CSL_REF=b7b1552a02ad9c39c9bb1e68e3f17213a8f740e1
ENV CSL_DIR=/opt/cosmosis-standard-library

# `python -m cosmosis.configure` emits the exports (COSMOSIS_SRC_DIR et al.)
# every CSL Makefile includes its compiler config from. Evaluated directly
# rather than through the `cosmosis-configure` wrapper: that wrapper's
# am-I-sourced probe reads unset zsh/ksh variables, which `set -u` turns into
# an error, and its `exit` then ends the sourcing shell with status 0 — make
# never runs and the layer still "succeeds". The trailing `test -f` keeps any
# such silent no-op loud.
#
# `make -C shear` rather than a bare `make`: the top-level target also descends
# into likelihood/, which builds the Planck, WMAP and ACT likelihoods -- large,
# data-dependent, and unused by any UNIONS pipeline. Everything our .ini
# templates reference is either pure Python (consistency, sample_S8, camb,
# load_nz_fits, photoz_bias, linear_alignment, add_intrinsic, shear_m_bias,
# xi_sys, 2pt_like -- no Makefile in those trees at all) or lives under shear/:
# `limber`, which project_2d.py links, and `cl_to_xi_nicaea`, whose
# nicaea_interface.so the 2pt_shear stage loads.
RUN bash -c 'set -eo pipefail; \
    export PATH=/app/.venv/bin:$PATH; \
    git clone --filter=blob:none "$CSL_REPO" "$CSL_DIR"; \
    cd "$CSL_DIR"; \
    git checkout --detach "$CSL_REF"; \
    cmds=$(python -m cosmosis.configure); \
    eval "$cmds"; \
    export GSL_INC=/usr/include GSL_LIB=/usr/lib/x86_64-linux-gnu; \
    export FFTW_INCLUDE_DIR=/usr/include FFTW_LIBRARY=/usr/lib/x86_64-linux-gnu; \
    make -C shear; \
    python -c "import ctypes; ctypes.CDLL(\"shear/cl_to_xi_nicaea/nicaea_interface.so\")"'

# OneCovariance: real-space xi_pm covariance driver (covariance.py + onecov/).
# pyproject.toml installs its compiled `levin` extension and Python deps into
# /app/.venv; this clone places the driver itself at a fixed path in the image.
ARG ONECOV_REPO=https://github.com/rreischke/OneCovariance.git
ARG ONECOV_REF=c8755d6de43aadaa1cd4fe132ecf1c1d534e61f8
ENV ONECOV_DIR=/opt/OneCovariance
RUN git clone --filter=blob:none "$ONECOV_REPO" "$ONECOV_DIR" && \
    git -C "$ONECOV_DIR" checkout --detach "$ONECOV_REF" && \
    test -f "$ONECOV_DIR/covariance.py"

# cailmdaley/narcissus: survey-conditioned forward-modeling and image-simulation library.
# Installed with --no-deps into /app/.venv because galsim and shapepipe come from
# the base image and the remaining Python deps live in uv.lock above.
ARG NARCISSUS_REPO=https://github.com/cailmdaley/narcissus.git
ARG NARCISSUS_REF=241f89e3c1d460efc0cf1139fbc057de43b1f0e3
RUN uv pip install --no-deps "git+${NARCISSUS_REPO}@${NARCISSUS_REF}" && \
    /app/.venv/bin/python -c "import narcissus.images.five_band.pipeline, narcissus.images.injection, narcissus.survey.surveys.unions_conditions"

# Install sp_validation itself (editable) into the same venv; deps are already
# satisfied by the sync above.
COPY . /sp_validation
RUN uv pip install --no-deps -e .

# The CosmoPower-JAX networks of the CLOE theory, checked against their pins,
# into cloelib's data directory (cloelib would otherwise fetch moved bytes).
RUN /app/.venv/bin/python -m sp_validation.cloe.networks
