# Installation

Everything installs with **pip**; neither conda nor Anaconda is needed.

## The plugin and the Uno solvers

```bash
pip install "gemseo-nlp[uno]"    # from a clone: pip install -e ".[uno]"
```

This installs GEMSEO (≥ 6.3, < 7), SciPy and [unopy](https://pypi.org/project/unopy/).
unopy has wheels for Linux, macOS and Windows, CPython 3.10–3.14. That is enough for
`UNO_IPM`, `UNO_FILTERSQP`, `UNO_FUNNELSQP` and `TRUST_CONSTR`.

GEMSEO finds the algorithms through the `gemseo_plugins` entry point, so nothing has to
be imported:

```python
from gemseo import get_available_opt_algorithms

assert "IPOPT_LM" in get_available_opt_algorithms()
```

## IPOPT (cyipopt) without conda

`IPOPT_LM` needs [cyipopt](https://github.com/mechmotum/cyipopt). PyPI has cyipopt only
as source code: there are no wheels, and no IPOPT binaries. So install the IPOPT
library itself first, then let pip compile cyipopt against it with
`pip install "gemseo-nlp[ipopt]"`. All three routes below are tested in continuous
integration.

### Linux (Debian, Ubuntu)

```bash
sudo apt-get install coinor-libipopt-dev liblapack-dev libblas-dev pkg-config
pip install "gemseo-nlp[ipopt,uno]"
```

The distribution package is IPOPT 3.11.9 on Ubuntu 24.04. A newer IPOPT can be built
from source with [coinbrew](https://github.com/coin-or/coinbrew) and found through
`PKG_CONFIG_PATH`.

### macOS

```bash
brew install ipopt pkg-config
pip install "gemseo-nlp[ipopt,uno]"
```

Homebrew provides IPOPT 3.14.

### Windows

1. Download `Ipopt-<version>-win64-msvs2022-md.zip` from the
   [COIN-OR IPOPT releases](https://github.com/coin-or/Ipopt/releases) and unzip it.
2. Install the Microsoft C++ Build Tools, which pip needs to compile cyipopt.
3. Point `IPOPTWINDIR` to the unzipped folder, the one that contains `bin`, `include`
   and `lib`, then install:

   ```bat
   set IPOPTWINDIR=C:\path\to\Ipopt-3.14.20-win64-msvs2022-md
   pip install "gemseo-nlp[ipopt,uno]"
   ```

4. Keep `IPOPTWINDIR` set when you run your code.

Since Python 3.8, Windows does not use `PATH` to find the DLLs an extension module
depends on. gemseo-nlp registers `%IPOPTWINDIR%\bin` with {func}`os.add_dll_directory`
before importing cyipopt. To use cyipopt directly in the same process, import it with
{func}`gemseo_nlp.ipopt.import_cyipopt`.

### Optional: HSL linear solvers

IPOPT's default sparse linear solver is MUMPS. The HSL solvers (MA27, MA57, MA97) are
often faster, but they need a separate licence from STFC. Once installed, select them
with `linear_solver="ma57"`.

## Checking the installation

```bash
python -c "from gemseo_nlp.ipopt import import_cyipopt; c = import_cyipopt(); print(c.IPOPT_VERSION)"
python -c "import unopy; print(unopy.current_uno_version())"
```

## Versions tested

| Component | Versions |
|---|---|
| Python | 3.10, 3.11, 3.12, 3.13 |
| GEMSEO | 6.3.3 |
| cyipopt | 1.8.0 |
| IPOPT | 3.11.9 (apt), 3.14.20 (Homebrew, COIN-OR Windows binaries) |
| unopy / Uno | 0.4.17 / 2.9.3 |
