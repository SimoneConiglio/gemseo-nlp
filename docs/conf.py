"""Sphinx configuration of the gemseo-nlp documentation.

Build: ``sphinx-build -W -b html docs docs/_build/html``.
Set ``GEMSEO_NLP_DOCS_OFFLINE=1`` to skip the intersphinx inventories
(cross-links to Python, NumPy and SciPy) when there is no network.
"""

from __future__ import annotations

import os
import shutil
from importlib.metadata import version as _version
from pathlib import Path

DOCS = Path(__file__).parent
ROOT = DOCS.parent
GENERATED = DOCS / "_generated"

project = "gemseo-nlp"
author = "Simone Coniglio"
copyright = "2026, Simone Coniglio"  # noqa: A001
release = _version("gemseo-nlp")
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "examples/*.md"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_google_docstring = True
napoleon_numpy_docstring = False

if os.environ.get("GEMSEO_NLP_DOCS_OFFLINE") != "1":
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3", None),
        "numpy": ("https://numpy.org/doc/stable", None),
        "scipy": ("https://docs.scipy.org/doc/scipy", None),
    }
# GEMSEO's documentation moved from gemseo.readthedocs.io to gemseo.org, which does
# not serve a Sphinx inventory at the usual locations: GEMSEO names are not linked.
# Types that autodoc cannot resolve (private GEMSEO classes, Pydantic internals).
nitpicky = False
suppress_warnings = ["myst.header"]

html_theme = "furo"
html_title = f"gemseo-nlp {release}"
html_theme_options = {
    "source_repository": "https://github.com/SimoneConiglio/gemseo-nlp",
    "source_branch": "main",
    "source_directory": "docs/",
}


# --------------------------------------------------------------- generation
def _settings_table(settings_class) -> str:
    """Markdown table of the settings a gemseo-nlp algorithm adds or changes.

    GEMSEO's common optimizer settings (``max_iter``, ``normalize_design_space``,
    ...) are listed only when gemseo-nlp changes their default.
    """
    from gemseo.algos.opt.base_gradient_based_algorithm_settings import (
        BaseGradientBasedAlgorithmSettings,
    )
    from gemseo.algos.opt.base_optimizer_settings import BaseOptimizerSettings

    base = {**BaseOptimizerSettings.model_fields,
            **BaseGradientBasedAlgorithmSettings.model_fields}
    lines = ["| Setting | Type | Default | Description |", "|---|---|---|---|"]
    for name, field in settings_class.model_fields.items():
        default = field.default
        if field.default_factory is not None:
            default = field.default_factory()
        if name in base:
            base_default = base[name].default
            if base[name].default_factory is not None:
                base_default = base[name].default_factory()
            if base_default == default:
                continue
            note = f" *(GEMSEO default: `{base_default!r}`)*"
        else:
            note = ""
        annotation = field.annotation
        if getattr(annotation, "__args__", None) is None and hasattr(annotation, "__name__"):
            annotation = annotation.__name__
        else:
            annotation = str(annotation)
        annotation = annotation.replace("typing.", "").replace("|", "\\|")
        description = " ".join((field.description or "").split()).replace("|", "\\|")
        lines.append(f"| `{name}` | `{annotation}` | `{default!r}` | {description}{note} |")
    return "\n".join(lines) + "\n"


def _generate(app) -> None:  # noqa: ARG001
    """Write settings tables and copy benchmark figures into docs/_generated."""
    from gemseo_nlp.settings import IPOPT_LM_Settings
    from gemseo_nlp.settings import TRUST_CONSTR_Settings
    from gemseo_nlp.settings import UNO_FILTERSQP_Settings
    from gemseo_nlp.settings import UNO_FUNNELSQP_Settings
    from gemseo_nlp.settings import UNO_IPM_Settings

    GENERATED.mkdir(exist_ok=True)
    for cls in (IPOPT_LM_Settings, UNO_FILTERSQP_Settings, UNO_FUNNELSQP_Settings,
                UNO_IPM_Settings, TRUST_CONSTR_Settings):
        (GENERATED / f"{cls.__name__}.md").write_text(_settings_table(cls))
    figures = GENERATED / "figures"
    figures.mkdir(exist_ok=True)
    for source in [*(ROOT / "benchmarks/results/report").glob("*.png"),
                   ROOT / "benchmarks/results/gemseo_benchmark/data_profile_HS.png"]:
        if source.exists():
            shutil.copy2(source, figures / source.name)


def setup(app):
    app.connect("builder-inited", _generate)
