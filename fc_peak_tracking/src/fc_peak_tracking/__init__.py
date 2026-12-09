"""PG-RPT: physics-constrained global redox peak tracking for Fc/Fc+ CV data.

See ``README.md`` and the algorithm specification for scope and limits.
"""
__version__ = "0.1.0"

from .config import Config, ConfigError, load_config          # noqa: F401
from .models import CVTrace, LocalResult, SampleMeta           # noqa: F401
from .workflow import analyze_cv, finalize_assignment, track_family  # noqa: F401

__all__ = ["__version__", "Config", "ConfigError", "load_config", "CVTrace", "SampleMeta",
           "LocalResult", "analyze_cv", "track_family", "finalize_assignment"]
