"""
Sequence preprocessing modules for HIV-ESM2-EnhancedResearch.
"""

import importlib

_SEQUENCE_EXPORTS = (
    "BenchmarkPreprocessingPipeline",
    "EnhancedPreprocessingPipeline",
)

_UNIFIED_EXPORTS = (
    "HXB2_PROTEASE",
    "HXB2_RT_FULL",
    "CANONICAL_LENGTHS",
    "State",
    "PositionCall",
    "InsertionRecord",
    "PreprocessedIsolate",
    "canonicalize_mixture",
    "parse_t69_insertion",
    "reconstruct_and_map_isolate",
    "validate_isolate_mapping",
    "compute_connected_components",
    "deduplicate_tdf_records",
)

_SUBMODULES = (
    "sequence_preprocessing",
    "unified_preprocessing",
)

__all__ = list(_SEQUENCE_EXPORTS) + list(_UNIFIED_EXPORTS)


def __getattr__(name: str):
    """Lazily import preprocessing submodules and public symbols on first access."""
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name in _UNIFIED_EXPORTS:
        mod = importlib.import_module(".unified_preprocessing", __name__)
        return getattr(mod, name)
    if name in _SEQUENCE_EXPORTS:
        mod = importlib.import_module(".sequence_preprocessing", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals().keys()) + __all__ + list(_SUBMODULES))
