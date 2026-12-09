"""
IAS-USA 2022 drug-resistance mutation (DRM) coordinate definitions and HXB2 reference
coordinate checks used by EXP-402 rare-mutation and residue-attention analyses.
"""

from typing import Dict, Set

from src.data.joint_dataset import HIV_PROTEASE_REFERENCE, HIV_RT_REFERENCE

# 1-indexed IAS-USA 2022 class-level DRM coordinates
PI_DRM_CLASS: Set[int] = {
    10, 11, 13, 16, 20, 23, 24, 30, 32, 33, 35, 36, 43, 46, 47, 48, 50,
    53, 54, 58, 60, 62, 66, 71, 73, 74, 76, 77, 82, 83, 84, 85, 88, 89, 90, 93,
}
NRTI_DRM_CLASS: Set[int] = {
    41, 62, 65, 67, 69, 70, 74, 75, 77, 115, 116, 118, 151, 184, 210, 215, 219,
}
NNRTI_DRM_CLASS: Set[int] = {
    98, 100, 101, 103, 106, 108, 138, 179, 181, 188, 190, 221, 225, 227, 230, 238,
}
PI_DRM_ALL: Set[int] = PI_DRM_CLASS
RT_DRM_ALL: Set[int] = NRTI_DRM_CLASS | NNRTI_DRM_CLASS

# 1-indexed drug-specific IAS-USA 2022 DRM coordinates
DRUG_SPECIFIC_DRMS: Dict[str, Set[int]] = {
    "ATV": {32, 33, 46, 47, 48, 50, 54, 82, 84, 88, 90},
    "DRV": {32, 33, 47, 50, 54, 76, 84, 89},
    "FPV": {32, 33, 46, 47, 50, 54, 76, 82, 84},
    "IDV": {32, 46, 47, 54, 76, 82, 84},
    "LPV": {32, 33, 46, 47, 48, 50, 54, 76, 82, 84},
    "NFV": {30, 46, 84, 88, 90},
    "SQV": {48, 54, 82, 84, 90},
    "TPV": {33, 47, 58, 74, 82, 83, 84},
    "ABC": {65, 74, 115, 184},
    "AZT": {41, 67, 70, 210, 215, 219},
    "3TC": {65, 184},
    "D4T": {41, 65, 67, 70, 75, 210, 215, 219},
    "DDI": {65, 74},
    "TDF": {65, 70},
    "EFV": {100, 101, 103, 106, 108, 181, 188, 190, 225},
    "ETR": {100, 101, 106, 138, 179, 181, 190, 230},
    "NVP": {100, 101, 103, 106, 108, 181, 188, 190},
    "RPV": {100, 101, 138, 179, 181, 221, 230},
}


def verify_hxb2_drm_anchors() -> None:
    """Assert 1-indexed HXB2 coordinates match canonical PR and RT amino acids."""
    assert len(HIV_PROTEASE_REFERENCE) == 99
    assert len(HIV_RT_REFERENCE) == 240
    checks = [
        ("PI", 30, "D"), ("PI", 46, "M"), ("PI", 48, "G"), ("PI", 50, "I"),
        ("PI", 82, "V"), ("PI", 84, "I"), ("PI", 90, "L"),
        ("RT", 41, "M"), ("RT", 65, "K"), ("RT", 70, "K"), ("RT", 74, "L"),
        ("RT", 103, "K"), ("RT", 181, "Y"), ("RT", 184, "M"), ("RT", 190, "G"), ("RT", 215, "T"),
    ]
    for gene, pos1, expected_aa in checks:
        ref = HIV_PROTEASE_REFERENCE if gene == "PI" else HIV_RT_REFERENCE
        actual = ref[pos1 - 1]
        assert actual == expected_aa, f"Coordinate mismatch {gene} {pos1}: {actual} != {expected_aa}"
