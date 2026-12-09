"""Repository hygiene, markdown link, figure presence, and executed notebook checks."""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#?\s]+)(?:#[^)]*)?\)")


def _iter_repo_text_files():
    for ext in ("*.py", "*.md", "*.json", "*.yml", "*.yaml", "*.cff", "*.txt"):
        for p in REPO_ROOT.rglob(ext):
            if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
                continue
            yield p


def test_no_hardcoded_machine_paths_or_raw_artifacts():
    forbidden_substrings = [
        "/home/" + "niranjanr",
        "JOINT_MULTIDRUG_" + "EXPERIMENT",
        "EXP402_FARQUHAR_" + "IMPROVEMENT",
    ]
    for p in _iter_repo_text_files():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for needle in forbidden_substrings:
            assert needle not in txt, f"Forbidden workspace string {needle!r} in {p.relative_to(REPO_ROOT)}"

    for bad_suffix in ("*.pt", "*.pth", "*.npy", "*_DataSet.txt", "oof_*_seed*.csv"):
        matches = list(REPO_ROOT.rglob(bad_suffix))
        assert not matches, f"Forbidden raw/checkpoint artifact found: {matches}"

    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("data/raw/", "data/processed/", "data/embeddings/", "data/splits/", "outputs/"):
        assert pattern in gi, f"Missing gitignore entry: {pattern}"


def test_all_local_markdown_links_resolve():
    md_files = list(REPO_ROOT.glob("*.md")) + list((REPO_ROOT / "docs").glob("*.md")) + [
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "results" / "README.md",
        REPO_ROOT / "figures" / "README.md",
    ]
    for md in md_files:
        txt = md.read_text(encoding="utf-8")
        for target in LINK_RE.findall(txt):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {md.relative_to(REPO_ROOT)}: {target}"


def test_all_publication_figures_and_executed_notebooks_exist():
    expected_figs = [
        "methodology/fig1_methodology_workflow.png",
        "performance/fig2_track_b_overall_comparison.png",
        "performance/fig3_track_a_vs_b_and_seed_variability.png",
        "per_drug/fig4_per_drug_auroc_comparison.png",
        "per_drug/fig5_low_sample_difficult_drugs.png",
        "interpretability/fig6_mechanism_ablation_decomposition.png",
        "performance/fig7_calibration_and_brier.png",
        "exp402/fig1_rare_mutation_comparison.png",
        "exp402/fig2_head_gamma_specialization.png",
        "exp402/fig3_m184v_k103n_hotspot_specificity.png",
        "exp402/fig4_drm_enrichment_18drugs.png",
    ]
    for rel in expected_figs:
        p = REPO_ROOT / "figures" / rel
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/corrupt figure: {rel}"

    nbs = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nbs) == 8
    for nb_p in nbs:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert code_cells and all(c.get("execution_count") is not None for c in code_cells), (
            f"Notebook {nb_p.name} is not cleanly executed"
        )
