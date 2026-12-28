"""Reproducibility & documentation consistency tests."""
import re
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_all_yaml_configs_parse():
    yamls = list((ROOT / "configs").rglob("*.yaml")) + list((ROOT / "environments").rglob("*.yml"))
    yamls += [ROOT / "baselines/registry.yaml", ROOT / "datasets/registry.yaml"]
    assert len(yamls) > 15
    for p in yamls:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert data is not None, f"Empty YAML: {p}"


def test_readme_links_and_images_resolve():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    broken = []
    for m in re.finditer(r'!?\[[^\]]*\]\(([^)#]+)(?:#[^)]*)?\)', readme):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "file://")):
            continue
        if not (ROOT / target).exists():
            broken.append(target)
    assert not broken, f"Broken README links: {broken}"


def test_figures_generated():
    figs = list((ROOT / "results/figures").glob("*.png"))
    assert len(figs) >= 20


def test_no_venvs_or_duplicate_in_public_root():
    for forbidden in ["cola_gpu_env", "animate_gpu", "my working", "GADAM", "GRADATE", "NLGAD", "vgod-github", "CoLA", "ANIMATE"]:
        assert not (ROOT / forbidden).exists(), f"Unexpected root entry: {forbidden}"
