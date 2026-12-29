"""Unified baseline adapter interface and registry for all 10 model families."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import numpy as np

from benchmark.datasets.loader import EvaluationLabels, GraphInputs
from benchmark.evaluation.metrics import evaluate_post_hoc


class BaseGADAdapter(ABC):
    model_family: str = ""
    model_variant: str = ""

    def load_dataset(self, dataset_id: str) -> tuple[GraphInputs, EvaluationLabels]:
        from benchmark.datasets.loader import load_canonical_dataset
        return load_canonical_dataset(dataset_id)

    @abstractmethod
    def prepare_model_inputs(self, graph: GraphInputs, config: Dict[str, Any]) -> Any: ...

    @abstractmethod
    def build_model(self, inputs: Any, config: Dict[str, Any], device: str) -> Any: ...

    @abstractmethod
    def fit(self, model: Any, inputs: Any, config: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]: ...

    @abstractmethod
    def score_nodes(self, model: Any, inputs: Any, config: Dict[str, Any], device: str) -> np.ndarray: ...

    def save_checkpoint(self, model: Any, path: Path) -> None:
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)

    def evaluate(self, scores: np.ndarray, labels: EvaluationLabels, expected_nodes: int) -> Dict[str, Any]:
        return evaluate_post_hoc(scores, labels, expected_nodes)


MODEL_REGISTRY = {
    "gadam": {"family": "gadam", "display": "GADAM", "variant_t1": "GADAM (upstream)", "variant_t2": "GADAM (upstream)", "config": "configs/models/gadam.yaml", "env": "environments/gadam"},
    "gradate": {"family": "gradate", "display": "GRADATE", "variant_t1": "GRADATE (pure-CSR)", "variant_t2": "GRADATE (pure-CSR)", "config": "configs/models/gradate.yaml", "env": "environments/gradate"},
    "nlgad": {"family": "nlgad", "display": "NLGAD", "variant_t1": "NLGAD (pure-CSR)", "variant_t2": "NLGAD (pure-CSR)", "config": "configs/models/nlgad.yaml", "env": "environments/nlgad"},
    "vgod": {"family": "vgod", "display": "VGOD", "variant_t1": "VGOD (exact-memmap)", "variant_t2": "VGOD (upstream)", "config": "configs/models/vgod.yaml", "env": "environments/vgod"},
    "dominant": {"family": "dominant", "display": "DOMINANT", "variant_t1": "DOMINANT (exact-csr-ooc)", "variant_t2": "DOMINANT (exact-csr)", "config": "configs/models/dominant.yaml", "env": "environments/dominant"},
    "cola": {"family": "cola", "display": "CoLA", "variant_t1": "CoLA (gpu-csr-rwr)", "variant_t2": "CoLA (csr-rwr)", "config": "configs/models/cola.yaml", "env": "environments/cola"},
    "animate": {"family": "animate", "display": "ANIMATE", "variant_t1": "ANIMATE (gpu-csr-apsp)", "variant_t2": "ANIMATE (csr-apsp)", "config": "configs/models/animate.yaml", "env": "environments/animate"},
    "anemone": {"family": "anemone", "display": "ANEMONE", "variant_t1": "ANEMONE-Enhanced", "variant_t2": "ANEMONE-Approx (ExactANEMONE)", "config": "configs/models/anemone.yaml", "env": "environments/cpu"},
    "done": {"family": "done", "display": "DONE", "variant_t1": "DONE (ExactDONENet)", "variant_t2": "DONE (ExactDONENet)", "config": "configs/models/done.yaml", "env": "environments/cpu"},
    "prem": {"family": "prem", "display": "PREM", "variant_t1": "PREM-Enhanced", "variant_t2": "PREM (ExactPREMNet)", "config": "configs/models/prem.yaml", "env": "environments/cpu"},
}
