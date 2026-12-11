
"""Research memory for historical forecasting experiments."""

import json
from pathlib import Path


class ResearchMemory:

    def __init__(self, path="results/research_memory.json"):
        self.path = Path(path)
        self.entries = []

        if self.path.exists():
            self.load()

    def load(self):
        """Load historical experiments from JSON."""
        with self.path.open("r", encoding="utf-8") as f:
            self.entries = json.load(f)

    def save(self):
        """Save research memory to JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=4, allow_nan=False)

    def add_dataset(self, name, profile, domain="unknown"):
        """Register a historical dataset."""

        for entry in self.entries:
            if entry["dataset"] == name:
                entry["profile"] = profile
                entry["domain"] = domain
                return

        self.entries.append({
            "dataset": name,
            "domain": domain,
            "profile": profile,
            "experiments": [],
            "best_pipeline": None,
        })

    def add_experiment(self, name, config, metrics):
        """Record an evaluated pipeline configuration."""

        for entry in self.entries:

            if entry["dataset"] == name:

                entry["experiments"].append({
                    "config": config,
                    "metrics": metrics,
                })

                self.update_best_pipeline(entry)
                return

        raise ValueError(f"Unknown dataset: {name}")

    @staticmethod
    def update_best_pipeline(entry):
        """Select the pipeline with the lowest valid MASE."""

        import math

        valid = [
            exp for exp in entry["experiments"]
            if "mase" in exp["metrics"]
            and math.isfinite(exp["metrics"]["mase"])
            and exp["metrics"]["mase"] >= 0
        ]

        if not valid:
            entry["best_pipeline"] = None
            return

        best = min(
            valid,
            key=lambda exp: exp["metrics"]["mase"],
        )

        entry["best_pipeline"] = best["config"]

    def get_entries(self):
        """Return historical datasets for retrieval."""
        return self.entries
