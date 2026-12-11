
"""Build research memory from real datasets and benchmark results."""

import math
import pandas as pd

from bench.data import load_dataset
from retrieval.profiler import profile_dataset
from retrieval.memory import ResearchMemory


def main():

    df = pd.read_csv("results/metrics_per_dataset.csv")

    # Rebuild memory from scratch to avoid duplicate records
    memory = ResearchMemory("results/real_research_memory.json")
    memory.entries = []

    names = sorted(df["dataset"].unique())

    successful = 0
    imported = 0
    failed = []

    for i, name in enumerate(names, 1):

        print(f"\n[{i}/{len(names)}] Processing {name}")

        try:

            # Reuse the team's existing data loader
            ds = load_dataset(name)

            # Extract statistical features
            # Excludes test and calibration windows
            profile = profile_dataset(ds)

            if not all(math.isfinite(v) for v in profile.values()):
                raise ValueError("Non-finite profile features")

            memory.add_dataset(name, profile)

            # Import existing benchmark results
            rows = df[df["dataset"] == name]
            count = 0

            for _, row in rows.iterrows():

                if pd.isna(row["mase"]):
                    continue

                if not math.isfinite(float(row["mase"])):
                    continue

                if float(row["mase"]) < 0:
                    continue

                config = {
                    "model": str(row["model"]),
                    "variant": str(row["variant"]),
                }

                metrics = {}

                for key in [
                    "mase", "crps", "cov80",
                    "crossing", "calib_factor"
                ]:

                    if key in row and pd.notna(row[key]):
                        value = float(row[key])

                        if math.isfinite(value):
                            metrics[key] = value

                memory.add_experiment(
                    name, config, metrics
                )

                count += 1

            imported += count
            successful += 1

            print("Frequency:", ds.freq)
            print("Number of series:", len(ds.series))
            print("Profile:", profile)
            print("Imported experiments:", count)

            entry = next(
                e for e in memory.get_entries()
                if e["dataset"] == name
            )

            print("Best pipeline:", entry["best_pipeline"])

        except Exception as error:

            failed.append((name, str(error)))
            print("FAILED:", error)

    memory.save()

    print("\n" + "=" * 60)
    print("REAL RESEARCH MEMORY SUMMARY")
    print("=" * 60)
    print("Processed datasets:", successful)
    print("Imported experiments:", imported)
    print("Failed datasets:", failed)
    print("Saved to:", memory.path)


if __name__ == "__main__":
    main()
