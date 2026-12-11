
"""Download datasets used in existing AutoTime benchmarks."""

import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


REPO = "Salesforce/GiftEval"
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

df = pd.read_csv("results/metrics_per_dataset.csv")
names = sorted(df["dataset"].unique())

api = HfApi()
revision = api.dataset_info(REPO).sha

files = api.list_repo_files(
    REPO,
    repo_type="dataset",
    revision=revision,
)

print("Dataset revision:", revision)
print("Required datasets:", len(names))

for i, name in enumerate(names, 1):

    output = DATA_DIR / f"{name}.arrow"

    print(f"\n[{i}/{len(names)}] {name}")

    if output.exists():
        print("Already downloaded")
        continue

    folders = [name]

    if "_" in name:
        base, freq = name.rsplit("_", 1)
        folders.append(f"{base}/{freq}")

    matches = [
        f for f in files
        if f.endswith(".arrow")
        and str(Path(f).parent) in folders
    ]

    if len(matches) != 1:
        print("Manual check required:", matches)
        continue

    try:
        path = hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            filename=matches[0],
            revision=revision,
        )

        shutil.copyfile(path, output)

        print("Downloaded successfully")

    except Exception as error:
        print("Download failed:", error)

available = sorted(DATA_DIR.glob("*.arrow"))

print("\n" + "=" * 50)
print("Downloaded datasets:", len(available))

for path in available:
    print(path.name)

missing = [
    name for name in names
    if not (DATA_DIR / f"{name}.arrow").exists()
]

print("\nMissing datasets:", missing)
