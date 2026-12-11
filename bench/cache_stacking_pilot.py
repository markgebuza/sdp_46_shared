"""Rebuild the four-dataset pilot in a clean checkout with python -m bench.cache_stacking_pilot."""

import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from bench import run
from bench.data import DATA_DIR

GIFT_REVISION = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
DATASETS = {
    "ett1_D": "0c16c8197b5a7c343724be7a8e06f97f37538f42167a83e22ca9c9168a4872d0",
    "jena_weather_D": "ffe8711480217b1d5133fa5dbfbd4a3184443d4c9a034efe0b9d7ff3a5bbb64e",
    "saugeenday_D": "94d1adf6571e606c8d22784253335b38cb23854983b9c374d04285a233f8d0e7",
    "us_births_D": "c72c9ec4a8840eb79d876aaec0dd4ca0ea57fd53d264039bd9cd4b0e5c667b13",
}
# Hugging Face revision, SHA-256 of config.json and model.safetensors.
CHECKPOINTS = {
    "Chronos-2": (
        "29ec3766d36d6f73f0696f85560a422f50e8498c",
        "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
        "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    ),
    "TimesFM-3.0": (
        "297aa8f81ab7e152fa70c00de64e2da596d50572",
        "ff17bbc07b792c5a904cca265b8468579d736a4fe84981da25eb871b0a125bc6",
        "a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da",
    ),
    "Toto-2.0": (
        "a7bab288f5e95f8606f8306f86659357e1c001ef",
        "9cd42ebab5167752f4382f9304a26c05a44e20eb13b71eea8810f729fed0ffd7",
        "5ee6066497963cb904bf1324ab850661c3201bbb3406052459f1f792386aa2f9",
    ),
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}. Use a clean checkout for the pilot.")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name, digest in DATASETS.items():
        path = DATA_DIR / f"{name}.arrow"
        if not path.exists():
            source = hf_hub_download("Salesforce/GiftEval", f"{name[:-2]}/D/data-00000-of-00001.arrow",
                                     repo_type="dataset", revision=GIFT_REVISION)
            shutil.copyfile(source, path)
        verify(path, digest)

    for name, (revision, config_hash, model_hash) in CHECKPOINTS.items():
        wrapper = run.MODELS[name]
        repo = wrapper.checkpoint
        folder = DATA_DIR / "checkpoints" / revision
        for file, digest in (("config.json", config_hash), ("model.safetensors", model_hash)):
            if not (folder / file).exists():
                hf_hub_download(repo, file, revision=revision, local_dir=folder)
            verify(folder / file, digest)
        print(f"Verified {repo} at {revision}", flush=True)
        # Use the benchmark's cache keys, windows, and inference defaults.
        wrapper.checkpoint = str(folder)
        try:
            run.main(["--presets", "ctx2048", "--models", name, "--threads", "4", "--datasets", *DATASETS])
        finally:
            wrapper.checkpoint = repo


if __name__ == "__main__":
    main()
