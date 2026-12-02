"""One-time setup: download data/weights and compute initial source prototypes."""
import argparse
from pathlib import Path
import shutil
import tarfile
import zipfile

import requests
import torch

from config import CORRUPTIONS
from data import source_loader
from model import (checkpoint_hash, load_source_model, separate_encoder_and_head,
                   compute_class_means)


WEIGHTS_URL = "https://rutgers.box.com/shared/static/gkw08ecs797j2et1ksmbg1w5t3idf5r5.zip"
CORRUPTIONS_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"


def download_file(url, destination):
    """Stream into a temporary file; never mistake a partial file for success."""
    destination = Path(destination)
    if destination.exists():
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {destination.name} from {url}", flush=True)
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                output.write(chunk)
    temporary.replace(destination)


def prepare_checkpoint(directory):
    checkpoint = directory / "resnet18.pt"
    if checkpoint.exists():
        return checkpoint
    archive = directory / "state_dicts.zip"
    download_file(WEIGHTS_URL, archive)
    with zipfile.ZipFile(archive) as weights:
        matches = [name for name in weights.namelist()
                   if Path(name).name == "resnet18.pt"]
        if len(matches) != 1:
            raise ValueError("Expected one resnet18.pt in checkpoint archive.")
        with weights.open(matches[0]) as source, checkpoint.open("wb") as output:
            shutil.copyfileobj(source, output)
    return checkpoint


def prepare_corruptions(directory):
    target = directory / "CIFAR-10-C"
    target.mkdir(exist_ok=True)
    filenames = {f"{name}.npy" for name in CORRUPTIONS}
    filenames.add("labels.npy")
    if all((target / name).exists() for name in filenames):
        return

    archive = directory / "CIFAR-10-C.tar"
    download_file(CORRUPTIONS_URL, archive)
    # Extract only the expected regular files; never trust archive paths.
    with tarfile.open(archive) as compressed:
        for member in compressed:
            filename = Path(member.name).name
            if member.isfile() and filename in filenames:
                source = compressed.extractfile(member)
                temporary = target / (filename + ".part")
                with source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output)
                temporary.replace(target / filename)
    if not all((target / name).exists() for name in filenames):
        raise RuntimeError("CIFAR-10-C archive did not contain all expected files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, help="Use an existing resnet18.pt instead of Box download.")
    parser.add_argument("--force-prototypes", action="store_true")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is not None:
        destination = args.data_dir / "resnet18.pt"
        if args.checkpoint.resolve() != destination.resolve():
            shutil.copyfile(args.checkpoint, destination)

    checkpoint = prepare_checkpoint(args.data_dir)
    model = load_source_model(checkpoint, args.device)
    encoder, _ = separate_encoder_and_head(model)
    digest = checkpoint_hash(checkpoint)
    cache = args.data_dir / "initial_prototypes.pt"

    if cache.exists() and not args.force_prototypes:
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["checkpoint_sha256"] == digest:
            print("Reusing existing source prototypes.")
        else:
            args.force_prototypes = True

    if not cache.exists() or args.force_prototypes:
        print("Computing prototypes from all 50,000 clean training images.", flush=True)
        loader = source_loader(args.data_dir, batch_size=256, workers=args.workers)
        means, counts = compute_class_means(encoder, loader, args.device)
        if not (counts == 5000).all() or not torch.isfinite(means).all():
            raise RuntimeError("Unexpected source class counts or prototype values.")
        torch.save({"prototypes": means.cpu(), "counts": counts.cpu(),
                    "checkpoint_sha256": digest}, cache)
        print(f"Saved source prototypes: {tuple(means.shape)}")

    prepare_corruptions(args.data_dir)
    print("Setup complete.")


if __name__ == "__main__":
    main()
