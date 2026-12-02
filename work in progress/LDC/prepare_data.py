"""Fetch the published checkpoint and official CIFAR-10-C arrays."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.error import URLError
from urllib.request import urlopen
import zipfile

from config import CORRUPTIONS
from model import EXPECTED_CHECKPOINT, checkpoint_hash


WEIGHTS_URL = "https://rutgers.box.com/shared/static/gkw08ecs797j2et1ksmbg1w5t3idf5r5.zip"
CORRUPTIONS_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"
CORRUPTIONS_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"


def download(url, destination, expected_md5=None):
    """Stream to a temporary working directory and check the published checksum."""
    digest = hashlib.md5(usedforsecurity=False) if expected_md5 else None
    print(f"Downloading {destination.name}", flush=True)
    with urlopen(url, timeout=120) as source, destination.open("wb") as output:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            output.write(chunk)
            if digest is not None:
                digest.update(chunk)
    if digest is not None and digest.hexdigest() != expected_md5:
        raise ValueError(f"Download checksum mismatch for {destination.name}.")


def verify_checkpoint(path):
    if checkpoint_hash(path) != EXPECTED_CHECKPOINT:
        raise ValueError(f"Unexpected checkpoint in {path}. Expected SHA-256 {EXPECTED_CHECKPOINT}.")


def prepare_checkpoint(directory, checkpoint_file=None, weights_archive=None):
    target = directory / "resnet18.pt"
    if target.exists():
        verify_checkpoint(target)
        return
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        checkpoint = Path(scratch) / target.name
        if checkpoint_file is not None:
            shutil.copyfile(checkpoint_file, checkpoint)
        else:
            archive = weights_archive
            if archive is None:
                archive = Path(scratch) / "state_dicts.zip"
                try:
                    download(WEIGHTS_URL, archive)
                except URLError as error:
                    raise RuntimeError(
                        "Publisher download unavailable. Get the backup archive from "
                        "https://github.com/huyvnphan/PyTorch_CIFAR10#how-to-use-pretrained-models "
                        "and retry with --weights-archive PATH, or use --checkpoint PATH."
                    ) from error
            with zipfile.ZipFile(archive) as weights:
                matches = [info for info in weights.infolist()
                           if Path(info.filename).name == target.name]
                if len(matches) != 1:
                    raise ValueError("Expected one resnet18.pt in the publisher's archive.")
                with weights.open(matches[0]) as source, checkpoint.open("wb") as output:
                    shutil.copyfileobj(source, output)
        verify_checkpoint(checkpoint)
        checkpoint.replace(target)


def prepare_corruptions(directory):
    target = directory / "CIFAR-10-C"
    target.mkdir(exist_ok=True)
    names = {"labels.npy", *(f"{name}.npy" for name in CORRUPTIONS)}
    missing = {name for name in names if not (target / name).is_file()}
    if not missing:
        return
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        archive = Path(scratch) / "CIFAR-10-C.tar"
        download(CORRUPTIONS_URL, archive, CORRUPTIONS_MD5)
        with tarfile.open(archive) as arrays:
            for member in arrays:
                name = Path(member.name).name
                if member.isfile() and name in missing:
                    staged = Path(scratch) / name
                    with arrays.extractfile(member) as source, staged.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    staged.replace(target / name)
                    missing.remove(name)
        if missing:
            raise ValueError(f"Missing CIFAR-10-C files: {sorted(missing)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights-archive", type=Path,
                        help="Publisher's local state_dicts.zip, including the backup download.")
    source.add_argument("--checkpoint", type=Path, help="Local copy of the original resnet18.pt.")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    prepare_checkpoint(args.data_dir, args.checkpoint, args.weights_archive)
    prepare_corruptions(args.data_dir)
    print("Checkpoint and corruption arrays ready.")


if __name__ == "__main__":
    main()
