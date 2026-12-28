"""Verify one release without fetching Qwen4 or a generator."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main():
    releases = json.loads(Path(__file__).with_name("weights.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(releases))
    parser.add_argument(
        "--download",
        action="store_true",
        help="Also fetch the weights and verify their bytes",
    )
    args = parser.parse_args()
    release = releases[args.name]
    repo = "alexever/Litho-Qwen4-" + args.name
    revision = release["revision"]
    expected = release["sha256"]
    files = HfApi().get_paths_info(repo, list(expected), revision=revision)
    if {f.path for f in files} != set(expected):
        raise RuntimeError("Release files missing")
    for f in files:
        if not f.lfs or f.lfs.sha256 != expected[f.path]:
            raise RuntimeError(f"Hub digest mismatch for {f.path}")
        if args.download:
            path = hf_hub_download(repo, f.path, revision=revision)
            with open(path, "rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != expected[f.path]
                ):
                    raise RuntimeError(f"File digest mismatch for {f.path}")
        print(
            args.name,
            f.path,
            f.size,
            f.lfs.sha256,
            "bytes verified" if args.download else "Hub metadata verified",
        )


if __name__ == "__main__":
    main()
