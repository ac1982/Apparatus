"""Download pinned upstream inputs separately from the learned speech weights."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--train", action="store_true", help="Include teacher, ASR and dataset")
    mode.add_argument("--upstream-only", action="store_true", help="Use weights you already have")
    args = parser.parse_args()
    if not args.train and not args.upstream_only:
        manifest = Path(__file__).resolve().parents[2] / "examples" / "weights.json"
        release = json.loads(manifest.read_text())["Drama"]
        dest = Path("weights/drama")
        snapshot_download("alexever/Litho-Qwen4-Drama", revision=release["revision"],
                          allow_patterns=[*release["sha256"], "LICENSE", "Notice.txt"],
                          local_dir=dest, token=False)
        for name, digest in release["sha256"].items():
            with (dest / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"Checksum mismatch for {name}")
    snapshot_download("Qwen/Qwen4-35B-A3B-FP8", revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",
                      local_dir="data/qwen4")
    files = ["config.json", "model.safetensors.index.json", "codec.pth",
             "model-00014-of-00015.safetensors", "model-00015-of-00015.safetensors", "LICENSE"]
    if args.train:
        snapshot_download("Qwen/Qwen3.5-35B-A3B-Base", revision="0f0813072d2358973511097385626f21fcb6d422",
                          allow_patterns=["config.json"], local_dir="data/base")
        files.extend(["tokenizer*", "*.safetensors", "special_tokens_map.json", "chat_template.jinja"])
        snapshot_download("keithito/lj_speech", revision="e4450fcb46f8e8decabfb1f7311406e36f3b6596",
                          repo_type="dataset", allow_patterns=["main/train/*.parquet"], local_dir="data/lj")
        snapshot_download("facebook/wav2vec2-base-960h", revision="22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
                          allow_patterns=["model.safetensors", "config.json", "vocab.json", "preprocessor_config.json", "tokenizer_config.json"], local_dir="data/asr")
    snapshot_download("fishaudio/drama-3", revision="9718202c34c295af2c12a665b715f2669797a2c3",
                      allow_patterns=files, local_dir="data/drama")
    rev = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"
    with urlopen("https://codeload.github.com/fishaudio/fish-speech/tar.gz/" + rev, timeout=120) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != "1623de2382f0ceccc3bee6047425cb65fe2f572786484085c3a8af189bc6600d":
        raise RuntimeError("Upstream archive checksum changed. Inspect it before continuing.")
    target = Path("data/fish")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.startswith("fish-speech-" + rev + "/fish_speech/"):
                continue
            member.name = member.name.split("/", 1)[1]
            tar.extract(member, target, filter="data")
    assert (target/"fish_speech/configs/modded_dac_vq.yaml").is_file()


if __name__ == "__main__":
    main()
