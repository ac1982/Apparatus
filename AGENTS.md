# Reproduce a Litho Apparatus release

Use the repository root as the working directory. Treat a request to verify an existing checkpoint as inference only. Start a training job only when the operator asks for training.

## Before downloading models

1. Read the relevant model card and license. For H3 and any restricted upstream assets, use the operator's approved Hub account. Never ask for a credential in chat. Use the interactive CLI or an existing credential store.
2. Inspect available disk, GPU memory, CUDA support, Python version and build dependencies. Use a clean Python 3.12 environment. The reference device is a Blackwell RTX PRO 6000 with 96 GiB of VRAM. Run one GPU job at a time.
3. Review the pinned Qwen4 tokenizer and processor code. Install the root requirements. Speech needs the extra dependencies in [the Drama guide](training/drama/README.md).
4. Check each endpoint with the matching example. Use new output filenames. Never substitute a different model or a random connector when an artifact is missing.

## Checks
Before loading either backbone, run `python -m examples.verify_release Wan` (or use `H3`). The default compares pinned Hub digests. Add `--download` to fetch and hash the actual interface files. This check does not run inference.


* **Wan** — Run `python -m examples.check_wan` to check the file hash and tensor compatibility without a GPU. Run the main README example for the full generation test.
* **H3** — Use the short T2VA example in [the H3 guide](training/h3/README.md). Verify that there is one video stream and one audio stream. The 124-frame example is roughly 5.17 seconds at 24 fps.
* **Drama** — The retrained weights are withheld after quality review. Only if the operator has supplied compatible local weights, follow [the speech recipe](training/drama/README.md). Verify a decodable, non-silent 44.1 kHz MP3. Report any generation that hits the frame cap.

Use `ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,sample_rate,duration -of json FILE` and `ffmpeg -v error -xerror -i FILE -f null -` to check generated files. Report connector revision, seed, wall time and peak memory when available. Distinguish a tensor check from a complete generation run and from a quality benchmark.

## Publication hygiene

Keep checkpoints, credentials, caches, local paths, private prompts, reference recordings and raw logs out of commits. Use explicit file lists. Inspect generated file metadata before sharing. Do not redistribute upstream assets without permission.
