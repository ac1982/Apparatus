# Qwen4 → MiniMax H3 V4

**Powered by MiniMax H3** · AC @ Pulseweave Lab

The [connector](https://huggingface.co/alexever/Litho-Qwen4-H3) replaces the native text encoder at inference. The remaining H3 components are loaded separately. Review the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and request access before running. Access is reviewed manually. The default terms exclude the EU, UK, USA and Republic of Korea. Do not redistribute to excluded territories. Use the GitHub issue tracker to report concerns.

## Generate a short clip

Run from the repository root in the Python 3.12 environment described in the main README. Log in using the interactive Hugging Face prompt. Keep your access token out of scripts, issue reports and command history.

```sh
hf auth login
python -m apparatus.render_h3 "A ceramic cup rests on a table. A soft breeze stirs the curtains. Quiet room tone. No music." --frames 124 --output cup.mp4
```

We also ran the text-to-video CLI twice with seed 4200 and 124 frames at 24 fps. Both clips decoded with video and audio. Both showed a cup and moving curtains. The short prompt above produced unintended speech. A structured prompt that explicitly excluded voices and music produced piano-like tones instead. Do not rely on this checkpoint for controlled ambience or silence. The earlier 41-frame example failed the upstream duration check before rendering.

The first run needs a large download and a CUDA GPU. The reference hardware has 96 GiB of VRAM. The script loads Qwen4 first, extracts prompt features and releases it before loading the video and audio models. It uses the [LightX2V 8-step adapter](https://huggingface.co/lightx2v/Minimax-h3-Turbo) and the Diffusers layout of [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). Bring your own local copies with `--connector`, `--h3-dir`, and `--lora-dir`. Pass `--first-image` and optionally `--last-image` for FL2VA. Choose a new output name on each run. The CLI writes a generated-media identifier in the MP4 metadata. For Chinese dialogue, wrap a line as `<d>[Chinese] 你好。</d>`.

## How the bridge works

The encoder maps four Qwen4 feature streams to a common sequence. V4 processes ordinary text separately from the opening tag, each dialogue character and the closing tag. It pools subword spans into character slots before projecting them. The frozen generator sees a 5,120-wide embedding sequence plus text/vision tags. V4 starts from V3 and retains its visual blocks. It learns against the original encoder's hidden state and frozen attention projections. Alignment scores measure internal similarity. They cannot establish audiovisual parity.

## Rebuild from training data

The scripts below expose the original V2–V4 optimization path. The model card contains the final V4 weights, so none of these steps are needed for inference. Datasets and intermediate caches are excluded. Supply your own licensed data. Replacing those inputs changes the learned model.

* Put the Diffusers components of MiniMax H3 in `work/h3_model`, including text_encoder, tokenizer, transformer and transformer_ref. Cache the pinned Qwen4 snapshot first.
* Supply `work/zh_corpus/clean_zh_sentences.json` as an array of diverse Chinese sentences. Use the three caption files described in the [Wan recipe](../README.md) under `work/open_data`.
* Populate `work/mm_images/meta.json` with at least 192 objects containing a relative image path in `path` and caption in `caption`. Use a new work directory for each experiment.

```sh
set -e
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
python training/h3/L019_v2_extract.py --phase qwen4
python training/h3/L019_v2_extract.py --phase qwen3vl
python training/h3/L019_v2_train.py
python training/h3/L019_v3_extract.py
python training/h3/L019_v3_train.py
python training/h3/L020_v4_extract.py
python training/h3/L020_v4_train.py
```

Only load locally generated training caches. The final V4 checkpoint uses the `state_dict` key. The published Safetensors file contains that dictionary alone. Archive checkpoints before recycling any training environment.
