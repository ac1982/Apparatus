# Qwen4 → Drama 3

**Built with Fish Audio** · AC @ Pulseweave Lab

This single-speaker English research system connects a frozen FP8 language model to a modified Drama 3 acoustic backend. It takes plain text, uses no voice reference and emits an MP3. The autoregressive bridge initializes two embeddings from the Drama 3 code banks. A separate stage fine-tunes the acoustic tower. The native Drama language backbone is only needed during training.

Read the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) and [release card](https://huggingface.co/alexever/Litho-Qwen4-Drama). These terms apply to the speech weights. Do not offer a hosted service without a separate written license. Use only for permitted speech and respect consent and attribution requirements.

## Checkpoint status

The [connector](https://huggingface.co/alexever/Litho-Qwen4-Drama/resolve/main/connector.safetensors?download=true) and [adapted tower](https://huggingface.co/alexever/Litho-Qwen4-Drama/resolve/main/tower.safetensors?download=true) are a matched research checkpoint. Both are available without login. Short utterances can contain repeated syllables. See the [paired evaluations](https://huggingface.co/alexever/Litho-Qwen4-Drama/blob/main/comparison.json).

## Setup and synthesis

Start at the repository root in a new Python 3.12 environment on Linux. Use a CUDA build of PyTorch 2.9.1 and matching torchvision and torchaudio wheels. We use Blackwell with 96 GiB of VRAM, Python development headers, a C compiler and FFmpeg. Install the pinned codec helpers without their legacy dependency overrides. Review the pinned code for [Fish Speech](https://github.com/fishaudio/fish-speech/tree/0f8a12e8a651062fdee9c33a894bdccd3a8513f1) and the Qwen4 processor before use.

```sh
python -m pip install -r training/drama/requirements.txt
python -m pip install --no-deps descript-audio-codec==1.0.0 descript-audiotools==0.7.2 torch-stoi==0.2.3
python training/drama/prepare.py
python training/drama/speak.py "A little sunlight reached the window." --output sunlight.mp3
```

The first command that uses Qwen4 may need network access to initialize Hugging Face kernels. Use a dedicated directory for each run. The preparation script writes pinned inputs to `data/`. It downloads the learned pair to `weights/drama/` and verifies both files. If you have already placed the pair there, use `--upstream-only` to skip the interface download. A normal synthesis run downloads only two upstream Drama shards plus codec and configuration. Choose a new output filename. For long text, split at punctuation into short sentences. The CLI rejects inputs longer than 24 words and reports failure if generation reaches its frame budget.

## Train and evaluate

Start with empty `data/`, `out/` and `weights/` directories in a separate checkout. Allow room for the full upstream models and intermediate feature caches. The preparation script fetches the original teacher, LJSpeech, the Wav2Vec2 evaluator and the Qwen3.5 base configuration. It does not download our learned weights in training mode.

```sh
set -e
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
python training/drama/prepare.py --train
python training/drama/L021_preflight.py
python training/drama/L021_stage1_extract.py
python training/drama/L021_stage2_train.py --smoke
python training/drama/L021_stage2_train.py
python training/drama/L021_stage2b_tower.py
python training/drama/export.py
python training/drama/L021_stage3_eval.py --tag adapted_tower_lowt --tower-ckpt out/drama_tower_adapted_best.pt --temperature 0.35 --top-p 0.85 --rep-penalty 1.15
```

The split uses 12,700 training, 200 validation and 200 reserved LJSpeech utterances. The speech evaluation reports a fixed 20-utterance subset, two eight-sentence probes and a shuffled-input control separately. Training uses cached Qwen4 features, teacher hidden states, a semantic KL loss and downstream acoustic supervision. The 8,000-step connector run and 2,000-step tower adaptation select checkpoints by validation results. Save both exported files before recycling the training machine. Never publish the training caches or reference recordings.

### Paired speech evaluation

After the standard evaluation run `python training/drama/compare_native.py` from the repository root. The script requires the complete teacher. It synthesizes the same two sets of eight short prompts with the native Drama 3 language model, original acoustic tower and shared codec. Both paths use matching frame limits, random seeds, temperature 0.35, top-p 0.85 and repetition penalty 1.15. Read the two sets separately in `out/native.json` and `out/stage3_eval_adapted_tower_lowt.json`. Keep generated audio and prompt-level reports private unless cleared for distribution. These comparisons use the repository sampling loop and one ASR model. They do not measure voice preference.
