# Rebuilding the Wan connector

Use Python 3.12 and the dependencies in the repository root. Run all commands from that root. The original runs used an RTX PRO 6000 Blackwell with 96 GiB. Allow space for both source checkpoints and feature caches. Training uses frozen umT5 features and supervision from both frozen Wan experts. Generation with the connector skips umT5.

## Prepare the inputs

Preload the full models before running the offline scripts.

```sh
hf download Qwen/Qwen4-35B-A3B-FP8 --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
hf download Wan-AI/Wan2.2-T2V-A14B-Diffusers --revision 5be7df9619b54f4e2667b2755bc6a756675b5cd7
```

Supply your own permitted caption samples in `work/open_data/`. Set APPARATUS_DATA to move the entire work directory.

| File | Source | Fields |
|---|---|---|
| openvid_70m.csv | OpenVidHD captions | caption |
| cc_unlabeled_0.parquet | Conceptual Captions | caption |
| vidprom_20m.csv | VidProM | prompt, toxicity, sexual_explicit |

Use newline-terminated CSV files. See `load_60k_open_vocab` for filtering and limits. Check the reported sample counts before training. Data slices and generated rewrite caches are excluded, so regenerated examples and metrics can differ. The eight demo scenes were reused in development. Reserve new scenes for independent testing.

## Run the three stages

```sh
python training/stage1.py
python training/stage2.py
python training/stage3.py
```

1. Extract three layers of Qwen4 features with visual tags and build the caption index.
2. Fit the length predictor and resampler for 6,500 steps. Save the best connector, validation metrics and demo conditions.
3. Render the development suite with the frozen video experts. The historical arm name `qwen4_drama_cortex` refers to a Qwen4 prompt rewrite. It does not use the Drama speech model.

Outputs go under `work/video_work/L018/`. Use a clean work directory when changing datasets. Intermediate caches are specific to the run. Only use files you generated yourself.
