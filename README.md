# Litho Apparatus

> **Intelligence should be free to choose its body.**
> 智能应当拥有选择自己身体的自由。

**AC @ Pulseweave Lab**  ·  [GitHub](https://github.com/ac1982/Apparatus) · [Collection](https://huggingface.co/collections/alexever/litho-apparatus-6b31b0bad558bc54c065b72d) · [Wan](https://huggingface.co/alexever/Litho-Qwen4-Wan) · [H3](https://huggingface.co/alexever/Litho-Qwen4-H3) · [Drama](https://huggingface.co/alexever/Litho-Qwen4-Drama)

## Generation as Apparatus

Can a language model gain a new way to express an idea while its own weights stay fixed? We trained three separate connectors that turn hidden states of [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) into the inputs expected by independently trained generators.

| Study | What the connector learns | Parameters | Available here |
|---|---|---:|---|
| [Wan](https://huggingface.co/alexever/Litho-Qwen4-Wan) | Predict the length and conditioning sequence for a video diffusion model | 116,813,571 | [Weights](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/connector.safetensors), [code](apparatus/wan.py), [training](training/README.md), paired clips |
| [H3](https://huggingface.co/alexever/Litho-Qwen4-H3) | Preserve dialogue boundaries while mapping text and vision features to audiovisual conditioning | 553,527,300 | [V4 weights](https://huggingface.co/alexever/Litho-Qwen4-H3/resolve/main/connector.safetensors?download=true), [rendering and training](training/h3), validation trace |
| [Drama](https://huggingface.co/alexever/Litho-Qwen4-Drama) | Generate speech hidden states causally from text and prior audio codes | 286,886,402 | [Connector](https://huggingface.co/alexever/Litho-Qwen4-Drama/resolve/main/connector.safetensors?download=true) + [tower](https://huggingface.co/alexever/Litho-Qwen4-Drama/resolve/main/tower.safetensors?download=true), [synthesis and training](training/drama) |

Each interface has its own parameters and input contract. Wan uses layers 20, 30 and 40. H3 and Drama also use a layer-zero signal with different extraction points. Switching language backbones would require new alignment and evaluation.

## Verify the research weights

The links above download the learned interfaces directly. Drama requires both files. To check each release against the pinned SHA-256 values, install the repository requirements and run these commands from the repository root. Omit `--download` to verify only the published metadata.

```sh
python -m examples.verify_release Wan --download
python -m examples.verify_release H3 --download
python -m examples.verify_release Drama --download
```

## Run Wan

Use Linux with the Python 3.12 development headers, a C compiler and CUDA. The pinned Qwen4 snapshot provides custom tokenizer and processor code. Review [that revision](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) before use.


```bash
git clone https://github.com/ac1982/Apparatus.git
cd Apparatus
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.check_wan
python -m apparatus.generate "A red steam train crosses a stone arch bridge over a misty valley, wide aerial tracking shot, golden hour light." --seed 16000 --output train.mp4
```

The first check downloads only the 467 MB connector and runs on CPU. Video generation downloads the frozen Qwen4 FP8 backbone and both Wan experts plus the VAE and scheduler. Use a CUDA environment with native FP8 support and ample disk space. The research run used a 96 GiB RTX PRO 6000 Blackwell. Inputs are truncated to 190 text tokens. The default output is a silent 576 × 320 clip with 21 frames at 16 fps.

The public CLI passed a single-prompt GPU test with cached backbones. The S01 rerun produced 21 decodable frames. It preserved the train and arch bridge with a different composition. Sampling and decoding took 23.36 seconds and peaked at 57.49 GiB. The full command sequence took 830 seconds including the CPU check and cold model loading on network disks. The eight pairs below come from the original three-stage pipeline.

### What to look for

The red train in S01 and the orange cat in S02 are recognizable in both runs. In S03 the connector clip shows the kitten retreating from spilled juice. The original gives a clearer view of the glass tipping. S04 changes a shared scene into a split composition. Both S05 clips show winter fishing, with a wider river view in the original. Neither S06 clip clearly completes the umbrella-to-bookshop sequence. S07 preserves the paper boat in both runs, with clearer green matcha in the original. In S08 the original starts with a key in hand while the connector produces a ring-like object. The fixed 21-frame budget limits multi-action shots. These observations come from a visual review of development examples.

## Compare the same prompt and seed

The eight scenes were used during development. The links cover all eight for both the native umT5 and the direct Qwen4 connector arms. Other experimental arms are omitted. See the [prompts, settings, timing and memory](https://huggingface.co/alexever/Litho-Qwen4-Wan/blob/main/benchmark.json).

| Scene | Seed | Native Wan | Qwen4 → Wan |
|---|---:|---|---|
| S01 en baseline | 16000 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/01-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/01-apparatus.mp4) |
| S02 zh baseline | 16001 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/02-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/02-apparatus.mp4) |
| S03 causal spill | 16002 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/03-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/03-apparatus.mp4) |
| S04 dual binding | 16003 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/04-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/04-apparatus.mp4) |
| S05 zh idiom | 16004 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/05-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/05-apparatus.mp4) |
| S06 zh narrative | 16005 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/06-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/06-apparatus.mp4) |
| S07 counterfactual | 16006 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/07-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/07-apparatus.mp4) |
| S08 storyboard shift | 16007 | [Original](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/08-official.mp4) | [Apparatus](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/examples/08-apparatus.mp4) |

## What we learned

[GPU checks](examples/smoke.json) used cached upstream weights and an existing Python environment. The two H3 room clips contained unintended speech or piano-like tones. The [Drama comparison](https://huggingface.co/alexever/Litho-Qwen4-Drama/blob/main/comparison.json) shows regressions on short prompts. The inference CLI completed a short speech test with the released connector and tower.

The Wan bridge can be fitted with text alone using teacher features and frozen attention projections. H3 needed separate alignment of dialogue tags and dialogue content. Drama still trails the original speech model on the long reading. Each model card documents its own comparison and limitations. We have not established quality parity or measured a multi-generator serving speedup.

## Release boundaries

Original code and the released Wan connector are under [Apache 2.0](LICENSE). All four interface files are directly downloadable without signing in. The Drama release includes the adapted acoustic tower. Load the remaining upstream components separately. Consult the [H3 terms](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and [Fish Audio terms](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) before working with those upstream models.

## 中文导览

我们冻结同一个 Qwen4 主干，分别学习视频、音视频与语音生成接口。Wan 已开放连接器权重、训练脚本和八组同种子对比。H3 V4 连接器和 Drama 的连接器、声学塔均可直接下载。Drama 在短句上仍会重复音节，H3 可能生成额外的人声或音乐。三个接口独立训练，尚未验证跨主干直接互换。

[Explore the collection](https://huggingface.co/collections/alexever/litho-apparatus-6b31b0bad558bc54c065b72d) · **AC @ Pulseweave Lab**

**Powered by MiniMax H3** · **Built with Fish Audio**
