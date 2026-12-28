# Litho Apparatus

> **Intelligence should be free to choose its body.**
> 智能应当拥有选择自己身体的自由。

**AC @ Pulseweave Lab**  ·  [GitHub](https://github.com/ac1982/Apparatus) · [Collection](https://huggingface.co/collections/alexever/litho-apparatus-6b31b0bad558bc54c065b72d) · [Wan](https://huggingface.co/alexever/Litho-Qwen4-Wan) · [H3](https://huggingface.co/alexever/Litho-Qwen4-H3) · [Drama](https://huggingface.co/alexever/Litho-Qwen4-Drama)

## Generation as Apparatus

Can a language model gain a new way to express an idea while its own weights stay fixed? We trained three separate connectors that turn hidden states of [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) into the inputs expected by independently trained generators.

| Study | What the connector learns | Parameters | Available here |
|---|---|---:|---|
| [Wan](https://huggingface.co/alexever/Litho-Qwen4-Wan) | Predict the length and conditioning sequence for a video diffusion model | 116,813,571 | [Weights](https://huggingface.co/alexever/Litho-Qwen4-Wan/resolve/main/connector.safetensors), [code](apparatus/wan.py), [training](training/README.md), paired clips |
| [H3](https://huggingface.co/alexever/Litho-Qwen4-H3) | Preserve dialogue boundaries while mapping text and vision features to audiovisual conditioning | 553,527,300 | [V4 weights](https://huggingface.co/alexever/Litho-Qwen4-H3), [rendering and training](training/h3), validation trace |
| [Drama](https://huggingface.co/alexever/Litho-Qwen4-Drama) | Generate speech hidden states causally from text and prior audio codes | 286,886,402 | [Training and evaluation](training/drama), [architecture](apparatus/drama.py). Weights withheld after audio review |

Each interface has its own parameters and input contract. Wan uses layers 20, 30 and 40. H3 and Drama also use a layer-zero signal with different extraction points. Switching language backbones would require new alignment and evaluation.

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

The connector passed strict weight loading and a finite-output check. The videos below come from the original three-stage pipeline. The standalone CLI combines those stages for one prompt and has not been validated end to end on a fresh GPU.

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

The Wan bridge can be fitted with text alone using teacher features and frozen attention projections. H3 needed separate alignment of dialogue tags and dialogue content. Drama still trails the original speech model on the long reading. Each model card documents its own comparison and limitations. We have not established quality parity or measured a multi-generator serving speedup.

## Release boundaries

Original code and the released Wan connector are under [Apache 2.0](LICENSE). No upstream model weights are bundled. H3 weights require access approval. Drama provides training code and evaluation results. The retrained checkpoint regressed on short utterances and remains unpublished. Consult the [H3 terms](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and [Fish Audio terms](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) before working with those upstream models.

## 中文导览

我们冻结同一个 Qwen4 主干，分别学习视频、音视频与语音生成接口。Wan 已开放连接器权重、训练脚本和八组同种子对比。H3 已提供 V4 权重申请、生成和训练方法。Drama 已提供训练方法和评测记录。重跑版在短句上出现重复，暂缓发布权重。三个接口独立训练，尚未验证跨主干直接互换。

[Explore the collection](https://huggingface.co/collections/alexever/litho-apparatus-6b31b0bad558bc54c065b72d) · **AC @ Pulseweave Lab**

**Powered by MiniMax H3** · **Built with Fish Audio**
