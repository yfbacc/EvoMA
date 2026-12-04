# EvoMA

**Evolving Entity Memory Agent for Consistent Long Video Generation**

[![arXiv 2612.00098](https://img.shields.io/badge/arXiv-2612.00098-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.00098) [![Project Page](https://img.shields.io/badge/Project-Page-2563eb?style=flat-square)](https://yfbacc.github.io/EvoMA/) [![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-007ec6?style=flat-square)](https://huggingface.co/YUANHENG666/EvoMA) [![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-007ec6?style=flat-square)](https://huggingface.co/datasets/YUANHENG666/EvoVideoBench) [![License CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-909090?style=flat-square)](LICENSE)

EvoMA tracks how characters, scenes and objects change across shots. After each clip, a writer proposes memory updates, a verifier checks them against the generated frames, and a retriever selects visual references for the next shot. In interactive generation, users can introduce edits at shot boundaries.

## Demo

https://github.com/user-attachments/assets/e385ea57-2d5c-4c77-8a8b-e57a7d2df278

## Overview

![EvoMA architecture](assets/method_overview.png)

## Installation

Clone the repository and install the inference dependencies with uv and Python 3.12.

```bash
git clone https://github.com/yfbacc/EvoMA.git
cd EvoMA
uv sync --locked --python 3.12
uv tool install huggingface_hub  # Provides the hf CLI for model downloads
```

## LoRA adapters

The memory backbone is `Qwen/Qwen3-VL-8B-Instruct`. To run the paper's GRPO policy, serve the following three roles through OpenAI-compatible multimodal endpoints.

| Role | Model |
| --- | --- |
| Writer | Base model + `models/writer/` LoRA (step 50) |
| Verifier | Base model |
| Retriever | Base model + `models/retriever/` LoRA (step 25) |

Download the public [Qwen base model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) from the EvoMA repository root. This includes the tokenizer and multimodal processor shared by all three roles.

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct
```

Download the writer and retriever LoRA adapters from [Hugging Face](https://huggingface.co/YUANHENG666/EvoMA).

```bash
hf download YUANHENG666/EvoMA --local-dir models
```

This places `adapter_config.json` and `adapter_model.safetensors` in each role directory listed above. Load each LoRA separately on the base model. For servers that require merged weights, use the [merge utility](tools/merge_qwen3vl_lora.py).

## Generate a video

Copy `.env.example` to `.env`. Set the planner endpoint, memory endpoints and WaveSpeed API key. The presets use GPT Image 2.5 Flare for keyframes, MiniMax H3 for Long clips and Wan2.1 for Interactive clips. [Long preset](configs/long.yaml) · [Interactive preset](configs/interactive.yaml)

```bash
# After filling in .env
set -a
. ./.env
set +a

uv run --locked python generate.py --suite interactive --case-id t2v_stream_edit_001 --policy grpo
```

The video and per-shot artifacts are written under `outputs/interactive/t2v_stream_edit_001/grpo/prompt_only_v1/`. Use `--policy base` to run all three memory roles on the base model or `--language zh` for the Chinese scripts. For multiple cases, use the [batch runner](benchmarks/run_evovideo.py).

## EvoVideoBench

Both suites include English and Chinese scripts, entity annotations and initial reference images.

| Suite | Cases | Shots | What it measures |
| --- | ---: | ---: | --- |
| [Long](benchmarks/long/) | 32 | 384 | Entity identity and state in shot-opening frames and conditioning references |
| [Interactive](benchmarks/interactive/) | 20 | 240 | Whether each of 60 user edits appears at the designated shot and persists in later shots |

The benchmark is also available on [Hugging Face](https://huggingface.co/datasets/YUANHENG666/EvoVideoBench), where you can preview both suites. The same files are included in this repository, so no additional download is needed after cloning it.

To download the original JSON and PNG files separately:

```bash
hf download YUANHENG666/EvoVideoBench --repo-type dataset \
  --include "long/**" "interactive/**" \
  --local-dir data/EvoVideoBench
```

See the [dataset card](https://huggingface.co/datasets/YUANHENG666/EvoVideoBench#load) for loading cases with Hugging Face Datasets. The evaluation commands below use the bundled files under `benchmarks/`.

To score the Interactive example above, set `DASHSCOPE_API_KEY` for the Qwen3.7-Plus judge and run:

```bash
source .venv/bin/activate
python benchmarks/prepare_media.py --suite interactive --case-id t2v_stream_edit_001 \
  --method evoma-grpo --shots-dir outputs/interactive/t2v_stream_edit_001/grpo/prompt_only_v1/shots \
  --output-dir scores/interactive-001
python benchmarks/evaluate.py --suite interactive --media scores/interactive-001/media.json \
  --output scores/interactive-001/judgments.csv
python benchmarks/aggregate.py --suite interactive --scores scores/interactive-001/judgments.csv
```

For Long, prepare the frames with `--suite long` and review the anchors in `media.json` before scoring. Record the earliest one-based shot where each entity is clearly identifiable (or `null`) and a short location hint. To score conditioning references, export the selected images with [prepare_references.py](benchmarks/prepare_references.py), then pass its `used-refs.json` to the evaluator with `--domain reference`.

## Training

The release includes the writer and retriever training code. The original training and development data are not included. To train on your own samples, use a separate Python 3.11 environment with PyTorch 2.8.0, torchvision 0.23.0 and the [training requirements](training/requirements.txt). The paper used four H800 GPUs.

Set `DATA_ROOT` to your dataset directory. The writer reads `writer/train.jsonl`, matching `writer/teacher/train.jsonl` reward targets and the referenced memory snapshots and images. It also uses `DASHSCOPE_API_KEY` for its text judge. The retriever reads precomputed memory contexts and target selections from `retriever/train.jsonl`.

```bash
scripts/train_writer.sh --run-dir runs/writer
scripts/train_retriever.sh --run-dir runs/retriever
```

## License

EvoMA's original contributions are licensed under [CC BY-NC 4.0](LICENSE).

## Citation

If you find EvoMA useful in your research, please cite our paper.

```bibtex
@misc{jia2026evomaevolvingentitymemory,
      title={EvoMA: Evolving Entity Memory Agent for Consistent Long Video Generation},
      author={Yifei Jia and Pengjun Fang and Yazhou Xing and Jingyi Fa and Junhong Ruan and Runtao Liu and Yingqing He and Yaguang Wu and Xiangjun Huang and Qifeng Chen},
      year={2026},
      eprint={2612.00098},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.00098},
}
```
