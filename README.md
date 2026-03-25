# Multi-Modal Output Agent

A LangChain ReAct agent that uses Groq as its reasoning brain and locally-run Stable Diffusion as a callable tool — so the LLM decides when and how to generate an image in response to a prompt.

→ [lab-multi-modal-output-agent.ipynb](lab-multi-modal-output-agent.ipynb)

## What it demonstrates

Most agent tutorials give the LLM access to search or calculator tools. This lab demonstrates the same pattern with a generative image model: Stable Diffusion is wrapped as a LangChain `@tool`, and the agent decides whether to invoke it through the standard ReAct loop (reason → act → observe → answer). The concept being illustrated is that tools don't have to return text — any callable that produces a useful output can be plugged into the agent interface. The notebook also runs SD v1.5, SDXL-Turbo, and FLUX.1-schnell side by side as direct pipeline calls, which makes the quality and VRAM cost tradeoff between models visible.

## Key things worth noting

**LangChain 1.x removed the APIs this lab uses.** `AgentExecutor`, `create_react_agent`, and the `hub.pull` prompt pattern were all removed or restructured in LangChain 1.x. The dependency pins (`langchain<1.0.0`, `langchain-groq<1.0.0`) are load-bearing — removing them will break the notebook silently or with confusing import errors.

**`handle_parsing_errors=True` is not optional here.** Open-source LLMs (unlike GPT-4) occasionally break the expected ReAct output format. Without this flag, a single malformed response crashes the agent. With it, the agent self-corrects on the next iteration.

**Models must be freed from VRAM explicitly before loading the next one.** SD v1.5 occupies ~3 GB, SDXL-Turbo ~6 GB, FLUX.1-schnell ~12 GB (with fp8 quantization). There is no automatic eviction — if you run cells out of order or skip the cleanup cells, you will hit OOM errors. The notebook uses `del pipe`, `gc.collect()`, and `torch.cuda.empty_cache()` between models to manage this.

**FLUX.1-schnell requires fp8 quantization to run on consumer GPUs.** Loading it at full precision requires ~24 GB VRAM. The notebook uses `QuantoConfig(weights_dtype="float8")` to quantize weights as they load from disk, bringing peak memory down to ~12 GB — still at the high end for a single consumer card.

**Groq is text-only.** The LLM (Groq/llama-3.3-70b) handles reasoning only. It has no image output capability — all image generation happens locally via diffusers. The agent architecture separates these concerns cleanly: Groq decides what to generate, the local GPU generates it.

**Lazy-loading the pipeline prevents redundant VRAM allocation.** The SD v1.5 pipeline is wrapped in a `_get_sd_pipeline()` function that loads once and caches the result in a module-level variable. Without this, each agent invocation would reload ~4 GB of weights.

## Stack

| Component | Choice |
|---|---|
| Agent LLM | Groq `llama-3.3-70b-versatile` |
| Agent framework | LangChain `AgentExecutor` + ReAct (`<1.0.0`) |
| Image generation | SD v1.5, SDXL-Turbo, FLUX.1-schnell (local, via `diffusers`) |
| Quantization | `optimum-quanto` (fp8, for FLUX) |
| Runtime | PyTorch + CUDA 12.1 via conda |

## Requirements

- NVIDIA GPU with 8 GB+ VRAM (16 GB recommended for SDXL-Turbo; FLUX needs ~12 GB with fp8 quantization)
- ~15 GB free disk space for model weight cache
- Groq API key (free tier sufficient)

## How to run

1. Create the conda environment (includes PyTorch with CUDA — do not use pip for this):
   ```bash
   conda env create -f environment.yml
   conda activate multimodal-agent
   ```

2. Register the Jupyter kernel:
   ```bash
   python -m ipykernel install --user --name multimodal-agent --display-name "Python (multimodal-agent)"
   ```

3. Copy `.env.example` to `.env` and fill in:
   ```
   GROQ_API_KEY=gsk_...
   HF_HOME=D:\huggingface-cache   # optional: redirect model cache off system drive
   ```

4. Open `lab-multi-modal-output-agent.ipynb` and select the **Python (multimodal-agent)** kernel. Run cells in order — the cleanup cells between models (`gc.collect()`, `torch.cuda.empty_cache()`) are necessary, not optional.

> **First run:** SD v1.5 (~4 GB) and SDXL-Turbo (~10 GB) download on first use and cache locally. Set `HF_HOME` to a drive with enough space before running.
