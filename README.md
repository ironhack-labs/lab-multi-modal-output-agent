# Multi-Modal Output Agent

A LangChain ReAct agent that uses Groq as its reasoning brain and locally-run Stable Diffusion as a callable tool — so the LLM decides when and how to generate an image in response to a prompt.

→ [lab-multi-modal-output-agent.ipynb](lab-multi-modal-output-agent.ipynb)

## What it demonstrates

Most agent tutorials give the LLM access to search or calculator tools. This lab demonstrates the same pattern with a generative image model: Stable Diffusion is wrapped as a LangChain `@tool`, and the agent decides whether to invoke it through the standard ReAct loop (reason → act → observe → answer). The concept being illustrated is that tools don't have to return text — any callable that produces a useful output can be plugged into the agent interface. The notebook also runs SD v1.5, SDXL-Turbo, and FLUX.1-schnell as direct pipeline calls, which makes the quality and VRAM cost tradeoff between models visible. FLUX.1-schnell is built step by step (eight small steps, each with a one-line explanation) because it does not fit a 16 GB GPU if loaded the usual way.

## Key things worth noting

**LangChain 1.x removed the APIs this lab uses.** `AgentExecutor`, `create_react_agent`, and the `hub.pull` prompt pattern were all removed or restructured in LangChain 1.x. The dependency pins (`langchain<1.0.0`, `langchain-groq<1.0.0`) are load-bearing — removing them will break the notebook silently or with confusing import errors.

**`handle_parsing_errors=True` is not optional here.** Open-source LLMs (unlike GPT-4) occasionally break the expected ReAct output format. Without this flag, a single malformed response crashes the agent. With it, the agent self-corrects on the next iteration.

**Models must be freed from VRAM explicitly before loading the next one.** SD v1.5 occupies ~3 GB, SDXL-Turbo ~6 GB, FLUX.1-schnell ~11 GB (int8 transformer, 13.7 GB peak while generating). There is no automatic eviction — if you run cells out of order or skip the cleanup cells, you will hit OOM errors. The notebook uses `del pipe`, `gc.collect()`, and `torch.cuda.empty_cache()` between models to manage this.

**FLUX.1-schnell needs a low-memory loading sequence on a consumer GPU.** The four components together are ~31 GB in bf16 (the transformer alone is ~22 GB), against 16 GB of VRAM. A plain `from_pretrained` load crashed the kernel with no Python error: the quantized transformer and the ~9 GB T5 text encoder sat in system RAM at the same time. What works (measured on an RTX 4070 Ti SUPER, 16 GB):

1. Load only the text encoders (`transformer=None`), encode the prompt, and delete the encoders.
2. Load the transformer quantized to **int8** with `QuantoConfig(weights_dtype="int8")` and `device_map="cuda"` (~11 GB).
3. Build a pipeline around it with `text_encoder=None`, keep it on the GPU, and pass the pre-computed embeddings.

Two choices are not obvious. **int8, not fp8:** quanto's fp8 kernels are compiled at first use and need a CUDA toolkit and a C++ compiler (`CUDA_HOME is not set`); int8 runs on plain PyTorch ops. **No `enable_model_cpu_offload()`:** it does not move quanto's quantized weights correctly and fails with a device-mismatch error.

This is one way to run the lab, made possible by local hardware, and it took a lot of trial and error. A lab like this would normally run in the cloud (for example on Google Colab).

**Groq is text-only.** The LLM (Groq/llama-3.3-70b) handles reasoning only. It has no image output capability — all image generation happens locally via diffusers. The agent architecture separates these concerns cleanly: Groq decides what to generate, the local GPU generates it.

**Lazy-loading the pipeline prevents redundant VRAM allocation.** The SD v1.5 pipeline is wrapped in a `_get_sd_pipeline()` function that loads once and caches the result in a module-level variable. Without this, each agent invocation would reload ~4 GB of weights.

## Stack

| Component | Choice |
|---|---|
| Agent LLM | Groq `llama-3.3-70b-versatile` |
| Agent framework | LangChain `AgentExecutor` + ReAct (`<1.0.0`) |
| Image generation | SD v1.5, SDXL-Turbo, FLUX.1-schnell (local, via `diffusers`) |
| Quantization | `optimum-quanto` (int8 weights, for the FLUX transformer) |
| Runtime | PyTorch + CUDA 12.1 via conda |

## Requirements

- NVIDIA GPU with 8 GB+ VRAM (16 GB recommended for SDXL-Turbo; FLUX needs 16 GB: ~11 GB for the int8 transformer, 13.7 GB peak)
- ~50 GB free disk space for the model weight cache (SD v1.5 ~4 GB + SDXL-Turbo ~10 GB + FLUX.1-schnell ~34 GB)
- ~10 GB of free system RAM during the FLUX load (measured peak with the recipe above: 8.6 GB)
- Groq API key (free tier sufficient)
- For FLUX.1-schnell: a Hugging Face account that has accepted the license of the **gated** repo `black-forest-labs/FLUX.1-schnell`, and a read token
- On Windows: Developer Mode turned on (the Hugging Face cache uses symlinks; without it the download fails with `WinError 1314`)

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
   HF_TOKEN=hf_...                # required for FLUX.1-schnell (gated repo)
   HF_HOME=D:\huggingface-cache   # optional: redirect model cache off system drive
   ```

4. Install `optimum-quanto` manually, without its dependencies (a normal install upgrades `torch` and breaks the CUDA build):
   ```bash
   pip install "optimum-quanto<0.2.7" --no-deps
   ```

5. Open `lab-multi-modal-output-agent.ipynb` and select the **Python (multimodal-agent)** kernel. Run cells in order — the cleanup cells between models (`gc.collect()`, `torch.cuda.empty_cache()`) are necessary, not optional.

> **First run:** SD v1.5 (~4 GB), SDXL-Turbo (~10 GB) and FLUX.1-schnell (~34 GB) download on first use and cache locally. Set `HF_HOME` to a drive with enough space before running.
