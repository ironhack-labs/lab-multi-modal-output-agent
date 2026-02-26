![logo_ironhack_blue 7](https://user-images.githubusercontent.com/23629340/40541063-a07a0a8a-601a-11e8-91b5-2f13e4e6b441.png)

# Lab | Multi-modal output agent

Build a multi-modal agent that uses an open-source LLM (via Groq) to reason about prompts and generate images locally using Stable Diffusion on your GPU.

---

## Requirements

- NVIDIA GPU with 8 GB+ VRAM (16 GB recommended for SDXL-Turbo)
- [Miniconda or Anaconda](https://docs.conda.io/en/latest/miniconda.html)
- A free [Groq API key](https://console.groq.com)
- ~15 GB free disk space (model weights cache)

---

## Setup

### 1. Clone the repo

```bash
git clone <repo-url>
cd lab-multi-modal-output-agent
```

### 2. Create the conda environment

This installs Python 3.11, PyTorch with CUDA 12.1, and all dependencies:

```bash
conda env create -f environment.yml
conda activate multimodal-agent
```

### 3. Install the Jupyter kernel

```bash
python -m ipykernel install --user --name multimodal-agent --display-name "Python (multimodal-agent)"
```

### 4. Configure environment variables

Copy the example and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env`:

```
GROQ_API_KEY=gsk_...
HF_HOME=D:\huggingface-cache   # optional: redirect model cache off your system drive
```

> **Note:** `HF_HOME` controls where Hugging Face downloads model weights.
> SD v1.5 ≈ 4 GB, SDXL-Turbo ≈ 10 GB. Point this to a drive with enough space.

### 5. Open the notebook

In VS Code, open `lab-multi-modal-output-agent.ipynb` and select the **Python (multimodal-agent)** kernel.

Or launch Jupyter directly:

```bash
jupyter notebook lab-multi-modal-output-agent.ipynb
```

---

## Dependency notes

Key version pins in `requirements.txt` / `environment.yml`:

| Package | Pin | Reason |
|---|---|---|
| `langchain` | `<1.0.0` | 1.x removed `AgentExecutor` and `create_react_agent` |
| `langchain-groq` | `<1.0.0` | Must match langchain-core 0.3.x |
| `transformers` | `<5.0.0` | 5.x removed `MT5Tokenizer`, breaking diffusers imports |
| `ipykernel` | `>=6.29.0,<7.0.0` | 7.x has compatibility issues with VS Code Jupyter extension |

If you need to install pip dependencies into an existing environment manually:

```bash
pip install -r requirements.txt
```

> PyTorch is **not** in `requirements.txt` — it must be installed via conda (pytorch channel) to get proper CUDA support. It is already included in `environment.yml`.

---

## Deliverables

- Completed notebook with your own prompts added to the **Your Prompts** section at the end.

## Submission

- Upon completion, add your deliverables to git.
- Then commit git and push your branch to the remote.
- Make a pull request and paste the PR link in the submission field in the Student Portal.

<br>

**Good luck!**
