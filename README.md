# A tiny SLM with DeepSeek components

One Colab notebook that builds the three main DeepSeek-V2 and V3 changes at toy scale, trains the result on
TinyStories next to a plain GPT, and measures what each change buys:

- **Multi-Head Latent Attention (MLA):** caches one small latent vector per token instead of full keys and
  values. Here the KV cache is 4.8 times smaller, and the notebook checks that decoding with it is exact.
- **DeepSeekMoE:** 1 shared expert plus 8 fine-grained routed experts (top 2), balanced with DeepSeek-V3's
  bias method instead of an auxiliary loss.
- **Multi-Token Prediction (MTP):** a depth-1 module that also predicts the token after next.

Both models see the same batches in the same order. The DeepSeek model stores 23.97M parameters but runs 11.81M
per token, matched to the GPT's 12.30M.

**Open in Colab:** https://colab.research.google.com/github/Vizuara-AI-Lab/slm-deepseek-components/blob/main/tinystories_deepseek_components.ipynb
(Runtime, then Change runtime type, then T4 GPU; then Run all.)

## Files

| File | What it is |
|---|---|
| `tinystories_deepseek_components.ipynb` | The notebook. |
| `cells_*.py`, `build_notebook.py` | The notebook's source; `python3 build_notebook.py` rebuilds it. |
| `modal_run.py` | Runs the whole notebook on one Modal T4 (`modal run modal_run.py`). |

Set the environment variable `SMOKE=1` to run every cell on a CPU in a few minutes with tiny settings.

Part of Vizuara's *Build SLM from Scratch* course. The plain-GPT version is explained line by line in Lecture 4.
