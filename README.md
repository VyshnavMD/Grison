# Grison

**Can a 49M-parameter model learn to chat while keeping the reading skills it learned during pretraining?**

Grison is a PyTorch language model trained from random initialization on roughly two billion tokens using free Kaggle GPUs. An RTX 3050 laptop with 6 GB of VRAM handles local checks. This first source release includes the architecture, training and evaluation code, a CPU notebook and regression tests.

[Open the notebook](Grison.ipynb) · [Run in Colab](https://colab.research.google.com/github/VyshnavMD/Grison/blob/main/Grison.ipynb) · [Compare experiments](RESULTS.md)

## Start with a CPU

Download [Grison.ipynb](Grison.ipynb) and import it into Kaggle or Jupyter with PyTorch installed. Run all cells with the GPU and internet switched off. The notebook builds three models and checks that changing a future token leaves earlier predictions unchanged. It uses random weights.

| Architecture | Query / KV heads | FFN width | Parameters |
|---|---:|---:|---:|
| Multi-head attention | 9 / 9 | 1,536 | 49,262,400 |
| Grouped-query attention | 9 / 3 | 1,536 | 44,838,720 |
| **Grison-50M** | **9 / 3** | **1,792** | **49,262,400** |

Sharing key and value heads frees 4,423,680 parameters. Grison uses that budget to widen the feed-forward layers. The [production configuration](configs/grison_50m_v2_gqa_ffn_16k.json) uses 10 layers, width 576, 512 tokens of context and a 16,384-token vocabulary. The [model](src/model_v2.py) implements RoPE, RMSNorm, SwiGLU and tied embeddings.

## Run the tests

Use Python 3.11 or 3.12 in a fresh virtual environment. Install a CPU build of PyTorch first if you want to avoid CUDA packages.

```sh
git clone https://github.com/VyshnavMD/Grison.git
cd Grison
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests cover causal masking, next-token alignment, parameter counts and checkpoint compatibility. Hardware and historical checkpoint tests can skip when prerequisites are unavailable.

## Explore the experiments

- [Pretraining](src/train_grison_mini.py) and [streaming data preparation](src/prepare_exp029_kaggle.py)
- [Instruction data and replay](src/prepare_sft_grison.py) and [assistant-only training](src/train_sft_grison.py)
- [Bits per byte](src/eval_bpb.py), [grounded QA in raw and chat prompts](src/eval_sft_v3.py) and [conversation probes](evals/grison_sft_probes.json)

This source snapshot excludes model weights, tokenizer artifacts, external corpora and frozen evaluation packs. The notebook and CPU checks run independently. Full training and exact benchmark reproduction require additional artifacts. The model makes factual errors and can respond unsafely. Treat it as a research prototype.

## Contributing

Try the CPU notebook on another platform or propose a small test for a failure case. In an issue, include your OS, PyTorch version, command, expected result and actual output. Remove credentials and private paths from logs. For benchmark changes, report both raw and chat scores and keep held-out prompts separate from training.

[MIT](LICENSE) covers original project code. External datasets remain subject to their own terms.
