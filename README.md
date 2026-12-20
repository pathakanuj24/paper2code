# Paper → Code

Research papers, turned into runnable code: one paper at a time, with the equations mapped line by line to PyTorch and a small experiment you can run yourself.

From [@iamanuj.ai](https://www.instagram.com/iamanuj.ai/).

| # | Paper | Notebook |
|---|---|---|
| 01 | **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer**, Shazeer et al., 2017 ([arXiv:1701.06538](https://arxiv.org/abs/1701.06538)) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pathakanuj24/paper2code/blob/main/01-mixture-of-experts/moe.ipynb) |

## 01 · Mixture of Experts

- `moe.ipynb`: noisy top-k gating (Eq. 3–5), the MoE layer (Eq. 1), the importance loss (Eq. 6–7), and a run that shows every token getting exactly 2 of 8 experts. Section 5 trains a tiny MoE language model on Tiny Shakespeare and shows what each expert learned on its own.
- `train_lm.py`: the same Shakespeare experiment as a script (`python train_lm.py`, about 3 minutes on a laptop GPU).

Expert numbers change from run to run; look for the pattern (names, line breaks, punctuation, sentence openers), not the index.

Requirements: `torch`, `matplotlib` (Colab has both).
