# Access report (Phase 0)

Checked 13 December 2026 from a sandbox that could reach GitHub and PyPI, but not
Hugging Face, Ollama, Kaggle, the PyTorch index or umich.edu. "Web" means seen in search results only.

| Item | Access | License | Status |
|---|---|---|---|
| Mohler v2.0 | Official link cited in the literature: http://web.eecs.umich.edu/~mihalcea/downloads/ShortAnswerGrading_v2.0.zip (downloaded on the laptop 14 Dec 2026, sha256 5abee7ee804a2c5ae802b226230fb14c5bdb894f0f33bab6e20b4e7f1ed89247). A GitHub mirror (dbbrandt/short_answer_granding_capstone_project) downloaded. | The mirror's dataset README has no license or redistribution terms. A third-party Hugging Face upload (nkazi/MohlerASAG) is tagged CC-BY-4.0; I found nothing showing the authors granted it. | **Unresolved** |
| ASAP-SAS | https://www.kaggle.com/c/asap-sas/data, login required (web) | Competition rules; text not read | **Needs your Kaggle account and reading of the rules** |
| qwen3.5:4b | ollama.com/library/qwen3.5:4b (web), about 3.4 GB at Q4_K_M | Apache 2.0 (web) | Pulled; live test passed on the laptop (14 Dec 2026) |
| MiniCheck code | GitHub, commit b58b9fa | Apache 2.0 (read) | OK |
| MiniCheck-Flan-T5-Large weights | Hugging Face lytang/MiniCheck-Flan-T5-Large | MIT (web) | Download not tested |
| BAAI/bge-small-en-v1.5 | Hugging Face | MIT (third-party listing only) | Confirm on model card |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | Hugging Face | Not checked | Check on model card |
| torch 2.8.0 cu126 | PyTorch index | - | Installed; CUDA live test passed on the laptop |
| Open Data Structures (C++) | opendatastructures.org | CC BY (web) | Approved; download not tested |
| Programming Fundamentals | press.rebus.community | CC BY-SA 4.0 (web) | Approved; download not tested |
| SQuAD, HotpotQA | - | - | Not checked (optional) |

## Mohler mirror contents
From `scripts/mohler_stats.py`, output in `mohler_mirror_stats.txt`. The mirror has not been compared with the official file.
```
questions listed 87, kept 81, answers 2273
marks after rounding half up: {0: 23, 1: 14, 2: 134, 3: 279, 4: 396, 5: 1427}
always-5 baseline: exact 0.628, within 1 0.802
grader vs grader: exact 0.556, within 1 0.794, QWK (half up) 0.491
```
