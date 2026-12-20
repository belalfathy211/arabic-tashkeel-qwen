# Arabic Tashkeel

Adds diacritics (tashkeel) to Arabic text, using Qwen2.5-1.5B-Instruct with a fine-tuned LoRA adapter. The output always keeps your original letters; only the diacritics are added.

```
Input:   قالت وزارة الدفاع في الولايات المتحدة إن الاجتماع سيعقد في يونيو
Output:  قَالَتْ وِزَارَةُ الدِّفَاعِ فِي الْوِلَايَاتِ الْمُتَّحِدَةِ إِنَّ الِاجْتِمَاعَ سَيُعْقَدُ فِي يُونْيُو
```

## Requirements

- Python 3.12
- About 10 GB of free disk space
- 8 GB of RAM
- Optional: an NVIDIA graphics card, which makes it much faster

## Install

Install [Git LFS](https://git-lfs.com) first, because the adapter weights are stored with it. Then download the project:

```bash
git lfs install
git clone https://github.com/belalfathy211/arabic-tashkeel-qwen.git
cd arabic-tashkeel-qwen
```

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To use an NVIDIA card on Windows, first install PyTorch 2.15.0 with the command that [pytorch.org](https://pytorch.org/get-started/locally/) gives for your card, then run the last line above.

## Run

One text:

```bash
python main.py "ذهب الولد إلى المدرسة"
```

A UTF-8 text file with one paragraph per line:

```bash
python main.py --file input.txt --output output.txt
```

The first run downloads the base model (about 3 GB). After that, the model is loaded from disk.

## Accuracy

| Text | Letters with a wrong diacritic |
|---|---|
| News | 1.7% |
| General modern Arabic | 3.2% |
| Classical Arabic | 2.7% |

Names and word endings are the most common mistakes, so proofread anything you publish.

## Files

| File | Purpose |
|---|---|
| `main.py` | The whole program |
| `adapter/` | The fine-tuned weights |
| `requirements.txt` | Python packages |
