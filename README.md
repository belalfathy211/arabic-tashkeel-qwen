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

## Put it online

`space/` holds a web page and API for a [Hugging Face ZeroGPU Space](https://huggingface.co/docs/hub/spaces-zerogpu). Sign in with `hf auth login` (write token), then:

```bash
space/deploy.sh <hf-username>/arabic-tashkeel
```

A new Space starts private. Make it public in its settings once it works.

## Results

Share of letters with a wrong diacritic (lower is better):

| Test set | Texts | Tashkeel Transformer | Qwen, classical data only | **This model** |
|---|---|---|---|---|
| News | 146 | 8.0% | 8.7% | **1.7%** |
| News 2024 | 356 | 10.1% | 9.7% | **1.5%** |
| General modern Arabic | 454 | 7.7% | 8.0% | **3.2%** |
| Classical Arabic | 200 | 3.7%* | **2.2%** | 2.7% |

Share of words with at least one wrong diacritic, ignoring differences that are only writing conventions:

| Test set | Tashkeel Transformer | Qwen, classical data only | **This model** |
|---|---|---|---|
| News | 24.8% | 20.9% | **6.2%** |
| News 2024 | 30.0% | 24.1% | **5.5%** |
| General modern Arabic | 22.0% | 20.0% | **9.9%** |
| Classical Arabic | 8.4%* | **6.1%** | 7.2% |

- **Tashkeel Transformer** is my earlier [25M-parameter model built from scratch](https://github.com/belalfathy211/Tashkeel-Transformer). It reads at most 256 characters at a time, so longer texts were split.
- **Qwen, classical data only** is an earlier adapter, trained on 30,000 classical examples. It is not included here. Both Qwen models were tested with letter locking, which allows only diacritics to be added.
- \* Not a fair comparison: 199 of the 200 classical texts overlap with that model's training data.

Without fine-tuning, Qwen2.5-1.5B-Instruct gets 80.6% of letters wrong on News.

Names and word endings are the most common mistakes, so proofread anything you publish.

## Data

The adapter was trained on 40,000 examples. Any example sharing a run of eight words with a test text was removed.

| Training source | Type | Examples |
|---|---|---|
| [Synthetic-Arabic-Diacritization-Dataset](https://huggingface.co/datasets/Muhammad7777/Synthetic-Arabic-Diacritization-Dataset) | Modern news | 18,000 |
| [tashkeelav2](https://huggingface.co/datasets/arbml/tashkeelav2) | Classical | 10,000 |
| [QCRI diacritized Wikipedia](https://github.com/qcri/advancing-arabic-diacritization) | Modern encyclopedia | 7,000 |
| Tashkeela (local copy) | Classical | 5,000 |

The two modern sources were diacritized by software and do not state a license. Check with their authors before commercial use.

| Test set | Source |
|---|---|
| News, General modern Arabic | [SadeedDiac-25](https://huggingface.co/datasets/Misraj/SadeedDiac-25) |
| News 2024 | [WikiNews-2024, by QCRI](https://github.com/qcri/advancing-arabic-diacritization) |
| Classical Arabic | Tashkeela (local copy), test split |

Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

## Files

| File | Purpose |
|---|---|
| `main.py` | The whole program |
| `adapter/` | The fine-tuned weights |
| `requirements.txt` | Python packages |
| `space/` | Web page for Hugging Face Spaces, and its deploy script |
