---
title: Arabic Tashkeel
emoji: ✍️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
short_description: Add diacritics (tashkeel) to Arabic text
models:
  - Qwen/Qwen2.5-1.5B-Instruct
datasets:
  - Muhammad7777/Synthetic-Arabic-Diacritization-Dataset
  - arbml/tashkeelav2
---

# Arabic Tashkeel

Adds diacritics to Arabic text with Qwen2.5-1.5B-Instruct and a fine-tuned LoRA adapter.
Code, results and data sources: [GitHub](https://github.com/belalfathy211/arabic-tashkeel-qwen).
