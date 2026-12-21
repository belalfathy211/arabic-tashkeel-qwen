"""Web page and API for the tashkeel model, made for a Hugging Face ZeroGPU Space."""

import spaces  # must be imported before torch

import gradio as gr

from main import DIACRITICS, build_vocab, diacritize, load_model

MAX_CHARS = 1000  # keeps one request well inside a visitor's daily GPU quota

# ZeroGPU attaches a real GPU only inside @spaces.GPU functions, so the adapter is
# merged on the CPU. The vocabulary is built here so that it uses no GPU time.
model, tokenizer = load_model("cpu")
model.to("cuda")
build_vocab(tokenizer)


def gpu_seconds(lines):
    """Upper limit on GPU time: about twice what an RTX 3060 needs."""
    return 10 + sum(map(len, lines)) // 40 + len(lines) // 6


@spaces.GPU(duration=gpu_seconds)
def run_model(lines):
    return diacritize(model, tokenizer, lines)


def add_tashkeel(text):
    """Add diacritics to Arabic text. Existing diacritics are replaced."""
    text = DIACRITICS.sub("", text or "").strip()
    if not text:
        raise gr.Error("اكتب نصًا أولًا. / Enter some text first.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"النص طويل جدًا. / Text is too long: {len(text)} characters, the limit is {MAX_CHARS}.")
    return "\n".join(run_model(text.splitlines()))


with gr.Blocks(title="Arabic Tashkeel") as demo:
    gr.Markdown(
        "# تشكيل النصوص العربية · Arabic Tashkeel\n"
        "Adds diacritics to Arabic text. Your letters are never changed. "
        "Names and word endings are the most common mistakes, so proofread the result."
    )
    source = gr.Textbox(label=f"النص · Text (up to {MAX_CHARS} characters)", lines=5, rtl=True)
    button = gr.Button("شكّل · Add tashkeel", variant="primary")
    result = gr.Textbox(label="النتيجة · Result", lines=5, rtl=True, buttons=["copy"])
    gr.Examples(
        [["ذهب الولد إلى المدرسة"],
         ["قالت وزارة الدفاع في الولايات المتحدة إن الاجتماع سيعقد في يونيو"]],
        source,
    )
    gr.Markdown(
        "[Code and results](https://github.com/belalfathy211/arabic-tashkeel-qwen) · "
        "Base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · "
        "Training data: [Synthetic-Arabic-Diacritization-Dataset]"
        "(https://huggingface.co/datasets/Muhammad7777/Synthetic-Arabic-Diacritization-Dataset), "
        "[tashkeelav2](https://huggingface.co/datasets/arbml/tashkeelav2), "
        "[QCRI diacritized Wikipedia](https://github.com/qcri/advancing-arabic-diacritization), Tashkeela"
    )
    button.click(add_tashkeel, source, result, api_name="tashkeel")

if __name__ == "__main__":
    demo.launch()
