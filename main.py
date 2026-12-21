"""Add diacritics (tashkeel) to Arabic text.

    python main.py "ذهب الولد إلى المدرسة"
    python main.py --file input.txt --output output.txt    # one paragraph per line
"""

import argparse
import functools
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = Path(__file__).resolve().parent / "adapter"

# The model was trained with exactly this prompt: do not edit it.
SYSTEM_PROMPT = """
You are an Arabic diacritization assistant.

Your task is to add Arabic diacritics (Tashkeel)
to the input Arabic text.

Strict rules:
- Only add Arabic diacritic marks to existing characters.
- Do not change, delete, insert, or replace any original character.
- Do not change the spelling of any word.
- Preserve all whitespace and punctuation.
- Add diacritics according to the grammatical and contextual meaning.
- Diacritize the entire text, including word endings when appropriate.
- Return only the resulting Arabic text.
"""

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")


def load_model(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=device)
    model = PeftModel.from_pretrained(model, str(ADAPTER), torch_device=device).merge_and_unload()
    return model.eval(), tokenizer


# Letter locking: at every step, only tokens that keep the original letters and add
# valid diacritics are allowed. It works on UTF-8 bytes because one token can hold
# several letters and marks, or only part of a character.
SHADDA, SUKUN = 0x91, 0x92  # second byte of each mark; the first is always 0xD9
VOWELS = {*range(0x8B, 0x91), 0xB0}  # tanween, fatha, damma, kasra, dagger alif


class LetterLock:
    """Accepts exactly `text` plus diacritics on its Arabic letters.

    State = (i, marks, pending): i bytes of the text are written; marks on the current
    letter (0 none, 1 shadda, 2 vowel, 3 full); pending = wrote 0xD9, which may start
    either a mark or the next letter.
    """

    def __init__(self, text):
        self.target = text.encode()
        self.letter_ends = set()  # byte positions where a mark may follow
        n = 0
        for c in text:
            n += len(c.encode())
            if "\u0600" <= c <= "\u06FF" and c.isalpha():
                self.letter_ends.add(n)
        # The text, at most two 2-byte marks per letter, and the end token.
        self.max_tokens = len(self.target) + 4 * len(self.letter_ends) + 1

    def step(self, state, byte):
        """The next state, or None if `byte` is not allowed."""
        i, marks, pending = state
        if pending:
            if i in self.letter_ends:
                if byte == SHADDA and marks in (0, 2):
                    return i, marks | 1, False
                if byte in VOWELS and marks in (0, 1):
                    return i, marks | 2, False
                if byte == SUKUN and marks == 0:
                    return i, 3, False
            if self.target[i : i + 2] == bytes((0xD9, byte)):
                return i + 2, 0, False
            return None
        next_byte = self.target[i] if i < len(self.target) else None
        if byte == 0xD9 and (next_byte == 0xD9 or (i in self.letter_ends and marks != 3)):
            return i, marks, True
        return (i + 1, 0, False) if byte == next_byte else None

    def allowed_tokens(self, state, trie):
        """Ids of all tokens whose bytes keep the output valid."""
        ids, stack = [], [(trie, state)]
        while stack:
            (children, _), state = stack.pop()
            for byte, child in children.items():
                new_state = self.step(state, byte)
                if new_state is not None:
                    ids += child[1]
                    stack.append((child, new_state))
        return ids


@functools.cache
def build_vocab(tokenizer):
    """The bytes of every token, and a trie of them: node = ({byte: node}, [token ids])."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    to_byte = {chr(b): b for b in printable} | {chr(256 + k): b for k, b in enumerate(others)}
    token_bytes, trie = {}, ({}, [])
    for token, token_id in tokenizer.get_vocab().items():
        if token_id in tokenizer.added_tokens_decoder:
            continue
        token_bytes[token_id] = bytes(to_byte[c] for c in token)
        node = trie
        for b in token_bytes[token_id]:
            node = node[0].setdefault(b, ({}, []))
        node[1].append(token_id)
    return token_bytes, trie


class LetterLockProcessor:
    """Applies one LetterLock per text in the batch during generation."""

    def __init__(self, vocab, eos, texts, prompt_len):
        self.token_bytes, self.trie = vocab
        self.eos = eos
        self.locks = [LetterLock(t) for t in texts]
        self.states = [(0, 0, False)] * len(texts)  # None once a text is finished
        self.seen = prompt_len

    def __call__(self, input_ids, scores):
        new_tokens = input_ids[:, self.seen :].tolist()
        self.seen = input_ids.shape[1]
        masked = torch.full_like(scores, float("-inf"))
        for row, lock in enumerate(self.locks):
            for token in new_tokens[row]:
                if self.states[row] is None or token not in self.token_bytes:
                    self.states[row] = None
                    break
                for b in self.token_bytes[token]:
                    self.states[row] = lock.step(self.states[row], b)
            state = self.states[row]
            ids = [] if state is None else lock.allowed_tokens(state, self.trie)
            if state is None or (state[0] == len(lock.target) and not state[2]):
                ids.append(self.eos)
            ids = torch.tensor(ids, device=scores.device)
            masked[row, ids] = scores[row, ids]
        return masked


@torch.inference_mode()
def diacritize(model, tokenizer, texts, batch_size=8):
    """Return `texts` with diacritics added. Existing diacritics are replaced."""
    texts = [DIACRITICS.sub("", t).strip() for t in texts]
    results = [""] * len(texts)
    vocab = build_vocab(tokenizer)
    # Skip blank lines, and group texts of similar length for speed.
    order = sorted((i for i, t in enumerate(texts) if t), key=lambda i: -len(tokenizer(texts[i]).input_ids))
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": texts[i]}],
                tokenize=False, add_generation_prompt=True)
            for i in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        lock = LetterLockProcessor(vocab, tokenizer.eos_token_id, [texts[i] for i in batch], prompt_len)
        output = model.generate(
            **inputs, logits_processor=[lock], max_new_tokens=max(l.max_tokens for l in lock.locks),
            do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id)
        for i, tokens in zip(batch, output[:, prompt_len:]):
            results[i] = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return results


def main():
    parser = argparse.ArgumentParser(description="Add diacritics (tashkeel) to Arabic text.")
    parser.add_argument("text", nargs="*", help="Arabic text")
    parser.add_argument("--file", type=Path, help="text file with one paragraph per line")
    parser.add_argument("--output", type=Path, help="save the result here instead of printing it")
    args = parser.parse_args()
    if bool(args.text) == bool(args.file):
        parser.error("give either a text or --file")
    texts = args.file.read_text(encoding="utf-8-sig").splitlines() if args.file else [" ".join(args.text)]
    result = "\n".join(diacritize(*load_model(), texts)) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")  # needed on Windows
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
