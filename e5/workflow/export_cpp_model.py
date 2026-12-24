"""Export the local E5 checkpoint and WordPiece vocabulary for example.cpp."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "model")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, attn_implementation="eager").eval()

    class Encoder(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=False,
            )[0]

    sample = tokenizer(
        ["query: hello world", "passage: a test"],
        max_length=256,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        trace = getattr(torch.jit, "trace", torch.jit._trace.trace)
        traced = trace(
            Encoder(model),
            (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
            strict=False,
        )
    traced.save(str(args.model_dir / "model.ts"))

    vocab = tokenizer.get_vocab()
    ordered = [None] * len(vocab)
    for token, index in vocab.items():
        ordered[index] = token
    if any(token is None or "\n" in token for token in ordered):
        raise ValueError("Invalid WordPiece vocabulary")
    (args.model_dir / "vocab.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")
    print(f"Exported model.ts and vocab.txt to {args.model_dir}")


if __name__ == "__main__":
    main()
