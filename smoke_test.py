"""Smoke test: validates the `cas` env and a tiny end-to-end path.

Run inside the `cas` env:
    uva cas && python smoke_test.py
"""

import torch
import transformers
import datasets


def main() -> None:
    print(f"torch        {torch.__version__}")
    print(f"transformers {transformers.__version__}")
    print(f"datasets     {datasets.__version__}")

    cuda = torch.cuda.is_available()
    print(f"cuda         {cuda} {torch.cuda.get_device_name(0) if cuda else ''}")

    # Tiny end-to-end: tokenize -> forward pass on a small model.
    from transformers import AutoModel, AutoTokenizer

    name = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name)
    if cuda:
        model = model.cuda()

    enc = tok("code as search", return_tensors="pt")
    if cuda:
        enc = {k: v.cuda() for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    print(f"forward pass OK, hidden shape {tuple(out.last_hidden_state.shape)}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
