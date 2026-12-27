"""Thin wrapper around Hugging Face causal LMs.

Provides the two primitives the experiment needs:

* ``generate``  – sampling / greedy decoding for free-form answers.
* ``score``     – teacher-forced log-likelihood of a continuation given a
                   context, used for likelihood-based multiple-choice scoring.
"""
from __future__ import annotations

# Import order matters on this machine: scikit-learn must be imported before
# torch/transformers to avoid a heap corruption in the Windows DLL loader.
import sklearn  # noqa: F401

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class CausalLM:
    def __init__(self, name: str, device: str | None = None, dtype=None):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # required for batched generation
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        num_return_sequences: int = 1,
        do_sample: bool = False,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> list[list[str]]:
        """Return ``num_return_sequences`` completions for each prompt."""
        if seed is not None:
            torch.manual_seed(seed)
        enc = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024
        ).to(self.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            num_return_sequences=num_return_sequences,
        )
        if do_sample:
            gen_kwargs.update(
                do_sample=True, temperature=temperature, top_p=top_p
            )
        else:
            gen_kwargs.update(do_sample=False)
        out = self.model.generate(**enc, **gen_kwargs)
        prompt_len = enc["input_ids"].shape[1]
        texts = self.tokenizer.batch_decode(
            out[:, prompt_len:], skip_special_tokens=True
        )
        n = len(prompts)
        grouped = [texts[i * num_return_sequences: (i + 1) * num_return_sequences] for i in range(n)]
        return grouped

    # ------------------------------------------------------------------ #
    # Likelihood scoring
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def score(self, contexts: list[str], continuations: list[str]) -> list[tuple[float, int]]:
        """Teacher-forced log-likelihood of each continuation.

        Returns a list of ``(sum_logprob, n_continuation_tokens)`` pairs.
        """
        assert len(contexts) == len(continuations)
        enc_ctx = [self.tokenizer(c, add_special_tokens=False)["input_ids"] for c in contexts]
        enc_con = [self.tokenizer(c, add_special_tokens=False)["input_ids"] for c in continuations]

        seqs = [ctx + con for ctx, con in zip(enc_ctx, enc_con)]
        max_len = max(len(s) for s in seqs)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[i, : len(s)] = 1
        input_ids = input_ids.to(self.device)
        attn = attn.to(self.device)

        logits = self.model(input_ids=input_ids, attention_mask=attn).logits.float()
        logprobs = torch.log_softmax(logits[:, :-1], dim=-1)
        targets = input_ids[:, 1:]
        tok_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        out = []
        for i, (ctx, con) in enumerate(zip(enc_ctx, enc_con)):
            start = len(ctx)
            end = start + len(con)
            vals = tok_lp[i, start - 1: end - 1]
            out.append((float(vals.sum().item()), max(len(con), 1)))
        return out
