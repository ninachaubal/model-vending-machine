from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass
class PromptConditioning:
    pooled: torch.Tensor  # [B, 384] float32
    tokens: torch.Tensor  # [B, T, 384] float32
    mask: torch.Tensor    # [B, T] bool (True where valid)


class PromptEncoder:
    """Offline semantic prompt embedder backed by cached BAAI/bge-small-en-v1.5."""

    DEFAULT_MODEL_ID = "BAAI/bge-small-en-v1.5"
    EMBED_DIM = 384
    DEFAULT_MAX_TOKENS = 48

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cpu",
        use_hash_fallback: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.use_hash_fallback = use_hash_fallback
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self.use_hash_fallback or self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=True
            )
            model = AutoModel.from_pretrained(self.model_id, local_files_only=True)
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=False
            )
            model = AutoModel.from_pretrained(self.model_id, local_files_only=False)
        self._model = model.eval().to(self.device)
        self._model.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, prompts: Sequence[str]) -> torch.Tensor:
        return self.encode_with_tokens(prompts).pooled

    @torch.inference_mode()
    def encode_with_tokens(
        self,
        prompts: Sequence[str],
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> PromptConditioning:
        if not prompts:
            return PromptConditioning(
                pooled=torch.empty((0, self.EMBED_DIM), dtype=torch.float32),
                tokens=torch.empty((0, max_tokens, self.EMBED_DIM), dtype=torch.float32),
                mask=torch.empty((0, max_tokens), dtype=torch.bool),
            )
        if self.use_hash_fallback:
            pooled_list, tok_list, mask_list = [], [], []
            for p in prompts:
                pl, tk, mk = self._hash_embed_tokens(p, max_tokens=max_tokens)
                pooled_list.append(pl)
                tok_list.append(tk)
                mask_list.append(mk)
            return PromptConditioning(
                pooled=torch.stack(pooled_list),
                tokens=torch.stack(tok_list),
                mask=torch.stack(mask_list),
            )

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        encoded = self._tokenizer(
            list(prompts),
            padding="max_length",
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        )
        attn_mask = encoded["attention_mask"].bool().cpu()
        encoded_dev = {k: v.to(self.device) for k, v in encoded.items()}
        outputs = self._model(**encoded_dev)
        hidden = F.normalize(outputs.last_hidden_state.float(), dim=-1).cpu()
        cls_emb = hidden[:, 0]
        return PromptConditioning(
            pooled=cls_emb,
            tokens=hidden,
            mask=attn_mask,
        )

    @classmethod
    def _hash_vec(cls, token: str) -> torch.Tensor:
        vec = torch.zeros(cls.EMBED_DIM, dtype=torch.float32)
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for j in range(0, len(digest), 2):
            idx = ((digest[j] << 8) | digest[j + 1]) % cls.EMBED_DIM
            sign = 1.0 if (digest[j] & 1) == 0 else -1.0
            vec[idx] += sign
        return F.normalize(vec, dim=0)

    @classmethod
    def _hash_embed_tokens(
        cls, text: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        words = [w.strip(" ,.:;()[]") for w in text.lower().split() if w.strip(" ,.:;()[]")]
        if not words:
            words = ["empty"]
        words = words[:max_tokens]
        toks = torch.zeros((max_tokens, cls.EMBED_DIM), dtype=torch.float32)
        mask = torch.zeros((max_tokens,), dtype=torch.bool)
        for i, w in enumerate(words):
            toks[i] = cls._hash_vec(w)
            mask[i] = True
        pooled = F.normalize(toks[: len(words)].mean(dim=0), dim=0)
        return pooled, toks, mask
