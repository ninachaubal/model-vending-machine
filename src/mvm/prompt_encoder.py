from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F


@dataclass
class PromptConditioning:
    pooled: torch.Tensor  # [B, D] float32 (D=768 for EmbeddingGemma 2, 384 for legacy BGE)
    tokens: torch.Tensor  # [B, T, D] float32 (ordered span representations across up to 8,192 tokens)
    mask: torch.Tensor    # [B, T] bool (True where valid)


_ENCODER_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _is_embeddinggemma_model(model_id: str) -> bool:
    low = model_id.lower()
    return "embeddinggemma" in low


def _format_embeddinggemma_prompt(text: str, *, is_label_query: bool = False) -> str:
    stripped = text.strip()
    if stripped.startswith(("task: ", "title: ")):
        return stripped
    if is_label_query:
        return f"task: classification | query: {stripped}"
    if "\n" in stripped or len(stripped) > 280:
        return f"title: Model Specification | text: {stripped}"
    return f"task: search result | query: {stripped}"


class PromptEncoder:
    """Semantic specification & prompt compiler backed by google/embeddinggemma-2 (768-d, 8,192 tokens).

    Uses a single native forward pass up to 8,192 tokens in EmbeddingGemma 2's text+code backbone
    (`vision_config=None, audio_config=None`, `bfloat16` on GPU / `float32` on CPU — never `float16`),
    producing an L2-normalized `[B, 768]` document vector plus `[B, max_tokens, 768]` ordered span
    representations via 1D adaptive span pooling for long `--prompt-file` specifications.
    Retains backwards-compatible 384-d `BAAI/bge-small-en-v1.5` loading for pinned `@v0.3`–`@v0.5` checkpoints.
    """

    DEFAULT_MODEL_ID = "google/embeddinggemma-2"
    LEGACY_BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
    EMBED_DIM = 768
    DEFAULT_MAX_TOKENS = 64
    MAX_INPUT_TOKENS = 8192

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "cpu",
        use_hash_fallback: bool = False,
        *,
        embed_dim: int | None = None,
        max_input_tokens: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device)
        self.use_hash_fallback = use_hash_fallback
        self.is_embeddinggemma = _is_embeddinggemma_model(model_id)
        if embed_dim is not None:
            self.embed_dim = int(embed_dim)
        else:
            self.embed_dim = 768 if self.is_embeddinggemma else 384
        if max_input_tokens is not None:
            self.max_input_tokens = int(max_input_tokens)
        else:
            self.max_input_tokens = 8192 if self.is_embeddinggemma else 512
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self.use_hash_fallback or self._model is not None:
            return
        cache_key = (self.model_id, str(self.device))
        if cache_key in _ENCODER_CACHE:
            self._tokenizer, self._model = _ENCODER_CACHE[cache_key]
            return

        if self.is_embeddinggemma:
            from transformers import AutoConfig, AutoTokenizer, EmbeddingGemma2Model

            # Never load EmbeddingGemma 2 in float16 (activations overflow); bfloat16 on GPU, float32 on CPU
            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            try:
                cfg = AutoConfig.from_pretrained(
                    self.model_id, local_files_only=True, trust_remote_code=False
                )
                cfg.vision_config = None
                cfg.audio_config = None
                tok = AutoTokenizer.from_pretrained(
                    self.model_id, local_files_only=True, trust_remote_code=False
                )
                model = EmbeddingGemma2Model.from_pretrained(
                    self.model_id,
                    config=cfg,
                    dtype=dtype,
                    local_files_only=True,
                    trust_remote_code=False,
                )
            except Exception:
                cfg = AutoConfig.from_pretrained(
                    self.model_id, local_files_only=False, trust_remote_code=False
                )
                cfg.vision_config = None
                cfg.audio_config = None
                tok = AutoTokenizer.from_pretrained(
                    self.model_id, local_files_only=False, trust_remote_code=False
                )
                model = EmbeddingGemma2Model.from_pretrained(
                    self.model_id,
                    config=cfg,
                    dtype=dtype,
                    local_files_only=False,
                    trust_remote_code=False,
                )
            model = model.eval().to(device=self.device, dtype=dtype)
        else:
            from transformers import AutoModel, AutoTokenizer

            try:
                tok = AutoTokenizer.from_pretrained(
                    self.model_id, local_files_only=True, trust_remote_code=False
                )
                model = AutoModel.from_pretrained(
                    self.model_id, local_files_only=True, trust_remote_code=False
                )
            except Exception:
                tok = AutoTokenizer.from_pretrained(
                    self.model_id, local_files_only=False, trust_remote_code=False
                )
                model = AutoModel.from_pretrained(
                    self.model_id, local_files_only=False, trust_remote_code=False
                )
            model = model.eval().to(self.device)

        model.requires_grad_(False)
        self._tokenizer = tok
        self._model = model
        _ENCODER_CACHE[cache_key] = (tok, model)

    def _ensure_on_device(self) -> None:
        if self.use_hash_fallback or self._model is None or self.device.type != "cuda":
            return
        param = next(self._model.parameters(), None)
        if param is not None and (
            param.device.type != self.device.type
            or (self.device.index is not None and param.device.index != self.device.index)
        ):
            dtype = torch.bfloat16 if self.is_embeddinggemma else None
            self._model.to(device=self.device, dtype=dtype)

    def offload_to_cpu(self) -> None:
        """Park `EmbeddingGemma-2` in host RAM once prompt conditioning tensors are materialized."""
        if self.use_hash_fallback or self._model is None or self.device.type != "cuda":
            return
        param = next(self._model.parameters(), None)
        if param is not None and param.device.type == "cuda":
            self._model.to(device="cpu")
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def encode(
        self,
        prompts: Sequence[str],
        *,
        is_label_query: bool = False,
    ) -> torch.Tensor:
        return self.encode_with_tokens(
            prompts,
            max_tokens=self.DEFAULT_MAX_TOKENS if self.is_embeddinggemma else 48,
            is_label_query=is_label_query,
        ).pooled

    @torch.inference_mode()
    def encode_labels(self, labels: Sequence[str], slot: str = "classification") -> torch.Tensor:
        if not labels:
            return torch.empty((0, self.embed_dim), dtype=torch.float32)
        queries = [f"{slot} class: {lbl}" for lbl in labels]
        return self.encode(queries, is_label_query=True)

    @torch.inference_mode()
    def encode_with_tokens(
        self,
        prompts: Sequence[str],
        max_tokens: int | None = None,
        *,
        is_label_query: bool = False,
    ) -> PromptConditioning:
        eff_max_toks = (
            int(max_tokens)
            if max_tokens is not None
            else (self.DEFAULT_MAX_TOKENS if self.is_embeddinggemma else 48)
        )
        if not prompts:
            return PromptConditioning(
                pooled=torch.empty((0, self.embed_dim), dtype=torch.float32),
                tokens=torch.empty((0, eff_max_toks, self.embed_dim), dtype=torch.float32),
                mask=torch.empty((0, eff_max_toks), dtype=torch.bool),
            )
        if self.use_hash_fallback:
            pooled_list, tok_list, mask_list = [], [], []
            for p in prompts:
                pl, tk, mk = self._hash_embed_tokens(
                    p, max_tokens=eff_max_toks, dim=self.embed_dim
                )
                pooled_list.append(pl)
                tok_list.append(tk)
                mask_list.append(mk)
            return PromptConditioning(
                pooled=torch.stack(pooled_list),
                tokens=torch.stack(tok_list),
                mask=torch.stack(mask_list),
            )

        self._ensure_loaded()
        self._ensure_on_device()
        assert self._tokenizer is not None and self._model is not None

        if not self.is_embeddinggemma:
            encoded = self._tokenizer(
                list(prompts),
                padding="max_length",
                truncation=True,
                max_length=eff_max_toks,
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

        formatted = [
            _format_embeddinggemma_prompt(p, is_label_query=is_label_query)
            for p in prompts
        ]
        # Microbatch single-pass 8K encoding so large multi-kilotoken training batches stay <2 GB VRAM
        max_chars = max(len(s) for s in formatted)
        mb_size = 8 if max_chars > 1200 else 32
        pooled_chunks: list[torch.Tensor] = []
        tok_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []

        for start in range(0, len(formatted), mb_size):
            batch_strs = formatted[start : start + mb_size]
            encoded = self._tokenizer(
                batch_strs,
                padding=True,
                truncation=True,
                max_length=self.max_input_tokens,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(self.device)
            attn_mask_dev = encoded["attention_mask"].to(self.device)
            outputs = self._model(input_ids=input_ids, attention_mask=attn_mask_dev)
            hs = outputs.last_hidden_state.float()  # [B_sub, L_seq, 768]
            if (
                hs.shape[-1] != self.embed_dim
                and hasattr(self._model, "language_model")
                and hasattr(self._model.language_model, "embedding_projection")
            ):
                hs = self._model.language_model.embedding_projection(
                    outputs.last_hidden_state
                ).float()

            mask_bool = attn_mask_dev.bool()
            mask_f = mask_bool.unsqueeze(-1).float()
            pooled_sub = F.normalize(
                (hs * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0),
                p=2,
                dim=-1,
            ).cpu()
            pooled_chunks.append(pooled_sub)

            bsz = hs.shape[0]
            tok_sub = torch.zeros((bsz, eff_max_toks, self.embed_dim), dtype=torch.float32)
            mask_sub = torch.zeros((bsz, eff_max_toks), dtype=torch.bool)
            for idx_b in range(bsz):
                valid_hs = hs[idx_b, mask_bool[idx_b]]  # [T_valid, 768] in exact left-to-right order
                n_val = int(valid_hs.shape[0])
                if n_val == 0:
                    tok_sub[idx_b, 0] = pooled_sub[idx_b]
                    mask_sub[idx_b, 0] = True
                elif n_val <= eff_max_toks:
                    tok_sub[idx_b, :n_val] = F.normalize(valid_hs, p=2, dim=-1).cpu()
                    mask_sub[idx_b, :n_val] = True
                else:
                    # Ordered contiguous span pooling across the full <=8,192-token contextual hidden states
                    spans = (
                        F.adaptive_avg_pool1d(
                            valid_hs.transpose(0, 1).unsqueeze(0), eff_max_toks
                        )
                        .squeeze(0)
                        .transpose(0, 1)
                    )
                    tok_sub[idx_b] = F.normalize(spans, p=2, dim=-1).cpu()
                    mask_sub[idx_b, :] = True
            tok_chunks.append(tok_sub)
            mask_chunks.append(mask_sub)

        return PromptConditioning(
            pooled=torch.cat(pooled_chunks, dim=0),
            tokens=torch.cat(tok_chunks, dim=0),
            mask=torch.cat(mask_chunks, dim=0),
        )

    @classmethod
    def _hash_vec(cls, token: str, dim: int | None = None) -> torch.Tensor:
        eff_dim = int(dim) if dim is not None else cls.EMBED_DIM
        vec = torch.zeros(eff_dim, dtype=torch.float32)
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for j in range(0, len(digest), 2):
            idx = ((digest[j] << 8) | digest[j + 1]) % eff_dim
            sign = 1.0 if (digest[j] & 1) == 0 else -1.0
            vec[idx] += sign
        return F.normalize(vec, dim=0)

    @classmethod
    def _hash_embed_tokens(
        cls,
        text: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        dim: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eff_dim = int(dim) if dim is not None else cls.EMBED_DIM
        words = [w.strip(" ,.:;()[]") for w in text.lower().split() if w.strip(" ,.:;()[]")]
        if not words:
            words = ["empty"]
        words = words[:max_tokens]
        toks = torch.zeros((max_tokens, eff_dim), dtype=torch.float32)
        mask = torch.zeros((max_tokens,), dtype=torch.bool)
        for i, w in enumerate(words):
            toks[i] = cls._hash_vec(w, dim=eff_dim)
            mask[i] = True
        pooled = F.normalize(toks[: len(words)].mean(dim=0), dim=0)
        return pooled, toks, mask
