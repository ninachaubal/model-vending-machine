from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from theta.lape import LAPEStore, layer_string

_ENTRY_RE = re.compile(r"^name:\s*(.+),\s*shape:\s*\((.*)\)$")
_TOKEN_SPLIT_RE = re.compile(r"[._/\-]+")

_ROLE_KEYWORDS = {
    "conv",
    "dwconv",
    "pwconv",
    "proj",
    "conv_proj",
    "qkv",
    "in_proj",
    "out_proj",
    "query",
    "key",
    "value",
    "attn",
    "attention",
    "mlp",
    "fc",
    "fc1",
    "fc2",
    "linear",
    "norm",
    "ln",
    "layernorm",
    "groupnorm",
    "bn",
    "head",
    "classifier",
    "embed",
    "pos_embed",
    "position",
    "cls_token",
    "stem",
    "action",
    "policy",
}


def _parse_shape(shape_body: str) -> tuple[int, ...]:
    parts = [p.strip() for p in shape_body.split(",") if p.strip()]
    return tuple(int(p) for p in parts)


def _log_shape_distance(s1: tuple[int, ...], s2: tuple[int, ...]) -> float:
    ndim_penalty = abs(len(s1) - len(s2)) * 4.0
    max_len = max(len(s1), len(s2))
    p1 = s1 + (1,) * (max_len - len(s1))
    p2 = s2 + (1,) * (max_len - len(s2))
    sq = sum((math.log1p(a) - math.log1p(b)) ** 2 for a, b in zip(p1, p2))
    return ndim_penalty + math.sqrt(sq)


def _extract_role_signature(key: str) -> tuple[str, frozenset[str]]:
    parts = [p.lower() for p in _TOKEN_SPLIT_RE.split(key) if p and not p.isdigit()]
    suffix = parts[-1] if parts else "weight"
    roles = frozenset(p for p in parts if p in _ROLE_KEYWORDS)
    if not roles and len(parts) >= 2:
        roles = frozenset([parts[-2]])
    return suffix, roles


@dataclass
class LAPEResolutionReport:
    vectors: dict[str, torch.Tensor]
    sources: dict[str, str]

    @property
    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for src in self.sources.values():
            counts[src] = counts.get(src, 0) + 1
        return counts


class OfflineLAPEFallback:
    """Resolve LAPE embeddings offline using exact store lookup + shape/role interpolation."""

    def __init__(self, store: LAPEStore) -> None:
        self.store = store
        self._by_name: dict[str, list[tuple[tuple[int, ...], int]]] | None = None
        self._by_role: dict[tuple[str, int], list[tuple[tuple[str, ...], tuple[int, ...], int]]] | None = None
        self._memo: dict[tuple[str, tuple[int, ...]], tuple[torch.Tensor, str]] = {}

    def _ensure_indexed(self) -> None:
        if self._by_name is not None:
            return
        repo_cache = Path(__file__).resolve().parents[2] / "data" / "lape_fallback_index_v2.pt"
        user_cache = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            / "mvm"
            / "lape_fallback_index_v2.pt"
        )
        for cand_cache in (repo_cache, user_cache):
            if cand_cache.is_file():
                try:
                    cached = torch.load(cand_cache, map_location="cpu", weights_only=True)
                    self._by_name = cached["by_name"]
                    self._by_role = cached["by_role"]
                    return
                except Exception:
                    continue
        cache_path = user_cache
        by_name: dict[str, list[tuple[tuple[int, ...], int]]] = {}
        by_role: dict[tuple[str, int], list[tuple[tuple[str, ...], tuple[int, ...], int]]] = {}
        for text, row_idx in self.store.index.items():
            if not text.startswith("name: ") or ", shape: (" not in text:
                continue
            key_name, rest = text[6:].split(", shape: (", 1)
            shape_str = rest[:-1] if rest.endswith(")") else rest
            try:
                shape = _parse_shape(shape_str)
            except ValueError:
                continue
            by_name.setdefault(key_name, []).append((shape, row_idx))
            suffix, roles = _extract_role_signature(key_name)
            bucket = (suffix, len(shape))
            bucket_list = by_role.setdefault(bucket, [])
            if len(bucket_list) < 4096:
                bucket_list.append((tuple(sorted(roles)), shape, row_idx))
        self._by_name = by_name
        self._by_role = by_role
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"by_name": by_name, "by_role": by_role}, cache_path)
        except OSError:
            pass

    def resolve_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> LAPEResolutionReport:
        floating_items = {
            k: tuple(v.shape)
            for k, v in state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        }
        vectors: dict[str, torch.Tensor] = {}
        sources: dict[str, str] = {}
        unmemoized: dict[str, tuple[int, ...]] = {}
        for k, shp in floating_items.items():
            ck = (k, shp)
            if ck in self._memo:
                v_m, s_m = self._memo[ck]
                vectors[k] = v_m
                sources[k] = s_m
            else:
                unmemoized[k] = shp

        if not unmemoized:
            return LAPEResolutionReport(vectors=vectors, sources=sources)

        strings = {k: layer_string(k, shp) for k, shp in unmemoized.items()}
        exact_hits = self.store.lookup(list(set(strings.values())))

        missing_keys: list[str] = []

        for k, text in strings.items():
            if text in exact_hits:
                vec = F.normalize(exact_hits[text].float(), dim=0)
                vectors[k] = vec
                sources[k] = "exact_store"
                self._memo[(k, floating_items[k])] = (vec, "exact_store")
            else:
                missing_keys.append(k)

        if not missing_keys:
            return LAPEResolutionReport(vectors=vectors, sources=sources)

        self._ensure_indexed()
        assert self._by_name is not None and self._by_role is not None
        emb_matrix = self.store.embeddings

        for k in missing_keys:
            target_shape = floating_items[k]
            lookup_k = (
                k.replace(".language_model.", ".")
                if (k not in self._by_name and ".language_model." in k)
                else k
            )
            if lookup_k in self._by_name:
                candidates = self._by_name[lookup_k]
                scored = sorted(
                    ((_log_shape_distance(target_shape, shp), row) for shp, row in candidates),
                    key=lambda item: item[0],
                )[:4]
                vec = self._blend_rows(emb_matrix, scored)
                vectors[k] = vec
                sources[k] = "same_name_shape_interp"
                self._memo[(k, target_shape)] = (vec, "same_name_shape_interp")
                continue

            suffix, target_roles = _extract_role_signature(k)
            role_candidates = self._by_role.get((suffix, len(target_shape)), [])
            if not role_candidates:
                # Fallback across any ndim with same suffix
                for (suf, _ndim), items in self._by_role.items():
                    if suf == suffix:
                        role_candidates.extend(items[:512])
            if not role_candidates:
                # Ultimate fallback: first few store rows
                vec = F.normalize(emb_matrix[0].float(), dim=0)
                vectors[k] = vec
                sources[k] = "global_fallback"
                self._memo[(k, target_shape)] = (vec, "global_fallback")
                continue

            scored_roles: list[tuple[float, int]] = []
            for roles, shp, row in role_candidates:
                role_set = set(roles)
                overlap = len(target_roles & role_set)
                union = max(len(target_roles | role_set), 1)
                role_penalty = (1.0 - overlap / union) * 3.0
                dist = role_penalty + _log_shape_distance(target_shape, shp)
                scored_roles.append((dist, row))
            scored_roles.sort(key=lambda item: item[0])
            vec = self._blend_rows(emb_matrix, scored_roles[:4])
            vectors[k] = vec
            sources[k] = "role_shape_interp"
            self._memo[(k, target_shape)] = (vec, "role_shape_interp")

        return LAPEResolutionReport(vectors=vectors, sources=sources)

    @staticmethod
    def _blend_rows(
        emb_matrix: torch.Tensor, scored: list[tuple[float, int]]
    ) -> torch.Tensor:
        weights = torch.tensor(
            [1.0 / max(dist, 1e-3) for dist, _ in scored], dtype=torch.float32
        )
        weights = weights / weights.sum()
        rows = torch.tensor([row for _, row in scored], dtype=torch.long)
        vecs = F.normalize(emb_matrix[rows].float(), dim=-1)
        blended = (weights.unsqueeze(-1) * vecs).sum(dim=0)
        return F.normalize(blended, dim=0)
