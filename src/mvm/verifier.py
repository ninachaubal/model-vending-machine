from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .theta_bridge import ThetaBridge


@dataclass
class ThetaAtlas:
    embeddings_norm: torch.Tensor  # [50000, 128] float32 L2-normalized
    domains: list[str]
    task_groups: list[str]
    model_types: list[str]

    @classmethod
    def load_default(cls, backbone: str = "theta-3B") -> "ThetaAtlas | None":
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            try:
                parquet_path = hf_hub_download(
                    "weightspacelabs/theta-embeddings",
                    f"{backbone}/population.parquet",
                    repo_type="dataset",
                    local_files_only=True,
                )
            except Exception:
                parquet_path = hf_hub_download(
                    "weightspacelabs/theta-embeddings",
                    f"{backbone}/population.parquet",
                    repo_type="dataset",
                    local_files_only=False,
                )
        except Exception:
            return None

        table = pq.read_table(parquet_path)
        col = table.column("latent").combine_chunks()
        arr = np.array(col.values.to_numpy(), dtype=np.float32).reshape(len(table), -1)
        embs = F.normalize(torch.from_numpy(arr), dim=-1)
        domains = [str(x or "unknown") for x in table.column("domain").to_pylist()]
        task_groups = [str(x or "unknown") for x in table.column("task_group").to_pylist()]
        model_types = [str(x or "unknown") for x in table.column("model_type").to_pylist()]
        return cls(
            embeddings_norm=embs,
            domains=domains,
            task_groups=task_groups,
            model_types=model_types,
        )

    def query(self, pooled_latent: torch.Tensor, top_k: int = 15) -> dict[str, Any]:
        q = F.normalize(pooled_latent.float().view(1, -1), dim=-1)
        sims = (q @ self.embeddings_norm.T).squeeze(0)
        vals, idxs = torch.topk(sims, k=min(top_k, sims.numel()))
        neighbors = []
        for rank, (sim_val, idx_val) in enumerate(zip(vals.tolist(), idxs.tolist()), start=1):
            neighbors.append(
                {
                    "rank": rank,
                    "atlas_index": idx_val,
                    "cosine_similarity": round(float(sim_val), 5),
                    "domain": self.domains[idx_val],
                    "task_group": self.task_groups[idx_val],
                    "model_type": self.model_types[idx_val],
                }
            )
        domain_votes = dict(Counter(n["domain"] for n in neighbors).most_common())
        majority_domain = next(iter(domain_votes.keys()), "unknown")
        type_votes = dict(Counter(n["model_type"] for n in neighbors).most_common(5))
        return {
            "atlas_size": int(self.embeddings_norm.shape[0]),
            "majority_domain": majority_domain,
            "top1_domain": neighbors[0]["domain"],
            "top1_model_type": neighbors[0]["model_type"],
            "top1_cosine": neighbors[0]["cosine_similarity"],
            "topk": len(neighbors),
            "domain_votes": domain_votes,
            "model_type_votes": type_votes,
            "neighbors": neighbors[:5],
        }


_ATLAS_CACHE: dict[str, ThetaAtlas | None] = {}


def get_theta_atlas(backbone: str = "theta-3B") -> ThetaAtlas | None:
    if backbone not in _ATLAS_CACHE:
        _ATLAS_CACHE[backbone] = ThetaAtlas.load_default(backbone=backbone)
    return _ATLAS_CACHE[backbone]


def compute_r2(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    t = y_true.float().reshape(-1)
    p = y_pred.float().reshape(-1)
    ss_res = float((t - p).pow(2).sum().item())
    ss_tot = float((t - t.mean()).pow(2).sum().item())
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return 1.0 - (ss_res / ss_tot)


class ThetaVerifier:
    """Verify synthetic weights via Theta-3B manifold round-trip and 50k atlas neighborhood."""

    PRIOR_TOKEN_RADIUS = float(128**0.5)

    def __init__(self, bridge: ThetaBridge) -> None:
        self.bridge = bridge
        backbone_name = Path(bridge.model_id).name
        self.atlas = get_theta_atlas(backbone=backbone_name)

    @torch.inference_mode()
    def verify(
        self,
        model_or_state_dict: nn.Module | dict[str, torch.Tensor],
        pad_to_window: bool = False,
        reference_zoo_embeddings: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        if isinstance(model_or_state_dict, nn.Module):
            sd = {k: v.detach().cpu() for k, v in model_or_state_dict.state_dict().items()}
        else:
            sd = {k: v.detach().cpu() for k, v in model_or_state_dict.items()}

        all_finite = True
        flat_orig_parts: list[torch.Tensor] = []
        layer_stats: dict[str, dict[str, float]] = {}
        for k, tensor in sd.items():
            if not (torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()):
                continue
            finite = bool(torch.isfinite(tensor).all().item())
            all_finite = all_finite and finite
            f = tensor.float().reshape(-1)
            flat_orig_parts.append(f)
            layer_stats[k] = {
                "numel": int(tensor.numel()),
                "rms": round(float(f.pow(2).mean().sqrt().item()), 6),
                "finite": finite,
            }

        if not all_finite or not flat_orig_parts:
            return {
                "passed_structural": False,
                "all_finite": all_finite,
                "error": "Model contains non-finite or empty floating-point parameters.",
            }

        if any(k.startswith("towers.") for k in sd):
            return self._verify_fusion_cartridge(
                sd,
                pad_to_window=pad_to_window,
                reference_zoo_embeddings=reference_zoo_embeddings,
            )

        z_reencoded, prep = self.bridge.encode_single_window(
            sd, pad_to_window=pad_to_window
        )
        sd_roundtrip = self.bridge.decode_single_window(z_reencoded, prep)

        z_valid = z_reencoded[: prep.n_valid_tokens].float()
        pooled_128 = z_valid.mean(dim=0)
        token_norms = z_valid.norm(dim=-1)
        coord_rms = float(z_valid.pow(2).mean().sqrt().item())

        flat_rt_parts: list[torch.Tensor] = []
        layer_r2s: list[float] = []
        matrix_r2s: list[float] = []
        for k, tensor in sd.items():
            if not (torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.numel()):
                continue
            rt = sd_roundtrip[k].float().reshape(-1)
            orig = tensor.float().reshape(-1)
            flat_rt_parts.append(rt)
            r2_k = compute_r2(orig, rt)
            layer_stats[k]["roundtrip_r2"] = round(r2_k, 5)
            if orig.numel() >= 16:
                layer_r2s.append(r2_k)
            if tensor.ndim >= 2 and orig.numel() >= 16:
                matrix_r2s.append(r2_k)

        flat_orig = torch.cat(flat_orig_parts)
        flat_rt = torch.cat(flat_rt_parts)
        global_r2 = compute_r2(flat_orig, flat_rt)
        mean_layer_r2 = float(sum(layer_r2s) / max(len(layer_r2s), 1))
        mean_matrix_r2 = float(
            sum(matrix_r2s) / len(matrix_r2s) if matrix_r2s else mean_layer_r2
        )
        global_cos = float(
            F.cosine_similarity(flat_orig.unsqueeze(0), flat_rt.unsqueeze(0)).item()
        )

        # Per-layer latent norm profile to detect deeper-layer collapse or explosion
        layer_col = prep.pos[: prep.n_valid_tokens, 0].long()
        per_layer_latent_norm: list[float] = []
        for lid in layer_col.unique(sorted=True).tolist():
            per_layer_latent_norm.append(
                round(float(token_norms[layer_col == lid].mean().item()), 4)
            )

        atlas_report = self.atlas.query(pooled_128) if self.atlas is not None else None

        zoo_report = None
        if reference_zoo_embeddings:
            from .autoconfig_planner import ANCHOR_BLUEPRINT_TO_HF_FAMILY, HF_FAMILY_SLOT
            from .blueprints import BLUEPRINT_CLASSES

            q_norm = F.normalize(pooled_128.view(1, -1), dim=-1)
            sims = {
                name: round(
                    float((q_norm @ F.normalize(vec.float().view(1, -1), dim=-1).T).item()),
                    5,
                )
                for name, vec in reference_zoo_embeddings.items()
            }
            best_key = max(sims, key=sims.get)
            if best_key in BLUEPRINT_CLASSES:
                best_slot = BLUEPRINT_CLASSES[best_key][0]
            elif best_key in ANCHOR_BLUEPRINT_TO_HF_FAMILY:
                best_slot = HF_FAMILY_SLOT[ANCHOR_BLUEPRINT_TO_HF_FAMILY[best_key]]
            else:
                best_slot = best_key
            zoo_report = {
                "nearest_group": best_slot,
                "nearest_blueprint_or_slot": best_key,
                "nearest_cosine": sims[best_key],
                "group_cosines": sims,
            }

        mean_tok_norm = float(token_norms.mean().item())
        on_manifold = (
            global_r2 >= 0.50
            and mean_matrix_r2 >= 0.65
            and global_cos >= 0.75
            and mean_tok_norm >= 7.5
        )
        return {
            "passed_structural": True,
            "on_theta_manifold": bool(on_manifold),
            "n_params": prep.n_total_params,
            "n_theta_tokens": prep.n_valid_tokens,
            "lape_resolution": prep.lape_report.summary,
            "roundtrip_global_r2": round(global_r2, 5),
            "roundtrip_matrix_r2": round(mean_matrix_r2, 5),
            "roundtrip_mean_layer_r2": round(mean_layer_r2, 5),
            "roundtrip_weight_cosine": round(global_cos, 5),
            "latent_coord_rms": round(coord_rms, 5),
            "latent_token_norm_mean": round(float(token_norms.mean().item()), 4),
            "latent_token_norm_std": round(float(token_norms.std().item()), 4),
            "prior_shell_radius": round(self.PRIOR_TOKEN_RADIUS, 4),
            "per_layer_latent_norm": per_layer_latent_norm,
            "pooled_embedding_norm": round(float(pooled_128.norm().item()), 5),
            "pooled_embedding_preview": [round(float(v), 5) for v in pooled_128[:8].tolist()],
            "pooled_embedding": [round(float(v), 6) for v in pooled_128.tolist()],
            "theta_50k_atlas": atlas_report,
            "reference_zoo": zoo_report,
            "layers": layer_stats,
        }

    @torch.inference_mode()
    def _verify_fusion_cartridge(
        self,
        sd: dict[str, torch.Tensor],
        pad_to_window: bool = False,
        reference_zoo_embeddings: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Verify each tower of a MultiModalFusionCartridge in its own isolated Theta-3B window."""
        tower_sds: dict[str, dict[str, torch.Tensor]] = {}
        extra_params = 0
        for key, val in sd.items():
            if not (torch.is_tensor(val) and val.is_floating_point() and val.numel()):
                continue
            if key.startswith("towers."):
                parts = key.split(".", 2)
                if len(parts) == 3:
                    tower_sds.setdefault(parts[1], {})[parts[2]] = val
                    continue
            extra_params += int(val.numel())

        tower_reports: dict[str, dict[str, Any]] = {}
        total_params = extra_params
        total_tokens = 0
        weighted_r2_num = 0.0
        weighted_cos_num = 0.0
        weighted_param_den = 0
        matrix_r2s: list[float] = []
        layer_r2s: list[float] = []
        tok_norm_num = 0.0
        pooled_accum = torch.zeros(128, dtype=torch.float32)
        combined_layers: dict[str, dict[str, float]] = {}

        for mod, sub_sd in tower_sds.items():
            rep = self.verify(
                sub_sd,
                pad_to_window=pad_to_window,
                reference_zoo_embeddings=reference_zoo_embeddings,
            )
            tower_reports[mod] = {
                "on_theta_manifold": rep.get("on_theta_manifold", False),
                "n_params": rep.get("n_params", 0),
                "n_theta_tokens": rep.get("n_theta_tokens", 0),
                "roundtrip_global_r2": rep.get("roundtrip_global_r2", 0.0),
                "roundtrip_matrix_r2": rep.get("roundtrip_matrix_r2", 0.0),
                "roundtrip_weight_cosine": rep.get("roundtrip_weight_cosine", 0.0),
                "latent_token_norm_mean": rep.get("latent_token_norm_mean", 0.0),
                "pooled_embedding": rep.get("pooled_embedding", []),
                "atlas_majority_domain": (rep.get("theta_50k_atlas") or {}).get("majority_domain"),
                "reference_zoo_nearest": (rep.get("reference_zoo") or {}).get("nearest_group"),
            }
            np_m = int(rep.get("n_params", 0))
            nt_m = int(rep.get("n_theta_tokens", 0))
            total_params += np_m
            total_tokens += nt_m
            weighted_r2_num += float(rep.get("roundtrip_global_r2", 0.0)) * np_m
            weighted_cos_num += float(rep.get("roundtrip_weight_cosine", 0.0)) * np_m
            weighted_param_den += np_m
            matrix_r2s.append(float(rep.get("roundtrip_matrix_r2", 0.0)))
            layer_r2s.append(float(rep.get("roundtrip_mean_layer_r2", 0.0)))
            tok_norm_num += float(rep.get("latent_token_norm_mean", 0.0)) * nt_m
            if "pooled_embedding" in rep:
                pooled_accum += torch.tensor(rep["pooled_embedding"], dtype=torch.float32) * nt_m
            for lk, lv in (rep.get("layers") or {}).items():
                combined_layers[f"towers.{mod}.{lk}"] = lv

        pooled_128 = pooled_accum / max(total_tokens, 1)
        global_r2 = weighted_r2_num / max(weighted_param_den, 1)
        global_cos = weighted_cos_num / max(weighted_param_den, 1)
        mean_matrix_r2 = sum(matrix_r2s) / max(len(matrix_r2s), 1)
        mean_layer_r2 = sum(layer_r2s) / max(len(layer_r2s), 1)
        mean_tok_norm = tok_norm_num / max(total_tokens, 1)
        all_on_manifold = bool(tower_reports) and all(
            bool(r["on_theta_manifold"]) for r in tower_reports.values()
        )
        atlas_report = self.atlas.query(pooled_128) if self.atlas is not None else None

        return {
            "passed_structural": True,
            "on_theta_manifold": all_on_manifold,
            "n_params": total_params,
            "n_theta_tokens": total_tokens,
            "n_theta_windows": len(tower_reports),
            "roundtrip_global_r2": round(global_r2, 5),
            "roundtrip_matrix_r2": round(mean_matrix_r2, 5),
            "roundtrip_mean_layer_r2": round(mean_layer_r2, 5),
            "roundtrip_weight_cosine": round(global_cos, 5),
            "latent_token_norm_mean": round(mean_tok_norm, 4),
            "prior_shell_radius": round(self.PRIOR_TOKEN_RADIUS, 4),
            "pooled_embedding_norm": round(float(pooled_128.norm().item()), 5),
            "pooled_embedding_preview": [round(float(v), 5) for v in pooled_128[:8].tolist()],
            "pooled_embedding": [round(float(v), 6) for v in pooled_128.tolist()],
            "theta_50k_atlas": atlas_report,
            "reference_zoo": {
                "nearest_group": "fusion(" + "+".join(tower_reports.keys()) + ")",
                "nearest_blueprint_or_slot": "multimodal_fusion",
                "nearest_cosine": 1.0,
            },
            "fusion_towers": tower_reports,
            "layers": combined_layers,
        }
