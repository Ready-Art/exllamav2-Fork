from __future__ import annotations
from exllamav2.config import ExLlamaV2Config
from exllamav2.linear import ExLlamaV2Linear
import os, json
from safetensors.torch import load_file as safe_load_file
from torch import load as load_file
import torch
import math
from exllamav2.compat import safe_move_tensor

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from exllamav2.model import ExLlamaV2

class ExLlamaV2Lora:

    model: ExLlamaV2

    lora_config_path: str
    lora_path: str

    lora_config_path: str
    lora_path: str
    lora_r: int
    lora_alpha: float
    lora_scaling: float
    config: ExLlamaV2Config
    bias_ignored: bool

    tensors: dict
    target_modules: dict

    @staticmethod
    def from_directory(model, directory, lora_scaling = 1.0):
        config_path = os.path.join(directory, "adapter_config.json")
        lora_path_bin = os.path.join(directory, "adapter_model.bin")
        lora_path_st = os.path.join(directory, "adapter_model.safetensors")
        if os.path.exists(lora_path_bin): return ExLlamaV2Lora(model, config_path, lora_path_bin, lora_scaling)
        if os.path.exists(lora_path_st): return ExLlamaV2Lora(model, config_path, lora_path_st, lora_scaling)
        raise ValueError(f"No LoRA found in {directory}")

    @torch.inference_mode
    def __init__(self,
                 model: ExLlamaV2,
                 lora_config_path: str,
                 lora_path: str,
                 lora_scaling: float = 1.0):

        self.lora_config_path = lora_config_path
        self.lora_path = lora_path
        self.model = model
        self.config = model.config
        self.tensors = {}
        self.target_modules = {}
        self.bias_ignored = False
        # User-requested strength (config scaling), kept separate from the
        # alpha/r factor folded into lora_scaling below. Replacement tables
        # (modules_to_save) blend with THIS weight in combine mode.
        self.lora_user_scaling = float(lora_scaling)
        self.lora_scaling = lora_scaling
        self.embed_tokens = None
        self.lm_head = None
        # Muse-Glimmer gate-fused q_proj: adapter q/gate halves buffered per
        # module during the key loop, expanded into the fused layout after it.
        self._gate_fuse_buf = {}

        # Compatibility check. The TP path (theplan.md §13) applies LoRA as explicit
        # dtype-safe matmul deltas on the projection outputs, so an FP32 residual
        # stream is fine there (Gemma-4); the single-device fused-kernel pass_loras
        # path still assumes fp16 and keeps the guard.
        if self.model.config.arch.lm.residual_stream_fp32:
            assert getattr(self.model, "tp_context", None) is not None, \
                "LoRAs not (yet) supported for models with FP32 residual stream (single-device)"

        # Grab relevant items from LoRA config

        with open(lora_config_path, encoding = "utf8") as f:
            read_config = json.load(f)

        self.lora_r = read_config["r"]
        self.lora_alpha = float(read_config["lora_alpha"] * math.sqrt(self.lora_r)
                               ) if read_config.get("use_rslora", False
                                                   ) else float(read_config["lora_alpha"])
        self.lora_scaling *= self.lora_alpha / self.lora_r

        if "fan_in_fan_out" in read_config and read_config["fan_in_fan_out"]:
            raise ValueError(" ## Error: fan_in_fan_out mode not supported.")

        # Load LoRA weights

        if self.lora_path.endswith(".safetensors"):
            f = safe_load_file(self.lora_path, device = "cpu")
        else:
            f = load_file(self.lora_path, map_location = "cpu")

        for key in f.keys():
            if any(key.endswith(x) for x in [".original_module.weight", ".modules_to_save.weight"]):
                continue
            # Standard PEFT wraps trained modules as ...modules_to_save.default.weight;
            # some trainers save the raw ...weight form. Normalize to the raw form.
            key = key.replace(".modules_to_save.default", "")
            tensor = f[key]

            # Find target
            # Trained lm_head (modules_to_save): a FULL replacement head, not a low-rank
            # delta. On the vocab-parallel TP head it rides as a second per-rank vocab
            # shard, selected per batch row before the logits allgather (§13) -- the
            # same mechanism as the trained embed_tokens table.
            if key.endswith("lm_head.weight") and "lora_" not in key:
                if tensor.dtype == torch.bfloat16:
                    tensor = tensor.to(torch.float16)
                elif tensor.dtype == torch.float32:
                    tensor = tensor.to(torch.float16)
                target_module = self.model.modules_dict.get(self.config.arch.lm_prefix + "lm_head") \
                    or self.model.modules_dict.get("lm_head")
                assert target_module is not None, "lm_head module not found"
                if target_module.maybe_transpose and \
                        tensor.shape[0] == target_module.in_features and \
                        tensor.shape[1] == target_module.out_features and \
                        target_module.in_features != target_module.out_features:
                    tensor = tensor.T.contiguous()
                if target_module.normalize_unq:
                    tensor = target_module.normalize(tensor)
                if tensor.shape[0] < target_module.out_features:
                    tensor = torch.nn.functional.pad(
                        tensor, (0, 0, 0, target_module.out_features - tensor.shape[0]))
                if not hasattr(target_module, "lora_head_shards"):
                    target_module.lora_head_shards = {}
                if getattr(target_module, "_tp_vocab_parallel", False):
                    from exllamav2.tensor_p import BROADCAST_VC
                    split = self.model.tp_context.get_split(BROADCAST_VC)
                    assert len(split) == 1, "rank owns no vocab slice of lm_head"
                    _, a, b = split[0]
                    shard = tensor[a:b].contiguous()
                    target_module.lora_head_shards[self] = \
                        safe_move_tensor(shard, target_module.device())
                elif getattr(target_module, "linear", None) is not None \
                        or getattr(target_module, "q_handle", None) is not None:
                    # Single-device or replicated master head: full table.
                    target_module.lora_head_shards[self] = \
                        safe_move_tensor(tensor.contiguous(), target_module.device())
                    self.lm_head = torch.nn.Linear(target_module.in_features, tensor.shape[0], bias = False, device = "meta")
                    self.lm_head.weight = torch.nn.Parameter(tensor, requires_grad = False)
                # else: rank-local worker without the head (replicated-head mode) --
                # it never runs the head, so it stores nothing.
                self.tensors[key] = target_module.lora_head_shards.get(self)
                self.target_modules[key] = target_module
                continue
            # Low-rank lm_head deltas (legacy single-device path). Tied-head archs
            # (Gemma-4) map lm_head -> model.embed_tokens, so exclude embed keys.
            if key.endswith(f'{self.config.arch.lm.keys["lm_head"]}.weight') \
                    and not key.endswith("embed_tokens.weight"):
                if getattr(self.model, "tp_context", None) is not None:
                    raise NotImplementedError(
                        "low-rank lm_head LoRAs are not supported on the TP path "
                        "(vocab-parallel head emits full-vocab deltas); use a trained "
                        "full head (modules_to_save) or an adapter without lm_head targets")
                if tensor.dtype == torch.bfloat16:
                    tensor = tensor.to(torch.float16)
                elif tensor.dtype == torch.float32:
                    tensor = tensor.to(torch.float16)
                target_module = self.model.modules_dict["lm_head"]
                tensor = safe_move_tensor(tensor, target_module.device())
                self.lm_head = torch.nn.Linear(target_module.in_features, tensor.shape[0], bias = False, device = "meta")
                self.lm_head.weight = torch.nn.Parameter(tensor, requires_grad=False)
                continue
            elif key.endswith(f'embed_tokens.weight'):
                if tensor.dtype == torch.bfloat16:
                    tensor = tensor.to(torch.float16)
                elif tensor.dtype == torch.float32:
                    tensor = tensor.to(torch.float16)
                target_module = self.model.modules_dict.get("model.embed_tokens") \
                    or self.model.modules_dict.get("model.language_model.embed_tokens")
                assert target_module is not None, "embed_tokens module not found"
                if self.config.scale_emb != 1:
                    tensor = tensor * self.config.scale_emb
                # Vocab-sharded TP embedding (theplan.md §13): keep ONLY this rank's
                # vocab slice of the trained table as a second shard on the module;
                # forward() selects base vs adapter per batch row and SUM-reduces.
                _vshard = getattr(target_module, "_tp_vocab_shard", None)
                if _vshard is not None:
                    a, b = _vshard
                    shard = tensor[a:b].contiguous()
                    if self.config.pad_token_id is not None and a <= self.config.pad_token_id < b:
                        shard[self.config.pad_token_id - a].zero_()
                    shard = safe_move_tensor(shard, target_module.device())
                    if not hasattr(target_module, "lora_embed_shards"):
                        target_module.lora_embed_shards = {}
                    target_module.lora_embed_shards[self] = shard
                    self.tensors[key] = shard
                    self.target_modules[key] = target_module
                    continue
                tensor = safe_move_tensor(tensor, target_module.device())
                self.embed_tokens = torch.nn.Embedding(tensor.shape[0], self.config.hidden_size, self.config.pad_token_id, device = "meta")
                weight = torch.nn.Parameter(tensor, requires_grad=False)
                self.embed_tokens.weight = weight
                continue

            # Gemma-4 nests the decoder under model.language_model. (the fork's
            # modules_dict uses the same prefix); older archs use model.layers.
            # Check the LONGER prefix first: "model.layers." also matches inside
            # "language_model.layers." and would truncate the key.
            i = key.find("model.language_model.layers.")
            prefix = "model.language_model.layers."
            if i == -1:
                i = key.find("model.layers.")
                prefix = "model.layers."
            if i == -1: raise ValueError(f" ## Error: unsupported layer in {self.lora_path}: {key}")

            target_key = key[i:]
            ks = target_key.split(".")
            li = ks.index("layers")
            decoder_idx = int(ks[li + 1])
            decoder_part = ks[li + 2]
            decoder_layer = ".".join(ks[li + 3:-2])
            lora_half = ks[-2]

            if lora_half == "bias":
                epsilon = 1e-6
                if torch.max(tensor) > epsilon or torch.max(tensor) < -epsilon:
                    raise ValueError(f" ## Error: unsupported bias target {self.lora_path}: {key}")
                self.bias_ignored = True
                continue

            decoder_layer = decoder_layer.replace("_checkpoint_wrapped_module.", "")

            # Muse-Glimmer: self_attn.gate_proj is FUSED into q_proj at load
            # (per-head interleaved [q(hd), gate(hd)] rows, module.py
            # _maybe_fuse_gate). There is no standalone gate_proj module, and
            # the fused q_proj is 2x the adapter's q_proj width. Buffer both
            # halves here and expand them into the fused layout after the loop
            # (see _finalize_gate_fuse). Qwen3.5-style native fused q_proj has
            # no _gate_fuse_key and full-width adapter tensors -> normal path.
            if decoder_part == "self_attn" and decoder_layer in ("q_proj", "gate_proj"):
                qmod = self.model.modules_dict.get(prefix + str(decoder_idx) + ".self_attn.q_proj")
                if qmod is not None and getattr(qmod, "_gate_fuse_key", None) is not None:
                    half = "gate" if decoder_layer == "gate_proj" else "q"
                    if lora_half == "lora_A":
                        if tensor.shape[1] != qmod.in_features:
                            raise ValueError(f" ## Error: incompatible tensor shape in {self.lora_path}: {key}")
                        t = tensor.T.contiguous()
                    elif lora_half == "lora_B":
                        if tensor.shape[0] != qmod.out_features // 2:
                            raise ValueError(f" ## Error: incompatible tensor shape in {self.lora_path}: {key}")
                        t = tensor.T.contiguous()
                        if self.lora_scaling != 1.0: t.mul_(self.lora_scaling)
                    else:
                        raise ValueError(f" ## Error: unsupported layer in {self.lora_path}: {key}")
                    if t.dtype == torch.bfloat16 or t.dtype == torch.float32:
                        t = t.to(torch.float16)
                    elif t.dtype != torch.float16:
                        raise ValueError(f" ## Error: unsupported tensor dtype in {self.lora_path}")
                    self._gate_fuse_buf.setdefault(qmod, {}).setdefault(half, {})[lora_half] = t
                    self.target_modules[target_key] = qmod
                    continue

            target_module = self.model.modules_dict.get(prefix + str(decoder_idx) + "." + decoder_part + "." + decoder_layer)
            if target_module is None:
                raise ValueError(f" ## Error: LoRA target not in model: {prefix}{decoder_idx}.{decoder_part}.{decoder_layer}")
            # if decoder_part == "self_attn": target_module = target_module.self_attn
            # elif decoder_part == "mlp": target_module = target_module.mlp
            # else: raise ValueError(f" ## Error: unsupported layer in {self.lora_path}: {key}")

            # if   decoder_layer == "q_proj": target_module = target_module.q_proj
            # elif decoder_layer == "k_proj": target_module = target_module.k_proj
            # elif decoder_layer == "v_proj": target_module = target_module.v_proj
            # elif decoder_layer == "o_proj": target_module = target_module.o_proj
            # elif decoder_layer == "gate_proj": target_module = target_module.gate_proj
            # elif decoder_layer == "up_proj": target_module = target_module.up_proj
            # elif decoder_layer == "down_proj": target_module = target_module.down_proj
            # else: raise ValueError(f" ## Error: unsupported layer in {self.lora_path}: {key}")

            # Check that shape is compatible

            assert isinstance(target_module, ExLlamaV2Linear)

            if lora_half == "lora_A":
                in_features = tensor.shape[1]
                out_features = None
            elif lora_half == "lora_B":
                in_features = None
                out_features = tensor.shape[0]
            else: raise ValueError(f" ## Error: unsupported layer in {self.lora_path}: {key}")

            if (in_features and in_features != target_module.in_features) or (out_features and out_features != target_module.out_features):
                raise ValueError(f" ## Error: incompatible tensor shape in {self.lora_path}: {key}")

            # For efficiency, transpose adapter instead of transposing state during inference

            tensor = tensor.T.contiguous()

            # Pre-scale

            if lora_half == "lora_B" and self.lora_scaling != 1.0: tensor.mul_(self.lora_scaling)

            # Check that dtype is compatible, or convert

            if tensor.dtype == torch.bfloat16:
                tensor = tensor.to(torch.float16)

            elif tensor.dtype == torch.float32:
                tensor = tensor.to(torch.float16)

            elif tensor.dtype == torch.float16:
                pass

            else: raise ValueError(f" ## Error: unsupported tensor dtype in {self.lora_path}")

            # Move to target device

            tensor = safe_move_tensor(tensor, target_module.device())
            if lora_half == "lora_A": target_module.lora_a_tensors[self] = tensor
            if lora_half == "lora_B": target_module.lora_b_tensors[self] = tensor

            # Store adapter tensor

            self.tensors[target_key] = tensor
            self.target_modules[target_key] = target_module

        self._finalize_gate_fuse()
        self.model.update_loras()


    def _finalize_gate_fuse(self):
        """Expand buffered q/gate adapter halves into the fused q_proj layout.

        Fused rows are per-head [q(hd), gate(hd)]. A half's B (r, nq*hd) is
        scattered into a zero (r, nq*2*hd) at its slot, so the delta lands only
        on its own rows. When BOTH halves target the same module their ranks
        concatenate: (x @ [A_q|A_g]) @ [B_q_exp; B_g_exp] = the interleaved sum
        of the two deltas (the zero slots keep them disjoint).
        """
        for qmod, halves in self._gate_fuse_buf.items():
            nq, hd = qmod._gate_fuse_heads, qmod._gate_fuse_hd
            a_parts, b_parts = [], []
            for half in ("q", "gate"):
                h = halves.get(half)
                if h is None: continue
                a, b = h.get("lora_A"), h.get("lora_B")
                if a is None or b is None:
                    raise ValueError(f" ## Error: incomplete q/gate LoRA pair for {qmod.key} in {self.lora_path}")
                r = a.shape[1]
                b_exp = torch.zeros(r, nq, 2, hd, dtype = b.dtype, device = b.device)
                b_exp[:, :, 0 if half == "q" else 1, :] = b.view(r, nq, hd)
                a_parts.append(a)
                b_parts.append(b_exp.reshape(r, nq * 2 * hd))
            a_f = torch.cat(a_parts, dim = 1) if len(a_parts) > 1 else a_parts[0]
            b_f = torch.cat(b_parts, dim = 0) if len(b_parts) > 1 else b_parts[0]
            a_f = safe_move_tensor(a_f.contiguous(), qmod.device())
            b_f = safe_move_tensor(b_f.contiguous(), qmod.device())
            qmod.lora_a_tensors[self] = a_f
            qmod.lora_b_tensors[self] = b_f
            for tk, tm in self.target_modules.items():
                if tm is qmod and tk not in self.tensors:
                    self.tensors[tk] = a_f if tk.endswith("lora_A.weight") else b_f
        self._gate_fuse_buf = {}


    def unload(self):

        for k, v in self.target_modules.items():
            # Embedding/head modules carry trained-table shards, not A/B dicts.
            if self in getattr(v, "lora_a_tensors", {}): del v.lora_a_tensors[self]
            if self in getattr(v, "lora_b_tensors", {}): del v.lora_b_tensors[self]
            if self in getattr(v, "lora_a_tp", {}): del v.lora_a_tp[self]
            if self in getattr(v, "lora_b_tp", {}): del v.lora_b_tp[self]
            getattr(v, "_lora_compacted", {}).pop(self, None)
            if self in getattr(v, "lora_embed_shards", {}): del v.lora_embed_shards[self]
            if self in getattr(v, "lora_head_shards", {}): del v.lora_head_shards[self]

        self.tensors = {}
        self.target_modules = {}

        self.model.update_loras()





