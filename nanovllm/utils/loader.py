import os
import re
from glob import glob

import torch
from safetensors import safe_open
from torch import nn


_EXPERT_RE = re.compile(r"\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    expert_modules_mapping = getattr(model, "expert_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                loaded_weight = f.get_tensor(weight_name)
                expert_match = _EXPERT_RE.search(weight_name)
                if expert_match:
                    expert_id = int(expert_match.group(1))
                    stack_param, shard_id = expert_modules_mapping[expert_match.group(2)]
                    param_name = weight_name[:expert_match.start()] + f".experts.{stack_param}"
                    param = model.get_parameter(param_name)
                    param.weight_loader(param, loaded_weight, expert_id, shard_id)
                    continue
                for source_name, (target_name, shard_id) in packed_modules_mapping.items():
                    if source_name in weight_name:
                        param_name = weight_name.replace(source_name, target_name)
                        param = model.get_parameter(param_name)
                        param.weight_loader(param, loaded_weight, shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, loaded_weight)
