"""Extract sparse feature activations from prompts"""

import re
from dataclasses import dataclass

import torch
from sae_lens import SAE
from transformer_lens.model_bridge import TransformerBridge

from monitor.model import load_model_and_sae


@dataclass(frozen=True)  # makes each field of the objects of this dataclass immutable
class FeatureHit:
    """One SAE feature and its maximum activation token across prompt tokens"""

    feature_id: int
    activation: float


def extract_features(prompt: str, k: int = 20) -> list[FeatureHit]:
    """Returns the active profile's top positive SAE features for a prompt"""
    model, sae = load_model_and_sae()
    return top_features(model, sae, prompt, k)


def top_features(model: TransformerBridge, sae: SAE, prompt: str, k: int = 20) -> list[FeatureHit]:
    """Return the top positive SAE features after exclusing the BOS token"""
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return []

    hook_point = sae.cfg.metadata.hook_name
    if hook_point is None:
        raise ValueError("The loaded SAE does not specify an activation hook")
    # Run blocks 0 to N to get hooks from block N; Firing later blocks changes nothing
    match = re.match(r"blocks\.(\d+)\.", hook_point)
    stop_at_layer = int(match.group(1)) + 1 if match else None

    tokens = model.to_tokens(prompt, prepend_bos=True)
    with torch.no_grad():
        _, cache = model.run_with_cache(
            tokens, names_filter=[hook_point], stop_at_layer=stop_at_layer
        )
        activations = cache[hook_point]  # get activations at the hook_point
        feature_activations = sae.encode(activations)[
            0, 1:, :
        ]  # select the first batch, seqlen starts from index 1 to end, select all d_sae
        if (
            feature_activations.shape[0] == 0
        ):  # if batch dimension is zero: meaning if there is no prompt
            return []

        max_activations = feature_activations.amax(
            dim=0
        )  # max_activations.shape [24,576] for GPT-2
        active_ids = torch.nonzero(
            max_activations > 0, as_tuple=True
        )[
            0
        ]  # select indexes whole values > 0 and saves all those indexes as a tuple and then [0] selects that tuple
        # active_ids looks like tensor([0, 2, 3, 5, ...])
        if active_ids.numel() == 0:  # checks if active_ids is empty
            return []

        count = min(k, active_ids.numel())
        values, indices = torch.topk(max_activations[active_ids], count, largest=True, sorted=True)
        feature_ids = active_ids[indices]

        return [
            FeatureHit(feature_id=int(feature_id.item()), activation=float(value.item()))
            for feature_id, value in zip(feature_ids, values, strict=True)
        ]
