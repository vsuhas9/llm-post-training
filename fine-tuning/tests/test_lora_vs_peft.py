"""The from-scratch LoRA must behave exactly like PEFT's LoRA given the same weights."""
from __future__ import annotations

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM

from lora_lab.lora import LoRALinear, count_parameters, inject_lora, merge_lora, unmerge_lora

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TARGETS = ["q_proj", "v_proj"]
R, ALPHA = 4, 8.0


@pytest.fixture(scope="module")
def base_model():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()


def _ours_and_peft(base_model):
    ours = copy.deepcopy(base_model)
    inject_lora(ours, TARGETS, r=R, alpha=ALPHA)
    peft = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS, bias="none"),
    )
    # B starts at zero in both, which would make the comparison trivial,
    # so give both implementations the same random A and B.
    g = torch.Generator().manual_seed(1)
    ours_layers = {n: m for n, m in ours.named_modules() if isinstance(m, LoRALinear)}
    for name, layer in ours_layers.items():
        layer.lora_A.data = torch.randn(layer.lora_A.shape, generator=g)
        layer.lora_B.data = torch.randn(layer.lora_B.shape, generator=g)
        peft_layer = peft.base_model.model.get_submodule(name)
        peft_layer.lora_A["default"].weight.data = layer.lora_A.data.clone()
        peft_layer.lora_B["default"].weight.data = layer.lora_B.data.clone()
    return ours.eval(), peft.eval(), ours_layers


def test_forward_matches_peft(base_model):
    ours, peft, _ = _ours_and_peft(base_model)
    ids = torch.randint(0, 1000, (2, 12), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        a = ours(input_ids=ids).logits
        b = peft(input_ids=ids).logits
        base = base_model(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
    assert not torch.allclose(a, base, atol=1e-3), "adapter should actually change the output"


def test_fresh_adapter_is_identity(base_model):
    model = copy.deepcopy(base_model)
    inject_lora(model, TARGETS, r=R, alpha=ALPHA)  # B = 0 at init
    ids = torch.randint(0, 1000, (1, 8))
    with torch.no_grad():
        assert torch.allclose(model(input_ids=ids).logits, base_model(input_ids=ids).logits, atol=1e-6)


def test_merge_equals_w_plus_scaled_ba(base_model):
    ours, peft, layers = _ours_and_peft(base_model)
    before = {n: l.base.weight.detach().clone() for n, l in layers.items()}
    ids = torch.randint(0, 1000, (2, 10))
    with torch.no_grad():
        unmerged_out = ours(input_ids=ids).logits
    merge_lora(ours)
    for name, layer in layers.items():
        expected = before[name] + (ALPHA / R) * layer.lora_B @ layer.lora_A
        assert torch.allclose(layer.base.weight, expected, atol=1e-6)
    with torch.no_grad():
        assert torch.allclose(ours(input_ids=ids).logits, unmerged_out, atol=1e-5)
    # PEFT's merged weights must agree with ours.
    peft_merged = peft.merge_and_unload()
    for name, layer in layers.items():
        assert torch.allclose(layer.base.weight, peft_merged.get_submodule(name).weight, atol=1e-6)
    unmerge_lora(ours)
    for name, layer in layers.items():
        assert torch.allclose(layer.base.weight, before[name], atol=1e-6)


def test_only_lora_params_get_gradients(base_model):
    model = copy.deepcopy(base_model)
    inject_lora(model, TARGETS, r=R, alpha=ALPHA)
    for layer in model.modules():
        if isinstance(layer, LoRALinear):
            nn.init.normal_(layer.lora_B)  # non-zero B so A also receives gradient
    ids = torch.randint(0, 1000, (2, 8))
    model(input_ids=ids, labels=ids).loss.backward()
    for name, p in model.named_parameters():
        if "lora_" in name:
            assert p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0, name
        else:
            assert not p.requires_grad and p.grad is None, name


def test_trainable_count_matches_peft(base_model):
    ours, peft, layers = _ours_and_peft(base_model)
    expected = sum(R * (l.base.in_features + l.base.out_features) for l in layers.values())
    assert count_parameters(ours)["trainable"] == expected
    assert sum(p.numel() for p in peft.parameters() if p.requires_grad) == expected


def test_bad_targets_raise(base_model):
    with pytest.raises(ValueError):
        inject_lora(copy.deepcopy(base_model), ["does_not_exist"], r=R)
