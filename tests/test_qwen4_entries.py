"""Qwen4-35B-A3B in the catalog, next to the Qwen3.8-27B it may replace."""

import json

import pytest

from ainode.models.reasoning_parsers import reasoning_parser_for
from ainode.models.registry import CURATED_CLUSTER_MODELS
from ainode.models.tool_parsers import parser_for_model
from ainode.planner.compute import kv_bytes_per_token
from ainode.planner.facts import facts_from_config

IDS = ["qwen4-35b-a3b-nvfp4", "qwen4-35b-a3b-fp4-local"]


def _value(entry, flag):
    args = entry.extra_vllm_args
    return args[args.index(flag) + 1]


@pytest.mark.parametrize("name", IDS)
def test_the_recipe_is_complete(name):
    entry = CURATED_CLUSTER_MODELS[name]
    assert entry.engine_image == "vllm/vllm-openai:v0.36.0"
    assert entry.proven_tp == 1 and entry.verified is False
    for flag in ("--tokenizer-mode", "--tool-call-parser", "--reasoning-parser"):
        assert _value(entry, flag) == "qwen4"
    # Explicit, or the vision rule turns it into auto.
    assert _value(entry, "--kv-cache-dtype") == "fp8"
    for flag in ("--speculative-config", "--engram-config", "--compilation-config"):
        json.loads(_value(entry, flag))


@pytest.mark.parametrize("name", IDS)
def test_it_fits_where_the_27b_ran(name):
    old = CURATED_CLUSTER_MODELS["qwen3.8-27b-nvfp4"]
    assert CURATED_CLUSTER_MODELS[name].recommended_gmu == old.recommended_gmu


def test_only_the_bf16_lm_head_gets_a_quantized_draft_copy():
    # vLLM raises on a copy of an lm_head that is already quantized.
    nvfp4, local = (json.loads(_value(CURATED_CLUSTER_MODELS[i],
                                      "--speculative-config")) for i in IDS)
    assert nvfp4["draft_lm_head_quantization"] == "nvfp4"
    assert "draft_lm_head_quantization" not in local


def test_any_qwen4_gets_its_own_parsers():
    for repo in ("Qwen/Qwen4-35B-A3B-FP8", "RadixArk/Qwen4-35B-A3B-NVFP4"):
        assert parser_for_model(repo) == "qwen4"
        assert reasoning_parser_for(repo) == "qwen4"
    assert reasoning_parser_for("x/finetune", "Qwen4MoeForConditionalGeneration") == "qwen4"
    # Flash-Next's architecture is Qwen4Exp; it keeps the Qwen3 parser.
    assert reasoning_parser_for("x/finetune", "Qwen4ExpForConditionalGeneration") == ""
    assert parser_for_model("nvidia/Qwen3.8-Flash-Next-NVFP4") == "qwen3_xml"


def test_the_planner_counts_only_the_attention_layers():
    facts = facts_from_config({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 40, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "hidden_size": 2048,
            "max_position_embeddings": 1048576, "num_experts": 256,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10}})
    assert facts.attention_layers == 10
    assert kv_bytes_per_token(facts, "fp8") == 10240
