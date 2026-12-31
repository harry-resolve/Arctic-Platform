# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GLM-5.3-Flash cut into stages against the whole model, from a checkpoint on disk through the training loader.

16 gloo ranks (2 pipelines x 2 stages x SP 4, EP 2, nodes of 4 ranks) run a tiny model under ZeRO-2 and the stage
schedule. The whole model runs each pipeline's packs on 4 ranks of its own, which groups the experts as a stage does. CPU stand-ins replace the kernels that need a GPU (KDA,
the causal convolution, the expert exchange); both runs use the same ones.
"""

from __future__ import annotations

import os
import sys
import time
import types
from dataclasses import replace
from datetime import timedelta
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from arctic_platform.model.parallel import stages
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

pytest.importorskip("transformers.models.glm5_next")
pytestmark = pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")

_LAYERS, _SP, _EP, _NODE, _PIPELINES = 8, 4, 2, 4, 2
_PER_STAGE = [5, 3]
_TOKENS = 32  # per rank
_PACKS = 3
_EXPERTS, _TOPK = 8, 2
_PREFIX = "model.language_model."


def _config(**text_overrides):
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

    text = dict(
        vocab_size=64,
        pad_token_id=0,
        eos_token_id=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=_EXPERTS,
        num_experts_per_tok=_TOPK,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_rope_head_dim=0,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=16,
        index_kpool=4,
        linear_num_heads=4,
        linear_head_dim=8,
        hc_mult=2,
        layer_types=["linear_attention", "indexed_attention"] * (_LAYERS // 2),
        mlp_layer_types=["dense", "dense"] + ["sparse"] * (_LAYERS - 2),
    )
    vision = dict(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=32,
        projection_intermediate_size=16,
        image_size=14,
        patch_size=14,
    )
    tokens = ("image", "video", "image_start", "image_end", "video_start", "video_end")
    config = Glm5NextConfig(
        text_config=text | text_overrides,
        vision_config=vision,
        **{f"{name}_token_id": 2 + i for i, name in enumerate(tokens)},
    )
    config.use_grouped_mm = False
    return config


def _whole_model(config, dtype=torch.bfloat16, device="meta"):
    from arctic_platform.model.implementations.glm53.modeling_glm5_next import Glm5NextForConditionalGenerationPrimeRL

    with torch.device(device):
        return Glm5NextForConditionalGenerationPrimeRL.from_config(config, dtype=dtype)


def _layout(stage: int, per_stage=_PER_STAGE):
    return stages.rank_layout(
        stage, len(per_stage), 1, 1, 1, sum(per_stage), num_stages=len(per_stage), layers_per_stage=per_stage
    )


def _write_checkpoint(path) -> None:
    from safetensors.torch import save_file

    config = _config()
    config.save_pretrained(path)
    torch.manual_seed(0)
    model = _whole_model(config, device="cpu")
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim > 1:
                param.copy_(torch.randn(param.shape, generator=generator) * 0.2)
    state = model.convert_to_hf(dict(model.state_dict()))
    save_file({name: value.contiguous().clone() for name, value in state.items()}, path / "model.safetensors")


# --- without processes: what a stage holds, and what is refused ---


@pytest.mark.parametrize("per_stage", ([5, 3], [2, 1, 4, 1]))
def test_stages_partition_the_parameters_under_their_global_names(monkeypatch, per_stage):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage

    monkeypatch.setenv(stages.LAYERS_ENV, ",".join(map(str, per_stage)))
    whole = _whole_model(_config())
    shapes = {name: (value.shape, value.dtype) for name, value in whole.state_dict().items()}
    seen: dict = {}
    for stage in range(len(per_stage)):
        model, layout = _whole_model(_config()), _layout(stage, per_stage)
        keep_stage(model, layout)
        mine = {name: (value.shape, value.dtype) for name, value in model.state_dict().items()}
        assert not seen.keys() & mine.keys()
        seen |= mine
        layers = model.model.language_model.layers
        assert [int(name) for name, _ in layers.named_children()] == list(layout.layers)
        for number, layer in zip(layout.layers, layers, strict=True):
            original = whole.model.language_model.layers[number]
            for field in ("_replay_layer_idx", "_replay_layers", "_replay_layers_with_pools", "_indexer_pool_rows"):
                assert getattr(layer, field) == getattr(original, field)
            assert layer.self_attn.layer_idx == number
        assert ("lm_head.weight" in mine) == (f"{_PREFIX}norm.weight" in mine) == layout.is_last
        assert (f"{_PREFIX}embed_tokens.weight" in mine) == layout.is_first
        assert any(".visual." in name for name in mine) == layout.is_first
    assert seen == shapes


def test_checkpointing_and_placement_name_layers_globally(monkeypatch):
    from arctic_platform.model.config import ActivationCheckpointConfig
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe.expert_placement import _moe_layers
    from arctic_platform.model.implementations.qwen35.model_builder import apply_ac

    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    for stage, wrapped in ((0, [0, 3]), (1, [6])):
        model, layout = _whole_model(_config()), _layout(stage)
        monkeypatch.setattr(stages, "_LAYOUT", layout)
        keep_stage(model, layout)
        apply_ac(model, ActivationCheckpointConfig(layers=[0, 3, 6]))
        layers = dict(model.model.language_model.layers.named_children())
        assert list(layers) == [str(number) for number in layout.layers]
        assert [int(name) for name, layer in layers.items() if type(layer).__name__ == "CheckpointWrapper"] == wrapped
        assert [number for number, _ in _moe_layers(model)] == [number for number in layout.layers if number >= 2]


def test_cuts_the_model_cannot_take_are_refused(monkeypatch):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage

    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    tied = _config()
    tied.tie_word_embeddings = True
    for stage in range(2):
        with pytest.raises(ValueError, match="separate embedding and LM head"):
            keep_stage(types.SimpleNamespace(config=tied), _layout(stage))
        # Layer 5 (sparse) takes the selection of layer 4, on the other side of the cut.
        types_ = ["linear_attention"] * 4 + ["indexed_attention"] * 4
        shared = _config(layer_types=types_, indexer_types=["full"] * 5 + ["shared"] + ["full"] * 2)
        with pytest.raises(ValueError, match="cannot start at layer 5"):
            keep_stage(_whole_model(shared), _layout(stage))
    with pytest.raises(ValueError, match="sum to 8"):
        monkeypatch.setenv(stages.LAYERS_ENV, "5,4")
        keep_stage(_whole_model(_config()), _layout(0, [5, 4]))
    monkeypatch.delenv(stages.LAYERS_ENV)
    with pytest.raises(ValueError, match="laid out with"):  # the split of a model with another layer count
        keep_stage(_whole_model(_config()), _layout(0))


def test_the_cut_is_checked_against_the_truncated_model(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm
    from arctic_platform.model.loaders.flash_moe import _FlashLoadOptions

    _config().save_pretrained(tmp_path)
    options = _FlashLoadOptions(debug={"num_layers": 4})
    config = glm._build_model_config(str(tmp_path), _EP, 1, "bfloat16", "sparse_mla", options)

    def build():
        return glm._get_model(config, torch.device("meta"), torch.bfloat16)

    monkeypatch.setenv(stages.LAYERS_ENV, "3,1")
    for stage in range(2):
        model, layout = build(), _layout(stage, [3, 1])
        glm._adapter().keep_stage(model, layout)
        kept = [int(name) for name, _ in model.model.language_model.layers.named_children()]
        assert kept == list(layout.layers) == [[0, 1, 2], [3]][stage]
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")  # the cut of the untruncated model
    with pytest.raises(ValueError, match="sum to 4"):
        glm._adapter().keep_stage(build(), _layout(0))


def _stage_on_cpu(stage: int):
    from arctic_platform.model.implementations.glm53.stage_model import keep_stage
    from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head

    model = _whole_model(_config())
    keep_stage(model, _layout(stage))
    inject_prime_lm_head(model, chunk_size=16)
    return model.to_empty(device="cpu")


def test_inputs_a_stage_cannot_take_are_refused(monkeypatch):
    monkeypatch.setenv(stages.STAGES_ENV, "2")
    monkeypatch.setenv(stages.LAYERS_ENV, "5,3")
    monkeypatch.setattr(stages, "_LAYOUT", _layout(0))
    ids = torch.zeros(1, 8, dtype=torch.long)
    streams = torch.zeros(1, 8, 2, 32, dtype=torch.bfloat16)
    first, last = _stage_on_cpu(0), _stage_on_cpu(1)
    with pytest.raises(ValueError, match="takes no stage_input"):
        first(input_ids=ids, stage_input=streams)
    with pytest.raises(ValueError, match="needs the previous stage's output"):
        last(input_ids=ids)
    with pytest.raises(TypeError, match="must be torch.bfloat16"):
        last(input_ids=ids, stage_input=streams.float())
    with pytest.raises(ValueError, match="must be .1, tokens"):
        last(input_ids=ids, stage_input=streams[:, :, 0])
    with pytest.raises(ValueError, match="8 tokens, input_ids 4"):
        last(input_ids=ids[:, :4], stage_input=streams)
    for model, given in ((first, {}), (last, {"stage_input": streams})):
        with pytest.raises(NotImplementedError, match="vision input"):
            model(input_ids=ids, pixel_values=torch.zeros(1), **given)
        with pytest.raises(NotImplementedError, match="router balance loss"):
            model(input_ids=ids, moe_balance_rows=(torch.zeros(1), 1), **given)
        with pytest.raises(ValueError, match="use_cache"):
            model(input_ids=ids, use_cache=True, **given)


def test_options_and_families_without_stages_are_refused(monkeypatch):
    from arctic_platform.model import factory
    from arctic_platform.model.config import ModelSpec
    from arctic_platform.model.config import ParallelismConfig
    from arctic_platform.model.config import Patches
    from arctic_platform.model.loader import LoaderContext
    from arctic_platform.model.loaders import flash_moe

    monkeypatch.setenv(stages.STAGES_ENV, "2")

    def spec(options=None, **fields):
        fields = {"parallelism": ParallelismConfig(expert_parallel=8)} | fields
        return ModelSpec(model_path_or_name="x", loader_options=options or {}, **fields)

    for option in ("vllm_aligned", "moe_use_sonicmoe", "expert_replicas", "ultraep_spares"):
        with pytest.raises(NotImplementedError, match=option):
            value = 1 if option in ("expert_replicas", "ultraep_spares") else True
            flash_moe.load_glm5_next(LoaderContext(spec=types.SimpleNamespace(loader_options={option: value})))
    family = mock.PropertyMock(return_value="glm5_next")
    monkeypatch.setattr(LoaderContext, "hf_model_family", family)
    with pytest.raises(NotImplementedError, match="LoRA"):
        factory.build_model(spec(patches=Patches(peft={"peft_type": "LORA"})))
    with pytest.raises(NotImplementedError, match="GLM-5.3-Flash only"):
        factory.build_model(spec(parallelism=ParallelismConfig()))
    family.return_value = "qwen4_exp"
    with pytest.raises(NotImplementedError, match="GLM-5.3-Flash only"):
        factory.build_model(spec())


# --- 16 ranks against the whole model ---


def _stand_ins():
    """CPU versions of the GPU kernels. Returns the modules to install."""
    import arctic_platform.model.implementations.moe.layers.moe as moe_layers
    from tests.model import test_expert_placement as placement
    from tests.model import test_glm53_kda_state_chain as chain

    kda = types.ModuleType("fla.ops.kda")
    fla, ops, conv = types.ModuleType("fla"), types.ModuleType("fla.ops"), types.ModuleType("causal_conv1d")
    kda.chunk_kda, fla.ops, ops.kda, conv.causal_conv1d_fn = chain._chunk_kda, ops, kda, chain._causal_conv1d_fn

    def all_to_all(outputs, inputs, group=None, async_op=False):  # gloo has no list form
        rows = torch.empty((len(inputs), *inputs[0].shape), dtype=inputs[0].dtype)
        ones = [1] * len(inputs)
        dist.all_to_all_single(rows, torch.stack([x.contiguous() for x in inputs]), ones, ones, group=group)
        for output, row in zip(outputs, rows):
            output.copy_(row)

    dist.all_to_all = all_to_all
    exchange = types.SimpleNamespace(**vars(placement._FAKE_EP), configure_num_sms=lambda _num: None)
    moe_layers.get_ep_comm_module = lambda _backend: exchange
    from arctic_platform.model.implementations.qwen35 import model_builder

    model_builder.get_ep_comm_module = moe_layers.get_ep_comm_module
    model_builder._move_buffers_to_cuda = lambda _model, _config: None
    return {"fla": fla, "fla.ops": ops, "fla.ops.kda": kda, "causal_conv1d": conv}


def _load(path: str, groups):
    """The training loader, on the CPU."""
    from torch.distributed.device_mesh import DeviceMesh

    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen
    from arctic_platform.model.loaders.flash_moe import _FlashLoadOptions
    from arctic_platform.model.parallel.groups import expert_parallel_group

    class CpuMesh:
        @staticmethod
        def from_group(group, device_type, mesh_dim_names):
            return DeviceMesh.from_group(group=group, device_type="cpu", mesh_dim_names=mesh_dim_names)

    def model_config(*args):
        return replace(glm._build_model_config(*args), fsdp_cpu_offload=True)

    options = _FlashLoadOptions(
        ac_config={},
        moe_use_grouped_mm=True,
        fused_cross_entropy=False,
        fused_lm_head_token_chunk_size=16,
    )
    return qwen._load_moe_model(
        replace(glm._adapter(), build_model_config=model_config),
        glm.load_glm5_next_model_for_deepspeed,
        model_name=path,
        optimization_dtype="bfloat16",
        attn_implementation="sparse_mla",
        ep_size=_EP,
        sp_size=_SP,
        sp_group=groups.sp_group,
        ep_group=expert_parallel_group(_EP),
        options=options,
        device_mesh_type=CpuMesh,
    )


def _pack(index: int, pipeline: int, sp_rank: int) -> tuple[dict, torch.Tensor]:
    """The rank's slice of one pack, and the gradient of its log-probabilities."""
    length = _SP * _TOKENS
    generator = torch.Generator().manual_seed(100 * index + pipeline)
    ids = torch.randint(8, 64, (1, length), generator=generator)
    first_row = length // 2 + 7
    positions = torch.cat([torch.arange(first_row), torch.arange(length - first_row)])[None]
    cotangent = torch.randn((1, length), generator=generator)
    mine = slice(sp_rank * _TOKENS, (sp_rank + 1) * _TOKENS)
    kwargs = dict(input_ids=ids[:, mine], position_ids=positions[:, mine], labels=ids.roll(-1, 1)[:, mine])
    if index == 1:  # replayed routes: experts 0 and 1 take every token, so the others get no rows
        kwargs["routed_experts"] = torch.arange(_TOPK).expand(1, _TOKENS, _LAYERS, _TOPK).contiguous()
    return kwargs, cotangent[:, mine]


def _run(path: str, world: int, num_stages: int, rank: int, groups, whole_pipeline: int) -> dict:
    from deepspeed.utils import groups as ds_groups
    from deepspeed.utils import safe_get_full_grad

    from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
    from arctic_platform.common.deepspeed_engine import build_deepspeed_config
    from arctic_platform.common.deepspeed_engine import initialize_training_engine
    from arctic_platform.common.optimizer import OptimizerSettings
    from arctic_platform.common.stage_schedule import StageCall
    from arctic_platform.common.stage_schedule import run_stage_schedule
    from arctic_platform.model.loader import canonical_parameter_name

    layout = stages.current_layout()
    ds_config = build_deepspeed_config(
        TrainingEngineSpec(
            dtype="bfloat16", world_size=world, sequence_parallel=_SP, fp32_masters=True, gradient_clipping=1.0
        )
    )
    ds_config["zero_optimization"] = {"stage": 2}
    ds_config.pop("sequence_parallel_size")  # some DeepSpeed releases take it as their own sequence parallelism
    model = _load(path, groups)
    engine, _, _ = initialize_training_engine(
        model,
        ds_config,
        optimizer=OptimizerSettings(name="torch_adamw", lr=0.1, eps=1.0, weight_decay=0.0),
        ep_size=_EP,
        mpu=ds_groups.mpu,
        model_path=path,
        rank=rank,
    )
    params = {canonical_parameter_name(name): param for name, param in model.named_parameters()}
    start = {name: param.detach().clone() for name, param in params.items()}
    outputs: list = []  # (layer, streams) in the order the layers ran forward
    grads: dict = {name: [] for name in params}
    for name, layer in model.model.language_model.layers.named_children():
        # On the checkpoint wrapper: it runs once per pack, its recompute does not pass here.
        layer.register_forward_hook(lambda _m, _a, out, name=name: outputs.append((int(name), out[0].detach())))
    for name, param in params.items():
        param.register_hook(lambda grad, name=name: grads[name].append(grad.detach().clone()))

    pipeline = whole_pipeline if layout is None else layout.pipeline
    layout = layout or stages.rank_layout(rank, world, _SP, _EP, _NODE, _LAYERS, num_stages=1)
    sp_rank = dist.get_rank(groups.sp_group)
    assert sp_rank == layout.sp_rank
    packs = [_pack(index, pipeline, sp_rank) for index in range(_PACKS)]
    logprobs = []

    def loss(output, cotangent):
        logprobs.append(output["logprobs"].detach())
        return (output["logprobs"] * cotangent).sum()

    calls = [
        StageCall(
            index=index,
            boundary=index == _PACKS - 1,
            padding=False,
            forward_kwargs=lambda kwargs=kwargs: dict(kwargs),
            loss=(lambda output, cotangent=cotangent: loss(output, cotangent)) if layout.is_last else None,
        )
        for index, (kwargs, cotangent) in enumerate(packs)
    ]
    run_stage_schedule(engine, calls, layout)
    reduced = {name: safe_get_full_grad(param) for name, param in params.items()}
    engine.step()
    refusals = []
    for method in (engine.save_checkpoint, engine.load_checkpoint) if num_stages > 1 else ():
        with pytest.raises(NotImplementedError) as refusal:
            method("unused")
        refusals.append(str(refusal.value))
    return dict(
        at=(pipeline, sp_rank),
        start=start,
        outputs=outputs,
        grads=grads,
        reduced=reduced,
        logprobs=logprobs,
        norm=float(engine.get_global_grad_norm()),
        refusals=refusals,
    )


def _rank_main(rank: int, world: int, num_stages: int, port: int, root: str, name: str, pipeline: int) -> None:
    import deepspeed

    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu
    from arctic_platform.model.parallel.groups import setup_parallel_groups

    torch.set_num_threads(1)
    if num_stages > 1:
        os.environ[stages.STAGES_ENV] = str(num_stages)
        os.environ[stages.LAYERS_ENV] = ",".join(map(str, _PER_STAGE))
        stages.SUPPORTED_EP_SIZE = _EP
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world)
    )
    deepspeed.init_distributed(dist_backend="gloo", timeout=timedelta(minutes=5))
    try:
        groups = setup_parallel_groups(_SP, _EP, world_size=world, gpus_per_node=_NODE)
        with mock.patch.dict(sys.modules, _stand_ins()), _integer_histc_on_cpu():
            torch.save(_run(f"{root}/checkpoint", world, num_stages, rank, groups, pipeline), f"{root}/{name}-{rank}")
    finally:
        dist.destroy_process_group()


def _spawn(root, name: str, world: int, num_stages: int, pipeline: int = 0) -> list[dict]:
    port = reserve_free_port(get_unique_port_number() + 1, span=7, reuse_addr=True)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        args = (world, num_stages, port, str(root), name, pipeline)
        context = torch.multiprocessing.spawn(_rank_main, args=args, nprocs=world, join=False)
        deadline = time.monotonic() + 300
        try:
            while not context.join(timeout=5):
                assert time.monotonic() < deadline, "the ranks did not finish: a collective is waiting for a peer"
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / f"{name}-{rank}") for rank in range(world)]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """``{(pipeline, sp_rank): whole run}`` and ``{(pipeline, sp_rank): [run of each stage]}``."""
    root = tmp_path_factory.mktemp("stages")
    (root / "checkpoint").mkdir()
    _write_checkpoint(root / "checkpoint")
    whole = {}
    for pipeline in range(_PIPELINES):
        whole |= {run["at"]: run for run in _spawn(root, f"whole{pipeline}", _SP, 1, pipeline)}
    staged: dict = {}
    for run in _spawn(root, "staged", _PIPELINES * 2 * _SP, 2):
        staged.setdefault(run["at"], []).append(run)
    return whole, staged


def test_stages_load_the_whole_models_weights(runs):
    whole, staged = runs
    for at, parts in staged.items():
        names = [name for part in parts for name in part["start"]]
        assert sorted(names) == sorted(whole[at]["start"])
        for part in parts:
            for name, value in part["start"].items():
                torch_assert_equal(value, whole[at]["start"][name])


def test_every_layers_output_has_the_whole_models_bits(runs):
    whole, staged = runs
    for at, parts in staged.items():
        for number in range(_LAYERS):
            expected = [streams for layer, streams in whole[at]["outputs"] if layer == number]
            actual = [streams for part in parts for layer, streams in part["outputs"] if layer == number]
            assert len(actual) == _PACKS
            for ours, theirs in zip(actual, expected, strict=True):
                assert ours.dtype == torch.bfloat16
                assert ours.abs().max() > 0
                torch_assert_equal(ours, theirs)
        assert not parts[0]["logprobs"]
        for ours, theirs in zip(parts[1]["logprobs"], whole[at]["logprobs"], strict=True):
            torch_assert_equal(ours, theirs)


def test_every_packs_gradients_have_the_whole_models_bits(runs):
    whole, staged = runs
    for at, parts in staged.items():
        for part in parts:
            for name, grads in part["grads"].items():
                for ours, theirs in zip(grads, whole[at]["grads"][name], strict=True):
                    assert ours.dtype == theirs.dtype
                    torch_assert_equal(ours, theirs)


def test_every_pack_gives_every_used_parameter_one_gradient(runs):
    """Gradients are matched over packs by position, so none may be skipped, also not an expert's without rows: in
    pack 1 the second rank of each expert group holds only such experts. The vision tower and the sparse-attention
    indexers take no gradient in any pack, with or without stages."""
    whole, staged = runs
    for at, parts in staged.items():
        for part in [*parts, whole[at]]:
            for name, grads in part["grads"].items():
                unused = ".visual." in name or ".self_attn.indexer." in name
                assert len(grads) == (0 if unused else _PACKS), name
                if name.endswith((".experts.w1", ".experts.w2", ".experts.w3")):
                    idle = at[1] % _EP == 1
                    assert [bool(grad.any()) for grad in grads] == [True, not idle, True], name


def test_reduced_gradients_are_the_mean_over_pipelines_and_the_norm_covers_the_model(runs):
    # FP32 rounding only: gloo cuts other buckets into other segments and adds them in another order.
    whole, staged = runs
    squares = {}
    for (pipeline, sp_rank), parts in staged.items():
        for part in parts:
            for name, ours in part["reduced"].items():
                theirs = sum(whole[p, sp_rank]["reduced"][name].double() for p in range(_PIPELINES)) / _PIPELINES
                torch_assert_close(ours.double(), theirs, rtol=0, atol=float(theirs.abs().max()) * 1e-5)
                squares[name, sp_rank % _EP if ".experts." in name else 0] = float(theirs.square().sum())
    norms = {run["norm"] for parts in staged.values() for run in parts}
    assert len(norms) == 1
    assert norms.pop() == pytest.approx(sum(squares.values()) ** 0.5, rel=1e-5, abs=0)


def test_resumable_checkpoints_are_refused(runs):
    _, staged = runs
    for parts in staged.values():
        for part in parts:
            assert len(part["refusals"]) == 2
