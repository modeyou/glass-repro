"""Retrieval isolation, empty-bucket numerics and GLASS ablations."""

from itertools import product
from pathlib import Path

import pytest
import torch

from src.models.glass import GLASS
from src.models.t5_blocks import T5Attention, T5LayerNorm, T5RelativePositionBias
from src.tokenizer.vocab import SIDVocab
from src.utils.io import load_config

ROOT = Path(__file__).resolve().parents[1]
VOCAB = SIDVocab([3, 4, 2])
SMALL = {
    "d_model": 12,
    "d_ff": 24,
    "num_heads": 2,
    "d_kv": 4,
    "num_encoder_layers": 2,
    "num_decoder_layers": 2,
}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def batch():
    torch.manual_seed(31)
    history = torch.tensor([[0, 0, 0, 1, 4, 8], [3, 7, 9, 2, 5, 8]])
    return {
        "history_tokens": history,
        "history_mask": history.ne(0).long(),
        "sidtier": torch.rand(2, 12),
        "sim_tokens": torch.tensor([[2, 6, 8, 2, 4, 9], [1, 5, 9, 1, 6, 8]]),
        "labels": torch.tensor([[2, 7, 9], [1, 4, 8]]),
    }


@pytest.mark.parametrize(
    "gate_input,gate_mode",
    list(product(("paper", "author"), ("adaptive", "fixed_0.5"))),
)
def test_step_zero_is_bitwise_independent(batch, gate_input, gate_mode):
    model = GLASS(
        VOCAB, {"model": dict(SMALL, gate_input=gate_input, gate_mode=gate_mode)}
    ).eval()
    with torch.no_grad():
        before = model(**batch)["logits"]
        batch["sim_tokens"] = torch.zeros_like(batch["sim_tokens"])
        after = model(**batch)["logits"]
        assert torch.equal(before[:, 0], after[:, 0])
        assert not torch.equal(before[:, 1:], after[:, 1:])
        # Future teacher-forced inputs cannot influence BOS either.
        batch["labels"] = batch["labels"].flip(0)
        assert torch.equal(before[:, 0], model(**batch)["logits"][:, 0])


def test_stop_gradient_only_on_retrieval_lookup(batch):
    model = GLASS(VOCAB, {"model": SMALL})
    assert model.shared.weight is model.lm_head.weight
    model.encode_sim(batch["sim_tokens"]).square().sum().backward()
    assert model.shared.weight.grad is None
    assert torch.count_nonzero(model.sim_projector.weight.grad) > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_empty_bucket_forward_backward(batch, dtype):
    model = GLASS(VOCAB, {"model": SMALL}).to(dtype)
    output = model(**batch, sim_mask=torch.zeros_like(batch["sim_tokens"]))
    assert torch.isfinite(output["logits"]).all()
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fully_masked_attention_is_exact_zero(dtype):
    attn = T5Attention(8, 2, 3, dropout_rate=0).to(dtype)
    x = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
    mask = torch.tensor([[False, False, False], [False, True, True]])
    out, _ = attn(x, key_mask=mask, causal=True)
    assert out[0].count_nonzero() == 0 and out[1, 0].count_nonzero() == 0
    assert out[1, 1:].count_nonzero() > 0
    out.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_norm_and_position_buckets():
    x = torch.tensor([[10000.0, -10000.0]], dtype=torch.float16)
    assert torch.equal(T5LayerNorm(2)(x), x.sign())
    for bidirectional in (True, False):
        bias = T5RelativePositionBias(2, bidirectional)
        with torch.no_grad():
            bias.embedding.weight.copy_(torch.arange(32)[:, None])
        values = bias(140, 140, "cpu")
        assert values.shape == (1, 2, 140, 140)
        assert values[0, 0, 1, 0] == 1
        assert values[0, 0, 0, 1] == (17 if bidirectional else 0)
        assert values[0, 0, -1, 0] == (15 if bidirectional else 31)


@pytest.mark.parametrize(
    "variant,tier,shs",
    [
        ("tiger_vanilla", False, False),
        ("glass_sidtier_only", True, False),
        ("glass_shs_only", False, True),
        ("glass_full", True, True),
    ],
)
@pytest.mark.parametrize(
    "position,gate_input,mode",
    list(
        product(
            ("head", "tail"),
            ("paper", "author"),
            ("adaptive", "fixed_0.5"),
        )
    ),
)
def test_ablation_modes(batch, variant, tier, shs, position, gate_input, mode):
    cfg = load_config(
        ROOT / "configs/kuairec.yaml", ROOT / f"configs/experiments/{variant}.yaml"
    )
    cfg["model"].update(
        SMALL, sidtier_pos=position, gate_input=gate_input, gate_mode=mode
    )
    model = GLASS(VOCAB, cfg)
    assert (model.use_sidtier, model.use_shs) == (tier, shs)
    if not tier:
        batch.pop("sidtier")
    if not shs:
        batch.pop("sim_tokens")
    output = model(**batch)
    assert output["logits"].shape == (2, 3, VOCAB.vocab_size)
    assert torch.isfinite(output["loss"])
    if shs:
        assert output["per_sample_gate"].shape == (2,)
        assert torch.equal(output["avg_gate"], output["per_sample_gate"].mean())
        if mode == "fixed_0.5":
            assert output["avg_gate"].item() == 0.5
    else:
        assert output["per_sample_gate"] is None and output["avg_gate"] == 0
    output["loss"].backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


@pytest.mark.parametrize("position", ["head", "tail"])
def test_tier_mask_and_shift(batch, position):
    model = GLASS(VOCAB, {"model": dict(SMALL, sidtier_pos=position)})
    history, mask = batch["history_tokens"], batch["history_mask"]
    with pytest.raises(ValueError, match="sidtier"):
        model.forward_encoder(history, mask)
    _, actual = model.forward_encoder(history, mask, batch["sidtier"])
    tier = torch.ones(2, 1, dtype=torch.bool)
    expected = [tier, mask.bool()] if position == "head" else [mask.bool(), tier]
    assert actual.dtype == torch.bool and torch.equal(actual, torch.cat(expected, 1))
    assert model._shift_right(batch["labels"]).tolist() == [
        [VOCAB.bos_id, 2, 7],
        [VOCAB.bos_id, 1, 4],
    ]
