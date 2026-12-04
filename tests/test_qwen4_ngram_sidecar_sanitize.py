import mlx.core as mx
import pytest

from mtplx.models.qwen4_exp import Model, ModelArgs


@pytest.mark.parametrize("sidecar", [True, False])
def test_sanitize_only_materializes_ngram_shards_without_sidecar(sidecar, monkeypatch):
    with mx.stream(mx.cpu):
        model = Model(
            ModelArgs(
                text_config={
                    "hidden_size": 32,
                    "vocab_size": 64,
                    "num_hidden_layers": 1,
                    "layer_types": ["full_attention"],
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "hc_lowrank": 4,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 16,
                    "shared_expert_intermediate_size": 16,
                    "ple_layer_ids": [1],
                    "ple_embed_dim": 32,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 7,
                    "make_ngram_vocab_size_divisible_by": 4,
                    "ngram_sidecar": sidecar,
                }
            )
        )
        table = model.layers[0].ple.ple_embedding.ngram_embedding
        prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
        output_key = "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.weight"
        first_shard = mx.ones((2, table.dim))
        second_shard = mx.full((3, table.dim), 2.0)
        embedding = mx.ones((64, 32))
        weights = {
            f"{prefix}.shard_1.weight": second_shard,
            f"{prefix}.shard_0.weight": first_shard,
            "model.language_model.embed_tokens.weight": embedding,
        }

        if sidecar:
            weights[f"{prefix}.shards.0.weight"] = first_shard
            weights[f"{prefix}.weight_scale"] = mx.ones((1,))

            def forbid_concat(*args, **kwargs):
                pytest.fail("sidecar weights must never be concatenated")

            monkeypatch.setattr(mx, "concatenate", forbid_concat)

        sanitized = model.sanitize(weights)
        embedding_key = "language_model.model.embed_tokens.weight"
        assert sanitized[embedding_key] is embedding
        if sidecar:
            assert set(sanitized) == {embedding_key}
        else:
            assert set(sanitized) == {embedding_key, output_key}
            actual = sanitized[output_key]
            assert actual.shape == (table.rows, table.dim)
            assert bool(mx.all(actual[:2] == 1))
            assert bool(mx.all(actual[2:5] == 2))
            assert bool(mx.all(actual[5:] == 0))
