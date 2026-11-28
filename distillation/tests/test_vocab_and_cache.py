import numpy as np
import pytest
import torch
import torch.nn.functional as F

from kd_lab.cache import CachedExample, ShardWriter, TeacherCache
from kd_lab.losses import dense_kd_loss, sparse_topk_kd_loss
from kd_lab.vocab import align_vocab

# Same situation as Qwen2.5-Coder, scaled down:
# tokenizer 151,665 real tokens -> REAL; student head 151,936 -> STUDENT; teacher head 152,064 -> TEACHER
REAL, STUDENT, TEACHER = 20, 24, 28


def test_teacher_and_student_heads_differ_until_aligned():
    s = torch.randn(5, STUDENT)
    t = torch.randn(5, TEACHER)
    with pytest.raises(ValueError):
        dense_kd_loss(s, t)
    loss = dense_kd_loss(align_vocab(s, REAL), align_vocab(t, REAL))
    assert torch.isfinite(loss)


def test_padded_columns_do_not_leak_probability():
    t = torch.randn(5, TEACHER)
    t[:, REAL:] = 50.0  # untrained padded rows with huge logits
    lp = F.log_softmax(align_vocab(t, REAL), dim=-1)
    ids = lp.topk(5, dim=-1).indices
    assert int(ids.max()) < REAL  # top-k never picks a fake token
    assert torch.allclose(lp.exp().sum(-1), torch.ones(5))


def test_align_vocab_rejects_head_smaller_than_tokenizer():
    with pytest.raises(ValueError, match="share a vocabulary"):
        align_vocab(torch.randn(2, REAL - 1), REAL)


def test_sparse_loss_with_mismatched_heads_matches_dense_on_real_vocab():
    s = torch.randn(5, STUDENT)
    t = torch.randn(5, TEACHER)
    t_real = align_vocab(t, REAL)
    lp = F.log_softmax(t_real, dim=-1)
    vals, ids = lp.topk(REAL, dim=-1)
    sparse = sparse_topk_kd_loss(align_vocab(s, REAL), ids, vals)
    dense = dense_kd_loss(align_vocab(s, REAL), t_real)
    assert torch.allclose(sparse, dense, atol=1e-4)


def test_cache_roundtrip_across_shards(tmp_path):
    rng = np.random.default_rng(0)
    exs = []
    for i in range(5):
        prompt_len = 3 + i
        n_comp = 2 + i
        exs.append(CachedExample(
            input_ids=rng.integers(0, REAL, prompt_len + n_comp).astype(np.int32),
            prompt_len=prompt_len,
            topk_ids=rng.integers(0, REAL, (n_comp, 4)).astype(np.int32),
            topk_logprobs=(-rng.random((n_comp, 4))).astype(np.float16),
        ))
    w = ShardWriter(tmp_path, shard_size=2, meta={"top_k": 4, "vocab_size": REAL, "max_length": 64})
    for e in exs:
        w.add(e)
    manifest = w.close()
    assert len(manifest["shards"]) == 3 and manifest["num_examples"] == 5

    cache = TeacherCache(tmp_path)
    assert len(cache) == 5 and cache.top_k == 4 and cache.vocab_size == REAL
    for i in [4, 0, 3, 1, 2]:  # out of order, crossing shards
        got, want = cache[i], exs[i]
        assert got.prompt_len == want.prompt_len
        np.testing.assert_array_equal(got.input_ids, want.input_ids)
        np.testing.assert_array_equal(got.topk_ids, want.topk_ids)
        np.testing.assert_array_equal(got.topk_logprobs, want.topk_logprobs)


def test_cache_writer_requires_one_row_per_completion_token(tmp_path):
    w = ShardWriter(tmp_path, shard_size=10, meta={})
    with pytest.raises(ValueError):
        w.add(CachedExample(np.zeros(5, np.int32), 3, np.zeros((3, 4), np.int32), np.zeros((3, 4), np.float16)))
