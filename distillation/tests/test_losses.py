import pytest
import torch
import torch.nn.functional as F

from kd_lab.losses import combined_loss, dense_kd_loss, sparse_topk_kd_loss, token_cross_entropy

torch.manual_seed(0)
N, V = 6, 50


def _logits(scale=3.0):
    return torch.randn(N, V) * scale


def _topk(teacher_logits, k):
    lp = F.log_softmax(teacher_logits, dim=-1)
    vals, ids = lp.topk(k, dim=-1)
    return ids, vals


@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("T", [1.0, 2.0, 4.0])
def test_dense_kl_nonnegative_and_zero_when_equal(direction, T):
    s, t = _logits(), _logits()
    assert dense_kd_loss(s, t, T, direction) >= 0
    assert dense_kd_loss(t.clone(), t, T, direction).abs() < 1e-5


def test_dense_forward_matches_torch_kl_div():
    s, t, T = _logits(), _logits(), 2.0
    ref = F.kl_div(F.log_softmax(s / T, -1), F.log_softmax(t / T, -1), log_target=True, reduction="batchmean") * T * T
    assert torch.allclose(dense_kd_loss(s, t, T, "forward"), ref, atol=1e-5)


def test_dense_rejects_mismatched_vocab():
    with pytest.raises(ValueError, match="truncate"):
        dense_kd_loss(torch.randn(N, V), torch.randn(N, V + 8))


@pytest.mark.parametrize("variant", ["renorm", "rest"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_sparse_with_full_k_equals_dense(variant, direction):
    s, t = _logits(), _logits()
    ids, vals = _topk(t, V)
    sparse = sparse_topk_kd_loss(s, ids, vals, 1.0, direction, variant)
    dense = dense_kd_loss(s, t, 1.0, direction)
    assert torch.allclose(sparse, dense, atol=1e-4), (sparse, dense)


@pytest.mark.parametrize("T", [1.0, 3.0])
def test_sparse_renorm_full_k_equals_dense_at_temperature(T):
    # renorm reconstructs softmax(z/T) exactly from temperature-1 log-probs
    s, t = _logits(), _logits()
    ids, vals = _topk(t, V)
    assert torch.allclose(sparse_topk_kd_loss(s, ids, vals, T), dense_kd_loss(s, t, T), atol=1e-4)


@pytest.mark.parametrize("variant", ["renorm", "rest"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_sparse_nonnegative_and_zero_when_student_matches(variant, direction):
    s, t = _logits(), _logits()
    ids, vals = _topk(t, 8)
    assert sparse_topk_kd_loss(s, ids, vals, 1.0, direction, variant) >= 0
    # a student identical to the teacher has zero loss for "rest" (exact coarsening);
    # for "renorm" we need a student whose mass is all on the top-k with the renormalised shape
    if variant == "rest":
        assert sparse_topk_kd_loss(t.clone(), ids, vals, 1.0, direction, variant).abs() < 1e-4
    else:
        student = torch.full((N, V), -1e4)
        student.scatter_(1, ids, vals)
        assert sparse_topk_kd_loss(student, ids, vals, 1.0, direction, variant).abs() < 1e-4


def test_rest_variant_rejects_temperature():
    s, t = _logits(), _logits()
    ids, vals = _topk(t, 8)
    with pytest.raises(ValueError, match="temperature 1"):
        sparse_topk_kd_loss(s, ids, vals, 2.0, variant="rest")


def test_sparse_rejects_ids_outside_student_vocab():
    ids = torch.full((N, 4), V + 3)
    with pytest.raises(ValueError, match="vocab"):
        sparse_topk_kd_loss(torch.randn(N, V), ids, torch.randn(N, 4))


@pytest.mark.parametrize("sparse", [False, True])
def test_gradients_flow_only_to_student(sparse):
    s = _logits().requires_grad_(True)
    t = _logits().requires_grad_(True)
    if sparse:
        ids, vals = _topk(t, 10)  # vals carries t's graph; the loss must detach it
        loss = sparse_topk_kd_loss(s, ids, vals, 2.0)
    else:
        loss = dense_kd_loss(s, t, 2.0)
    loss.backward()
    assert s.grad is not None and s.grad.abs().sum() > 0
    assert t.grad is None


def test_t_squared_scaling_keeps_gradient_magnitude_stable():
    # For large T the softened-KL gradient shrinks like 1/T^2; the T^2 factor cancels that.
    s0 = torch.randn(N, V)
    s0 = s0 - s0.mean(-1, keepdim=True)
    t = torch.randn(N, V)
    t = t - t.mean(-1, keepdim=True)

    def grad_norm(T, scaled=True):
        s = s0.clone().requires_grad_(True)
        loss = dense_kd_loss(s, t, T)
        if not scaled:
            loss = loss / (T * T)
        loss.backward()
        return s.grad.norm().item()

    scaled_ratio = grad_norm(10.0) / grad_norm(20.0)
    unscaled_ratio = grad_norm(10.0, scaled=False) / grad_norm(20.0, scaled=False)
    assert abs(scaled_ratio - 1.0) < 0.05, scaled_ratio
    assert abs(unscaled_ratio - 4.0) < 0.2, unscaled_ratio


def test_mask_ignores_positions():
    s, t = _logits(), _logits()
    mask = torch.tensor([True, True, True, False, False, False])
    garbage = s.clone()
    garbage[3:] = 1e3 * torch.randn(3, V)  # wildly different, but masked out
    assert torch.allclose(dense_kd_loss(s, t, 1.0, mask=mask), dense_kd_loss(garbage, t, 1.0, mask=mask))
    ids, vals = _topk(t, 5)
    assert torch.allclose(
        sparse_topk_kd_loss(s, ids, vals, mask=mask), sparse_topk_kd_loss(garbage, ids, vals, mask=mask)
    )


def test_combined_loss_interpolates():
    ce, kd = torch.tensor(2.0), torch.tensor(4.0)
    assert combined_loss(ce, kd, 1.0) == 2.0
    assert combined_loss(ce, kd, 0.0) == 4.0
    assert combined_loss(ce, kd, 0.25) == 0.25 * 2 + 0.75 * 4
    with pytest.raises(ValueError):
        combined_loss(ce, kd, 1.5)


def test_token_cross_entropy_matches_torch():
    s = _logits()
    y = torch.randint(0, V, (N,))
    assert torch.allclose(token_cross_entropy(s, y), F.cross_entropy(s, y))
