import torch

from knee_mri.models.attention_pool import AttentionPool


def test_pool_list_matches_manual_softmax():
    torch.manual_seed(0)
    pool = AttentionPool(dim=8)
    h = torch.randn(5, 8)
    out = pool.pool_list(h)

    scores = (h @ pool.query) / (8 ** 0.5)
    expected = (torch.softmax(scores, dim=-1).unsqueeze(-1) * h).sum(dim=0)
    assert torch.allclose(out, expected, atol=1e-6)


def test_mask_excludes_positions_entirely():
    torch.manual_seed(0)
    pool = AttentionPool(dim=4)
    h = torch.randn(4, 4)
    mask = torch.tensor([True, True, False, False])

    out_masked = pool(h, mask=mask)
    out_first_two = pool(h[:2])
    assert torch.allclose(out_masked, out_first_two, atol=1e-6)


def test_single_element_pool_is_identity():
    pool = AttentionPool(dim=4)
    h = torch.randn(1, 4)
    out = pool.pool_list(h)
    assert torch.allclose(out, h[0], atol=1e-6)
