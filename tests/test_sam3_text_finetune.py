"""Unit tests of the torch-free parts of scripts/sam3_text_finetune.py (targets, counts, schedule, budget, checks)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import sam3_text_finetune as st


def test_targets_np_components_and_boxes():
    gt = np.zeros((40, 80), np.uint8)
    gt[10:20, 5:15] = 1            # 100 px, kept
    gt[30:32, 60:70] = 1           # 20 px, below 50: dropped
    masks, boxes = st.targets_np(gt)
    assert masks.shape == (1, 40, 80) and masks.dtype == bool
    assert masks[0].sum() == 100
    cx, cy, w, h = boxes[0]
    assert math.isclose(w, 10 / 80) and math.isclose(h, 10 / 40)
    assert math.isclose(cx, 10 / 80) and math.isclose(cy, 15 / 40)


def test_targets_np_empty():
    masks, boxes = st.targets_np(np.zeros((8, 8), np.uint8))
    assert masks.shape == (0, 8, 8) and boxes.shape == (0, 4)


def test_counts_match_protocol_threshold_rule():
    gt = np.zeros((4, 4), np.uint8)
    gt[0, :2] = 1
    prob = np.zeros((4, 4), np.float32)
    prob[0, 0], prob[0, 1], prob[1, 1] = 0.9, 0.5, 0.5
    acc = st.new_counts()
    st.add_counts(acc, st.to_u8(prob), gt)
    assert tuple(acc[0.5]) == (2, 1, 0)          # p >= round(0.5 * 255) keeps 0.5
    assert tuple(acc[0.55]) == (1, 0, 1)
    s = st.summarize(acc)
    assert math.isclose(s["f1_at_0.5"], 0.8)
    assert s["f1"] >= s["f1_at_0.5"]


def test_flip_variants():
    a = np.arange(6).reshape(2, 3)
    assert (st.flip(a, "none") == a).all()
    assert (st.flip(a, "h") == a[:, ::-1]).all()
    assert (st.flip(a, "hv") == a[::-1, ::-1]).all()


def test_inv_sqrt_lr_matches_meta_scheduler():
    class Meta:                                   # sam3/train/optim/schedulers.py @ 31cb7e6, verbatim logic
        def __init__(self, base_lr, warmup_steps, cooldown_steps, timescale):
            self.base_lr, self.warmup_steps, self.cooldown_steps, self.timescale = base_lr, warmup_steps, cooldown_steps, timescale

        def __call__(self, step, where):
            lr = self.base_lr
            total_steps = step / where if where > 0 else 1
            shift = self.timescale - self.warmup_steps
            if self.warmup_steps < step:
                lr = lr / math.sqrt((step + shift) / self.timescale)
            if self.warmup_steps:
                lr = lr * min(1.0, step / self.warmup_steps)
            if self.cooldown_steps:
                lr = lr * min(1.0, (total_steps - step) / self.cooldown_steps)
            return lr

    m = Meta(8e-5, 20, 20, 20)
    total = 1000
    for step in (1, 10, 20, 21, 100, 500, 985, 999):
        assert math.isclose(st.inv_sqrt_lr(step, total, 8e-5, 20, 20, 20), m(step, step / total), rel_tol=1e-12)


def test_budget_epochs():
    # 1896 crops at 1 s + 348 val at 0.5 s = 2070 s per epoch; 5 h -> 8 epochs
    assert st.budget_epochs(5, 1896, 1.0, 348, 0.5) == 8
    assert st.budget_epochs(0.1, 1896, 1.0, 348, 0.5) == 1
    assert st.budget_epochs(100, 1896, 0.1, 348, 0.1) == 20


def test_check_weights():
    good = {k: {} for k in st.TRAINED}
    good["config"] = {"recipe": st.RECIPE}
    st.check_weights(good)
    with pytest.raises(ValueError):
        st.check_weights({"transformer": {}, "config": {"recipe": st.RECIPE}})
    bad = dict(good, config={"recipe": "sam3_box"})
    with pytest.raises(ValueError):
        st.check_weights(bad)


def test_focal_gamma0_matches_meta_formula_and_stays_finite():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    x = torch.tensor([[30.0], [5.0], [-3.0]], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([[1.0], [1.0], [0.0]])
    v = st.focal_gamma0(x, y, num_boxes=3, alpha=0.5)
    # Meta's non-Triton formula with gamma = 0
    p = x.detach().sigmoid()
    ce = F.binary_cross_entropy_with_logits(x.detach(), y, reduction="none")
    p_t = p * y + (1 - p) * (1 - y)
    ref = ((0.5 * y + 0.5 * (1 - y)) * ce * (1 - p_t) ** 0).mean(1).sum() / 3
    assert math.isclose(float(v), float(ref), rel_tol=1e-6)
    v.backward()
    assert torch.isfinite(x.grad).all()
    # the Triton backward formula at the saturated logit is inf * 0
    sig = torch.sigmoid(torch.tensor(30.0))
    tmp = (1 - sig) ** (0.0 - 1)
    assert sig == 1.0 and math.isnan(float(tmp * (1 - sig)))
