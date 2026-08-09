import pandas as pd
import torch

from knee_mri.losses import MultiLabelFocalLoss, compute_label_alphas


def test_compute_label_alphas_weights_rare_positives_higher():
    df = pd.DataFrame({"Fracture": [0, 0, 0, 0, 1], "ACL": [1, 0, 1, 0, 1]})
    alphas = compute_label_alphas(df, ["Fracture", "ACL"])
    # Fracture base rate 0.2 -> alpha 0.8; ACL base rate 0.6 -> alpha 0.4
    assert alphas["Fracture"] > alphas["ACL"]
    assert abs(alphas["Fracture"] - 0.8) < 1e-6
    assert abs(alphas["ACL"] - 0.4) < 1e-6


def test_sample_weights_by_source():
    labels = ["A", "B"]
    criterion = MultiLabelFocalLoss(labels, {"A": 0.5, "B": 0.5}, gamma=2.0, weak_label_weight=0.4)
    sources = [["gold", "weak"], ["missing", "uncertain"]]
    weights = criterion.sample_weights(sources)
    expected = torch.tensor([[1.0, 0.4], [0.0, 0.0]])
    assert torch.allclose(weights, expected)


def test_missing_labels_contribute_zero_loss():
    labels = ["A"]
    criterion = MultiLabelFocalLoss(labels, {"A": 0.5}, gamma=2.0, weak_label_weight=0.4)
    logits = torch.tensor([[5.0], [-5.0]])  # wildly wrong for both if scored
    targets = torch.tensor([[0.0], [0.0]])
    sources = [["missing"], ["missing"]]
    loss, per_label = criterion(logits, targets, sources)
    assert loss.item() == 0.0


def test_gold_only_loss_decreases_as_prediction_improves():
    labels = ["A"]
    criterion = MultiLabelFocalLoss(labels, {"A": 0.5}, gamma=2.0, weak_label_weight=0.4)
    targets = torch.tensor([[1.0]])
    sources = [["gold"]]
    bad_loss, _ = criterion(torch.tensor([[-5.0]]), targets, sources)
    good_loss, _ = criterion(torch.tensor([[5.0]]), targets, sources)
    assert good_loss.item() < bad_loss.item()
