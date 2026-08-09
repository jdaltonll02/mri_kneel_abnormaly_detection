"""Shared batch<->device helper for train/eval/infer -- a study batch is a
list of dicts (see data.dataset.collate_studies), not a single tensor, so it
can't move with a plain `.to(device)` call.
"""


def move_batch_to_device(batch, device):
    return [
        {
            **item,
            "views": {k: [t.to(device) for t in v] for k, v in item["views"].items()},
        }
        for item in batch
    ]
