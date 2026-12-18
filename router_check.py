"""Post-hoc validation-only check of class weighting, holding training labels fixed."""
import torch
from transformers import T5ForConditionalGeneration

from evaluate import EVAL_BATCH, fit_classifier, measure
from train import CKPT, RESULTS, System, load, minibatches, setup, write_json


if __name__ == "__main__":
    setup()
    splits = load(RESULTS / "splits.json")
    system = System()
    system.init_models("rag_lm", "lsr_query")
    system.closed = T5ForConditionalGeneration.from_pretrained(CKPT / "closed_lm").cuda().eval()
    labels = load(RESULTS / "router_labels.json")
    rows = splits["router_train"]
    assert [r["id"] for r in rows] == [r["id"] for r in labels]
    with torch.no_grad():
        x = torch.cat([system.embedding([r["question"] for r in batch])
                       for batch in minibatches(rows, EVAL_BATCH)])
    y = torch.tensor([r["label"] for r in labels], device="cuda")
    state = torch.get_rng_state()
    (_, _, original), _ = fit_classifier(x, y)
    _, _, saved = torch.load(CKPT / "router.pt", weights_only=True)
    for key, weights in original.state_dict().items():
        torch.testing.assert_close(weights, saved[key])
    torch.set_rng_state(state)
    router, losses = fit_classifier(x, y, exponent=0)
    result = measure(system, splits["dev"], "adaptive", router)
    write_json(RESULTS / "dev_unweighted.json", {**result, "losses": losses})
