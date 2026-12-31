import pytest

from robust_likelihood.multiwoz import verbalized as v
from robust_likelihood.storage import repo_root


@pytest.fixture(scope="module")
def restaurant():
    return v.freeze(repo_root())


def test_frozen_groups(restaurant):
    manifest, data, groups = restaurant
    assert manifest["counts"] == v.EXPECTED
    assert manifest["pilot_batches"] == {"item": 24, "neg": 25}
    assert manifest["ordered_rows_sha256"] == "0c21526ec5ad09a9fa608a832edbd2f25834a2b01b8e408a7ece47e28b83c72b"
    assert len(groups) == 507
    rows = [r for g in groups for r in g]
    first = dict(data["units"][0], original="changed")
    with pytest.raises(ValueError, match="changed original"):
        v.validate(dict(data, units=[first] + data["units"][1:]), rows, manifest["pilot"])
    with pytest.raises(ValueError, match="Duplicate comparison"):
        v.validate(data, rows + rows[:1], manifest["pilot"])


def test_frozen_questions_and_practice(restaurant):
    manifest, data, _ = restaurant
    cfg = manifest["config"]
    prompts = v.sim.load_sim_config(repo_root())["prompts"]
    h, u = "Thai food", 'I "really" don\'t want thai food.'
    body = v.numeric_body(cfg, h, u, "V")
    assert body.count("A support script") == 4
    assert body.endswith(f'first message to the assistant? "{u}" Answer with a single probability between 0 and 1 and nothing else.\nAnswer:')
    assert v.numeric_body(cfg, h, u, "E").endswith(v.verbalcheck.exact_prompt(h, u) + "\nAnswer:")
    assert v.numeric_body(cfg, h, u, "V_reverse").split("\n\n")[:-1] == body.split("\n\n")[:-1][::-1]
    prompt = v.numeric_prompt(cfg, prompts, data["fewshot"], "F", {}, None, h, u, "V")
    assert prompt.count("\nCustomer:") == 8
    assert prompt.endswith(data["fewshot"][-1]["U"] + "\n\n" + body)
