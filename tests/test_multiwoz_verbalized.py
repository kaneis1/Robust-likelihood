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


@pytest.mark.parametrize("line,value,error", [
    ("0", 0, None), (" 100% ", 1, None), ("1 / 4", .25, None), ("2e-6", 2e-6, None),
    ("1e-999", None, "underflow"), ("", None, "empty"), ("3/0", None, "out_of_range"),
    ("1.2", None, "out_of_range"), ("-0.1", None, "out_of_range"), ("0.1 or .5", None, "ambiguous"),
    ("Answer: 0.5", None, "ambiguous"), ("1e-14", 1e-14, None)])
def test_parser(line, value, error):
    row = v.parse_answer(line, "end")
    assert (row["p"], row["error"]) == (value, error)
    assert row["floored"] == (value is not None and value < 1e-12)
    if line.startswith("Answer"):
        assert row["permissive"] == .5
    assert v.parse_answer(line, "limit")["error"] == "truncated"


class Tokens:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, **kwargs):
        return "".join({2: ".\n", 3: "<|im_end|>"}.get(i, chr(i)) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "".join(m["content"] + "<|im_end|>" for m in messages) + "assistant\n"

    def convert_tokens_to_ids(self, token):
        return 3


def test_ten_cards_and_diagnostic():
    result = v.check_oracle()
    assert [x["posterior"] for x in result["pairs"]] == pytest.approx([.75, 1/3, .25, .5])
    assert [x["true_ratio"] for x in result["pairs"]] == [3, .5, 1/3, 1]
    assert len(v.fixtures()[0]) == 8
    assert v.decode_answer(Tokens(), [49, 2, 52, 0], 1, 0, 1e-12)["tail"] == "4"


def test_generation_left_pad_slice_and_stops():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class Fake(torch.nn.Module):
        def generate(self, input_ids, attention_mask, generation_config, stopping_criteria):
            assert input_ids.tolist() == [[0, 4], [5, 6]]
            assert attention_mask.tolist() == [[0, 1], [1, 1]]
            assert not generation_config.do_sample and generation_config.repetition_penalty == 1
            extra = torch.tensor([[49, 2, 0], [48, 1, 0]])
            assert stopping_criteria(extra[:, :2], None).tolist() == [True, False]
            return torch.cat((input_ids, extra), dim=1)

    model = Fake()
    model.weight = torch.nn.Parameter(torch.ones(1))
    rows = v.generate(model, Tokens(), [[4], [5, 6]], 1, 0, {"floor": 1e-12, "max_new_tokens": 48})
    assert [(r["p"], r["stop"]) for r in rows] == [(1, "newline"), (0, "end")]


def test_shifted_token_trace_and_endings(restaurant):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class Fake(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            assert not self.training and not torch.is_grad_enabled()
            assert torch.equal(attention_mask, (input_ids != 0).long())
            # Each position assigns high probability to the next token, including the ending.
            targets = input_ids.roll(-1, dims=1)
            logits = torch.zeros((*input_ids.shape, 256))
            return SimpleNamespace(logits=logits.scatter_(2, targets[:, :, None], 5.))

    model = Fake()
    model.weight = torch.nn.Parameter(torch.ones(1))
    manifest, data, _ = restaurant
    group = v.fixtures()[0][:4][::-1]
    for name, method, ending in [(v.BASE, "T", "\n"), (v.INST, "T", "<|im_end|>"), (v.BASE, "T_period", "")]:
        scorer = v.Scorer(model, Tokens(), manifest, name, v.sim.load_sim_config(repo_root())["prompts"], data["fewshot"])
        rows = scorer.score(group, method, scorer.render(group, method))
        for row, obs in zip(rows, group):
            text = "".join(t["text"] for t in row["trace"])
            assert text == (" " if name == v.BASE else "") + obs["U"] + ending
            assert row["S"] == pytest.approx(row["tokens"] * v.math.log(1 + 255 * v.math.exp(-5)))
            assert row["trace"][-1]["cumulative_S"] == pytest.approx(row["S"])


def test_atomic_resume_and_damaged_cache(tmp_path, restaurant, monkeypatch):
    manifest, data, groups = restaurant
    from types import SimpleNamespace

    scorer = v.Scorer(SimpleNamespace(eval=lambda: None), Tokens(), manifest, v.BASE,
                      v.sim.load_sim_config(repo_root())["prompts"], data["fewshot"])
    calls = []

    def fake(group, method, prompts):
        calls.append(group[0]["group_id"])
        return [v.parse_answer("0.5", "end") for r in group]

    monkeypatch.setattr(scorer, "score", fake)
    pilot = tmp_path / "pilot"
    full = tmp_path / "full"
    v.run_cell(pilot, scorer, "V", groups[:1], "a", resume=False)
    calls.clear()
    v.run_cell(full, scorer, "V", groups[:2], "a", resume=True, reuse=pilot / "batches/V")
    assert calls == [g[0]["group_id"] for g in groups[:2]]  # fixed repeat and new batch
    cell = v.inspect_cell(full, v.BASE, "V", groups[:2], manifest, "a")
    assert cell["timing"]["item"]["pilot_reused"] == 1
    assert cell["constant_groups"] == 2 and not cell["all_zero_groups"]
    with pytest.raises(ValueError, match="Stale"):
        v.run_cell(full, scorer, "V", groups[:2], "b", resume=True)
    scorer.prompts = dict(scorer.prompts, F_header="different")
    with pytest.raises(ValueError, match="Stale"):
        v.run_cell(full, scorer, "V", groups[:2], "a", resume=True)
    rows = v.read_jsonl(full / "V.jsonl")
    v.write_jsonl(full / "V.jsonl", rows[::-1])
    with pytest.raises(ValueError, match="checksum"):
        v.inspect_cell(full, v.BASE, "V", groups[:2], manifest, "a")


def test_budget_preserves_groups_and_control_counts(restaurant):
    manifest = restaurant[0]
    timing = {k: {"seconds_per_group": 1} for k in ("item", "neg")}
    cells = {m: {"timing": timing} for m in ("T", "V", "E")}
    result = v.budget(manifest, v.INST, cells, 10)
    assert result["gpu_hours"] == pytest.approx(1.2 * (10 + 3 * 507) / 3600)
