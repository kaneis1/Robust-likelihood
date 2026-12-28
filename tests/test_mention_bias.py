import csv
import hashlib
import math

import pytest

from robust_likelihood.lmcore import surprisals
from robust_likelihood.multiwoz.mention_bias import GOALS, SENTENCES, compare, token_scores
from robust_likelihood.multiwoz.sim import fewshot_prefix, load_sim_config
from robust_likelihood.storage import read_json, repo_root


def test_mixed_lengths_next_token_index_and_alternative_ending():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class Bigram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.eye(6) * 2)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(logits=self.table[input_ids])

    model = Bigram()
    sequences = [([1, 2, 2, 4, 4], 2), ([1, 1, 3], 1)]
    logps = token_scores(model, sequences, pad_id=0, period_id=4)
    low = -math.log(math.exp(2) + 5)
    high = low + 2
    assert logps[0][0] == pytest.approx([high, low, high])
    assert logps[1][0] == pytest.approx([high, low])
    assert [logps[i][1] for i in (0, 1)] == pytest.approx([high, low])
    assert [-sum(logps[i][0]) for i in (0, 1)] == pytest.approx(surprisals(model, sequences, 2, 0))


def test_contrast_is_thai_minus_italian_and_requires_alignment():
    rows = compare("Hi.", [" Hi", "."], [-2, -1], [-3, -4])
    assert [r["d_t"] for r in rows] == [1, 3]
    assert [r["cumulative"] for r in rows] == [1, 4]
    with pytest.raises(ValueError):
        compare("Hi.", [" Hi", "."], [-2], [-3, -4])


def test_report_matches_prompt_and_both_endings():
    root = repo_root()
    folder = root / "docs" / "mention_bias"
    run = read_json(folder / "run.json")
    config = load_sim_config(root)
    examples = read_json(root / config["fewshot"]["file"])["examples"]
    assert run["revision"] == config["models"]["qwen3_base"]["revision"]
    assert run["goals"] == GOALS
    for cuisine, goal in GOALS.items():
        prompt = fewshot_prefix(config["prompts"], examples, goal)
        assert run["prefix_sha256"][cuisine] == hashlib.sha256(prompt.encode()).hexdigest()
    with (folder / "tokens.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for sentence, result in zip(SENTENCES, run["results"], strict=True):
        assert result["sentence"] == sentence
        tokens = [row for row in rows if row["sentence"] == sentence]
        assert "".join(r["token"] for r in tokens) == " " + sentence
        total = 0.0
        for i, row in enumerate(tokens, 1):
            assert int(row["t"]) == i
            d = float(row["logp_thai"]) - float(row["logp_italian"])
            assert float(row["d_t"]) == pytest.approx(d)
            total += d
            assert float(row["cumulative"]) == pytest.approx(total)
        assert total == pytest.approx(result["literal_total"])
        end = result["format_f_last"]
        for field, surprisal in zip(("logp_thai", "logp_italian"), result["format_f_surprisal"], strict=True):
            score = -sum(float(r[field]) for r in tokens[:-1]) - end[field]
            assert score == pytest.approx(surprisal, abs=1e-4)
