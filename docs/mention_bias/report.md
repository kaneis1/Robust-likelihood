# Why “I don't want Thai food” still favors the Thai goal

**Token-level mention bias · MultiWOZ · Qwen3-8B-Base · 28 December 2026**

The model assigned **15.8 times as much likelihood** to “I don't want Thai food.” under the Thai goal as under the Italian goal. The difference came almost entirely from one prediction. After reading “I don't want”, the model gave the next token ` Thai` a probability of **0.383%** under the Thai goal and **0.020%** under the Italian goal. That one token added **+2.952 nats**. The other six tokens together contributed **−0.190 nats**.

Negation mattered. It cut the contribution of ` Thai` from +7.635 to +2.952 nats, but the sign stayed positive. This explains how the likelihood estimator can favor the very cuisine the speaker rejects.

## Three requested sentences

Positive values favor the Thai goal. Negative values favor the Italian goal. Each row splits the log likelihood ratio into three consecutive parts, rounded independently.

| Sentence | Through `want` | Cuisine name | ` food.` | Total (nats) | Favored goal |
|---|---:|---:|---:|---:|---|
| I want Thai food. | +0.155 | +7.635 | +0.282 | **+8.071** | Thai |
| I don't want Thai food. | +0.040 | +2.952 | −0.230 | **+2.762** | Thai |
| I want Italian food. | +0.155 | −5.740 | −0.602 | **−6.187** | Italian |

![Running log likelihood ratios for three sentences. The three curves separate at the cuisine name. Below, the Thai token contributes +2.952 nats in the negated sentence.](mention_bias.png)

### Where negation changes the prediction

Before the cuisine appears, “I don't want” gives little reason to choose one cuisine over the other. The prefix sums to +0.040 nats. Its small value alone cannot tell us how much the model responds to negation, because the preceding words also condition every later prediction.

We can measure that response by comparing the two Thai sentences at matching positions. Adding `don't` reduced the total by **5.309 nats**. Of that reduction, **4.683 nats (88.2%)** occurred at ` Thai` itself. The remainder came from the prefix (0.115) and the ending (0.512). The strongest evidence of sensitivity to negation and the largest remaining bias both occur at the cuisine name.

A separate control reversed the rejected cuisine. **“I don't want Italian food.”** scored **−0.505 nats**, favoring Italian. The ` Italian` contribution shrank from −5.740 to −0.548 nats. The direction of the error repeated, with a smaller magnitude.

## Reading the token scores

The goals use the project's [restaurant wording](../../src/robust_likelihood/multiwoz/hypotheses.py). Only the cuisine changes.

| Goal | Text supplied to the model |
|---|---|
| Thai | The user wants to find a restaurant serving thai food. |
| Italian | The user wants to find a restaurant serving italian food. |

For each token, both predictions use the same preceding user text. The two log probability columns use natural logarithms. Subtracting the Italian column from the Thai column gives the token contribution $d_t$. Adding these contributions through the current row gives the running total.

$$
d_t = \log P(u_t \mid u_{<t}, h_{\mathrm{Thai}}) - \log P(u_t \mid u_{<t}, h_{\mathrm{Italian}}),
\qquad D = \sum_t d_t = \log \frac{P(u \mid h_{\mathrm{Thai}})}{P(u \mid h_{\mathrm{Italian}})}.
$$

For example, the ` Thai` row in the negated sentence gives $-5.56446 - (-8.51625) = +2.95179$ at five decimal places. The ratio for the entire sentence is $e^{2.7622} \approx 15.8$. This is a ratio of message likelihoods under two goals. Inferring a user's goal would also require prior probabilities and a set of alternative goals.

In the tables, `␠` marks a leading space. The tokenizer splits `don't` into `␠don` and `'t`. The [CSV](tokens.csv) preserves the actual spaces and full precision.

### I want Thai food.

| t | Token | log P under Thai | log P under Italian | $d_t$ | Running total |
|---:|---|---:|---:|---:|---:|
| 1 | `␠I` | -0.9664 | -0.9152 | -0.0512 | -0.0512 |
| 2 | `␠want` | -2.5700 | -2.7759 | +0.2060 | +0.1548 |
| 3 | `␠Thai` | -4.0681 | -11.7029 | +7.6348 | +7.7896 |
| 4 | `␠food` | -0.1229 | -0.2103 | +0.0874 | +7.8770 |
| 5 | `.` | -1.6253 | -1.8197 | +0.1944 | +8.0714 |

### I don't want Thai food.

| t | Token | log P under Thai | log P under Italian | $d_t$ | Running total |
|---:|---|---:|---:|---:|---:|
| 1 | `␠I` | -0.9664 | -0.9152 | -0.0512 | -0.0512 |
| 2 | `␠don` | -5.3200 | -5.2759 | -0.0440 | -0.0952 |
| 3 | `'t` | -0.0121 | -0.0143 | +0.0021 | -0.0931 |
| 4 | `␠want` | -2.2520 | -2.3851 | +0.1332 | +0.0401 |
| 5 | `␠Thai` | -5.5645 | -8.5162 | +2.9518 | +2.9919 |
| 6 | `␠food` | -0.2694 | -0.6094 | +0.3400 | +3.3319 |
| 7 | `.` | -1.5743 | -1.0046 | -0.5697 | +2.7622 |

### I want Italian food.

| t | Token | log P under Thai | log P under Italian | $d_t$ | Running total |
|---:|---|---:|---:|---:|---:|
| 1 | `␠I` | -0.9664 | -0.9152 | -0.0512 | -0.0512 |
| 2 | `␠want` | -2.5700 | -2.7759 | +0.2060 | +0.1548 |
| 3 | `␠Italian` | -9.0681 | -3.3279 | -5.7402 | -5.5854 |
| 4 | `␠food` | -0.3292 | -0.1469 | -0.1823 | -5.7677 |
| 5 | `.` | -2.0623 | -1.6429 | -0.4195 | -6.1872 |

### Additional control · I don't want Italian food.

| t | Token | log P under Thai | log P under Italian | $d_t$ | Running total |
|---:|---|---:|---:|---:|---:|
| 1 | `␠I` | -0.9664 | -0.9152 | -0.0512 | -0.0512 |
| 2 | `␠don` | -5.3200 | -5.2759 | -0.0440 | -0.0952 |
| 3 | `'t` | -0.0121 | -0.0143 | +0.0021 | -0.0931 |
| 4 | `␠want` | -2.2520 | -2.3851 | +0.1332 | +0.0401 |
| 5 | `␠Italian` | -5.5645 | -5.0162 | -0.5482 | -0.5081 |
| 6 | `␠food` | -0.9551 | -0.4041 | -0.5510 | -1.0591 |
| 7 | `.` | -0.9744 | -1.5281 | +0.5538 | -0.5054 |

## Does the December scoring convention matter?

The tables end with the literal period in the requested sentences. The December simulator's [format F](../../src/robust_likelihood/multiwoz/sim.py) also adds a newline. Qwen tokenizes the period and newline together. We scored both endings from the same next-token distribution after ` food`, using token 13 for `.` and token 624 for `.\n`. The model sees the same leading space after `Message:` in both versions.

| Sentence | Literal period | Format F with newline |
|---|---:|---:|
| I want Thai food. | +8.071 | +7.571 |
| I don't want Thai food. | +2.762 | +4.262 |
| I want Italian food. | −6.187 | −6.062 |
| I don't want Italian food. (control) | −0.505 | −2.255 |

The ending changes the magnitude. For the negated Thai sentence, the last token switches from −0.570 to +0.930 nats. **All four preferences survive the change.** The running score before punctuation is already +3.332 nats for the negated Thai sentence.

## Scope and reproducibility

This comparison isolates one cuisine pair under one prompt. Rejecting Thai does not imply a preference for Italian. The failure here is that the estimator assigns greater likelihood to an explicit rejection under the rejected goal. The decomposition identifies where that evidence enters the score. It cannot distinguish copying, learned mention frequencies and other internal mechanisms. The eight fixed examples include an Italian goal and no Thai goal, which may affect the asymmetry.

The [December Part B study](../week_dec15_plan.md) measured changes from an original utterance across multiple alternatives. This smaller diagnostic compares two goals directly. A follow-up could repeat the paired affirmations and rejections across cuisine pairs while rotating the examples, then measure how often the contribution at the cuisine name changes sign.

- The [scoring code](../../src/robust_likelihood/multiwoz/mention_bias.py) uses the checkpoint pinned in [simulator.json](../../configs/simulator.json), [eight examples](../../data/multiwoz/derived/fewshot_examples.json), and the exact input sentences. The run used an NVIDIA H100 NVL, bfloat16 weights and float32 log softmax. No replies were sampled.
- The code checked prompt boundaries and matched the reply token IDs under both goals. A second forward pass through [the original scorer](../../src/robust_likelihood/lmcore.py) reproduced all eight format F surprisals to within **0.000002 nats**. The [run record](run.json) includes the checkpoint revision, prompt hashes, token IDs and alternate endings.
- [Verification tests](../../tests/test_mention_bias.py) check token alignment, the subtraction order, cumulative sums, prompt hashes and both endings.

From the repository root, with the project's `lm`, `figures` and `dev` extras installed, run the following commands. The first writes a fresh run to a separate folder. The second checks the published data. The third redraws the figure from the published CSV.

```bash
python -m robust_likelihood.multiwoz.mention_bias --device cuda:0 --output results/mention_bias
python -m pytest -q tests/test_mention_bias.py
python docs/mention_bias/plot.py
```
