Split: dev, 50 conversations (0 unclear left out).

| Scorer | Binary | Both worlds | Three-way | Mean log P(correct) | P(help) W=present / absent | Flips typo1 / fill1 |
|---|---|---|---|---|---|---|
| always-hinder | 54% [40%, 68%] | 0% | 54% | – | – | 0% / 0% |
| osim_mid:chat | 64% [50%, 78%] | 36% [22%, 50%] | 54% | -0.96 | 80% / 46% | 36% / 24% |
| qwen3_06_base:few | 48% [34%, 62%] | 6% [0%, 14%] | 46% | -1.01 | 94% / 94% | 18% / 36% |
| qwen3_06_base:few@v1 | 44% [30%, 56%] | 8% [2%, 16%] | 36% | -1.02 | 60% / 66% | 32% / 38% |
| qwen3_06_base:zero | 50% [36%, 64%] | 10% [2%, 18%] | 32% | -1.24 | 26% / 20% | 32% / 8% |
| qwen3_base:few | 86% [76%, 94%] | 60% [46%, 74%] | 82% | -0.78 | 98% / 40% | 16% / 40% |
| qwen3_base:few@v1 | 62% [48%, 74%] | 22% [12%, 34%] | 52% | -1.01 | 46% / 34% | 34% / 44% |
| qwen3_base:zero | 92% [84%, 98%] | 86% [76%, 94%] | 92% | -0.71 | 92% / 6% | 16% / 32% |
| qwen3_inst:chat | 52% [38%, 66%] | 0% [0%, 0%] | 24% | -7.55 | 0% / 6% | 6% / 2% |
| qwen3_inst:judged | 100% [100%, 100%] | 98% [94%, 100%] | 86% | -0.54 | 100% / 2% | 0% / 0% |
| qwen3_inst:judged-hint | 100% [100%, 100%] | 100% [100%, 100%] | 88% | -0.23 | 100% / 0% | 0% / 0% |
| student:R-mlp-chat-restaurant+mdkg+vh | 50% [36%, 64%] | 14% [6%, 24%] | 50% | -0.97 | 40% / 28% | 30% / 18% |

- **P-G1** (the 8B teacher (few-shot) scores < 50% on both worlds correct): 0.600, does not hold.
- **P-G2** (judged qwen3_inst with the hint beats it without by >= 10 points binary): 0.000, does not hold.
- **P-G3** (student:R-mlp-chat-restaurant+mdkg+vh scores within 10 points of 50% binary): 0.500, holds.
