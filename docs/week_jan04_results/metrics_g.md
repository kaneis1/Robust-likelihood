Split: test, 100 conversations (0 unclear left out).

| Scorer | Binary | Both worlds | Three-way | Mean log P(correct) | P(help) W=present / absent | Flips typo1 / fill1 |
|---|---|---|---|---|---|---|
| always-hinder | 54% [44%, 64%] | 0% | 54% | – | – | 0% / 0% |
| osim_mid:chat | 69% [60%, 78%] | 41% [31%, 51%] | 54% | -0.97 | 77% / 37% | 32% / 25% |
| qwen3_06_base:few | 46% [36%, 56%] | 3% [0%, 7%] | 42% | -1.03 | 97% / 96% | 16% / 22% |
| qwen3_06_base:few@v1 | 58% [49%, 67%] | 20% [12%, 29%] | 53% | -0.98 | 68% / 56% | 42% / 26% |
| qwen3_06_base:zero | 53% [43%, 63%] | 9% [4%, 15%] | 33% | -1.18 | 28% / 27% | 36% / 16% |
| qwen3_base:few | 82% [74%, 89%] | 51% [41%, 61%] | 81% | -0.74 | 99% / 49% | 22% / 52% |
| qwen3_base:few@v1 | 58% [49%, 68%] | 30% [21%, 39%] | 56% | -1.01 | 50% / 29% | 28% / 30% |
| qwen3_base:zero | 85% [78%, 92%] | 76% [67%, 84%] | 85% | -0.68 | 96% / 20% | 28% / 25% |
| qwen3_inst:chat | 49% [39%, 59%] | 0% [0%, 0%] | 18% | -9.15 | 0% / 9% | 3% / 4% |
| qwen3_inst:judged | 99% [97%, 100%] | 97% [93%, 100%] | 77% | -0.64 | 100% / 1% | 2% / 2% |
| qwen3_inst:judged-hint | 99% [97%, 100%] | 99% [97%, 100%] | 83% | -0.33 | 100% / 1% | 0% / 2% |
| student:R-mlp-chat-restaurant+mdkg+vh | 59% [49%, 69%] | 26% [18%, 35%] | 59% | -0.94 | 51% / 25% | 22% / 16% |

**Gate (qwen3_base:few):** binary 82% (bar 70%), both worlds 51% (bar 50%): **PASS**.

- **P-G1** (the 8B teacher (few-shot) scores < 50% on both worlds correct): 0.510, does not hold.
- **P-G2** (judged qwen3_inst with the hint beats it without by >= 10 points binary): 0.000, does not hold.
- **P-G3** (student:R-mlp-chat-restaurant+mdkg+vh scores within 10 points of 50% binary): 0.590, holds.
