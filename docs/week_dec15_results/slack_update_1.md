Hi Xuan, update on your 30 Nov points (bins, outliers, the null, negations):
- Bins: it's not too many bins, it's the width. Our 6 bins are near the worst: a paraphrase changes the top goal 24% of the time vs 5% with the raw score. Much finer bins behave like the raw score; fewer bins flip less but lose accuracy.
- Student outliers: the 50 worst pairs are mostly ones where 8B's score is extreme (32% vs 3% overall) or the message is long (70% vs 26%). In half of them, two other user models agree with the student more than with 8B.
- The chat null ("the user is just chatting") almost matches broad: it removes 91% of the message-only variation (broad: 91%). A typo moves a score into another bin 16% of the time (broad 10%, no reference 70%).
- Negations are a problem already in 8B: "I don't want thai food" still makes "wants thai" more likely. 8B gets area and food negations right 4% and 0% of the time, price 99%. The students are worse (8-22% vs 8B's 32%). Affirmations are fine everywhere.
- Next: retraining the student with typo/paraphrase augmentation instead of centering (11 runs), then CLIPS as two more domains.
