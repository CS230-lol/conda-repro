# CONDA results: RNN-NLU and Joint BERT

Scores come from `repo/rnn-nlu/eval.log` and `repo/JointBERT/eval.log`, computed with `scripts/conda_eval.py`. The test set is 8,974 utterances from `CONDA_valid.csv`, because the official test labels aren't public (see `REPRO.md`). Each model was run once, with a single seed.

## Context

- 74% of test utterances have intent O (non-toxic). A model that always predicts O already gets UCA 0.739.
- Pronoun (P) and game slang (S) tokens make up 68% of all non-O slot tokens.

## Results

| Metric | What it measures | Test support | RNN-NLU | Joint BERT |
|---|---|---|---|---|
| UCA | Intent accuracy (always-O gets 0.739) | 8,974 utterances | 0.902 | 0.924 |
| U-F1(E) | Explicit toxicity | 1,183 | 0.815 | 0.876 |
| U-F1(I) | Implicit toxicity | 582 | 0.705 | 0.751 |
| U-F1(A) | Action | 580 | 0.734 | 0.804 |
| U-F1(O) | Non-toxic | 6,629 | 0.942 | 0.956 |
| T-F1 | Token micro F1 over non-O slots | 10,766 tokens | 0.961 | 0.983 |
| T-F1(T) | Toxic words | 1,469 | 0.934 | 0.970 |
| T-F1(S) | Game slang | 3,322 | 0.980 | 0.990 |
| T-F1(C) | Character names | 1,641 | 0.924 | 0.969 |
| T-F1(D) | Dota-specific terms | 398 | 0.716 | 0.895 |
| T-F1(P) | Pronouns | 3,936 | 0.992 | 0.998 |
| JSA | Intent and every token correct | 8,974 | 0.850 | 0.894 |

## How good this is

- **Token tagging is close to solved for Joint BERT.** T-F1 is 0.983, but pronouns and slang are mostly fixed vocabulary and make up two thirds of the tokens, which lifts the average. The real test is D (Dota terms): 0.895 for BERT against 0.716 for RNN-NLU, which struggles with that rarer, open-ended vocabulary.
- **Utterance intent is the weak part.** UCA looks high, but only about 0.16–0.18 of it is above the always-O baseline. The classes that matter for toxicity detection are much lower:
  - Explicit toxicity is decent (0.88 for BERT).
  - Implicit toxicity is the hardest class for both models (0.75 for BERT, 0.71 for RNN-NLU). Roughly 1 in 4 implicit-toxic utterances is missed or a false alarm.
- **Getting a whole utterance right:** Joint BERT gets the intent and every token label correct on 89% of utterances, RNN-NLU on 85%.
- **Overall:** Joint BERT is better on every metric. Both models are strong at spotting toxic and game-specific words, but neither is reliable yet at deciding whether a whole utterance is implicitly toxic. That class is where the remaining headroom is.

## Caveats

- Each model was run once, with a single seed. For stable numbers, average over 3 seeds.
- The JointBERT eval log warns `1 predictions shorter than gold (truncated?)`. One utterance was cut short at `max_seq_len 128`, and its missing tokens are counted as wrong. The effect on the scores is negligible.
