# O2 matcher: zero-shot plus a trained correction

## Why

On the real features the trained fusion matcher loses to zero-shot cosine. With 60 epochs, the out-of-fold R@1 for NLLB+CLIP was 0.076 against 0.188 (en) and 0.039 against 0.085 (Derja). The fusion model passes text and frames through freshly initialised layers, which throws away CLIP's text-image alignment, and 198 clips are too few to learn it again. The project needs a trained deep model in matching, so the goal is a trained matcher that beats zero-shot.

## Goals

- **Goal:** a trained matcher whose cross-validated R@1 is above zero-shot in every language.
- **Non-goal:** fine-tuning CLIP or the text encoders.
- **Non-goal:** changing detection, the features or the act windows.
- **Anti-goal:** a model that does worse than zero-shot without the notebook showing it. If every `alpha` loses to zero-shot in cross-validation, a trained matcher is still used (the project needs one), and the table shows the gap.

## Approaches

- **A, zero-shot plus a trained correction:** picked by the user. It keeps CLIP's alignment, starts as exactly zero-shot, and trains around 0.3M weights.
- **B, zero-shot shortlist plus a trained reranker:** more code, and it can't recover a clip that falls outside the shortlist.
- **C, fine-tune the CLIP text encoder:** dropped. It is slow, needs the full text model on Kaggle, and 198 clips would overfit it.

## Design

`FusionScorer` keeps its interface: `forward(text, acts, pad) -> (Q, A) logits`. The callers (`fit_matcher`, QVH pretraining, `score`, `search`) and the losses (contrastive plus the near-miss margin) don't change.

Inside `FusionScorer`:

- **Text adapter:**
  - `t' = normalize(t + alpha * MLP(t))`.
  - The MLP's last layer starts at zero, so `t' = t` before any training.
- **Attention pooling over the act's steps:**
  - weights = `softmax(q(t) · k(frames))`, masked by `pad`;
  - `q` starts at zero, so the weights start uniform and the pooled vector is the mean, as in zero-shot;
  - the attended vector is then normalised.
- **Score:**
  - `scale * cos(t', pooled)`;
  - `scale` is a learned temperature that starts at 10;
  - the scale is needed for the contrastive loss and doesn't change the ranking.
- **`alpha` (correction strength) at inference:**
  - chosen by cross-validation from {0.25, 0.5, 1.0};
  - 0, plain zero-shot, stays reported as the reference;
  - `alpha` also scales the learned attention: weights = `softmax(alpha * q·k)`, so a smaller `alpha` sits closer to zero-shot pooling.
- The notebook reports the cross-validation R@1 for each `alpha`, next to zero-shot, and saves the chosen value in `matching_choices.json`.

## Tests

- **At start, before training:** scores rank clips exactly as `zero_shot_scores` does.
- **Kept from now:** padding invariance and independence between pairs.
- **On the synthetic data:** the matcher still learns.
- **Size:** under 1M parameters.

## Left to the builder

- Hidden sizes and the dropout.
- Whether `scale` is clamped.
- How `alpha` reaches `score()` and `search()`: a model attribute set after cross-validation.
