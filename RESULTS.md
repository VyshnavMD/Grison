# What changed during instruction tuning?

The base model often continued a prompt until the length limit. The V3B instruction-tuned checkpoint stopped on all 30 greedy replies in a small development suite. It still gave incorrect answers, including a two-day estimate for Earth's orbital period.

| Development measure | EXP-029 RUN1 | SFT V3B, step 1,200 |
|---|---:|---:|
| Greedy replies ending in EOS | 1/30 | 30/30 |
| Mean greedy 4-gram repetition | 0.7795 | 0.2168 |
| Mean reply length in tokens | 95.2 | 33.6 |

Source: training summary for GRISON-50M-SFT-V3B. The same checkpoint had 27/30 EOS stops and 0.0449 mean repetition under sampling. These probes include familiar prompts and multi-turn replies. They measure behavior on this suite and do not establish broad accuracy or safety.

## Replay experiment

Both arms used one epoch with a peak learning rate of 0.000015 and included chat-formatted grounded QA. Arm B replaced approximately 15% of supervised tokens with prose and raw QA replay. The following are recorded experiment results. The full evaluation packs are outside this release.

| Measure | Parent | V3A | V3B best |
|---|---:|---:|---:|
| Validation bits per byte, document reset | 0.91860 | 0.97607 | 0.95458 |
| Raw strict pairs out of 116 | 66 | 30 | 66 |
| Chat strict pairs out of 116 | 0 | 70 | 65 |

Each pair requires correct answers to both versions of a synthetic question with changed facts. Arm B retained more raw-format performance. Arm A scored five more chat pairs. Equal raw totals do not imply identical answers. One seed and differences in training composition limit causal conclusions.

## Checkpoint identifiers

- Base SHA-256 `4a26709f7d926728451b1e6bd8450b50d0ae56c08ffec9ef82279dadb3d04150`
- V3B best SHA-256 `93ece444f1f8f390eefef45779a6960c2d6eca3242ed59aeaee2f2cabbe4e264`

The next planned comparison holds the dataset fixed and varies the learning-rate schedule. V4 probe definitions are included for inspection. No V4 result is claimed.
