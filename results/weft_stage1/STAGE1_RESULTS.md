# Weft stage 1 results

18 of 30 jobs finished. Missing: loom_s5, loom_s6, loom_s7, units_s0, units_s3, units_s4, units_s6, weft_s0, weft_s3, weft_s4, weft_s6, compose_s5.

### Prompt-level accuracy, guidance 3 (mean over seeds, ±SD across seeds, [95% bootstrap interval])

| Prompt | loom | units | weft | compose |
|---|---|---|---|---|
| 1 object | 100.0% ±0.0 [100-100] (n=5) | 100.0% ±0.0 [100-100] (n=4) | 99.9% ±0.2 [100-100] (n=4) | 34.9% ±3.4 [33-37] (n=5) |
| 2 objects | 96.1% ±1.4 [95-97] (n=5) | 95.2% ±1.2 [94-96] (n=4) | 93.2% ±2.7 [92-95] (n=4) | 43.9% ±4.8 [41-46] (n=5) |
| 3 objects | 84.3% ±4.9 [82-86] (n=5) | 86.2% ±2.8 [84-88] (n=4) | 84.9% ±2.9 [83-87] (n=4) | 28.5% ±2.9 [26-31] (n=5) |
| 4 objects | 68.9% ±3.8 [67-71] (n=5) | 67.2% ±1.8 [65-70] (n=4) | 63.5% ±2.6 [61-66] (n=4) | 8.1% ±1.8 [7-10] (n=5) |
| 5 objects | 35.3% ±8.8 [33-38] (n=5) | 40.3% ±1.9 [38-43] (n=4) | 42.8% ±1.6 [40-46] (n=4) | 1.0% ±0.7 [1-2] (n=5) |
| 6 objects | 13.1% ±7.8 [11-15] (n=5) | 24.1% ±3.4 [22-26] (n=4) | 26.7% ±3.9 [24-29] (n=4) | 0.1% ±0.1 [0-0] (n=5) |
| held-out pairs (2-3 obj.) | 71.3% ±13.1 [70-72] (n=5) | 81.2% ±5.8 [80-82] (n=4) | 88.3% ±2.3 [87-89] (n=4) | 6.8% ±3.4 [6-7] (n=5) |

Weft routing accuracy (share of each found object's tokens routed to its own unit, t ≈ 0.6), mean over 4 seed(s): 1 object 76%, 2 objects 58%, 3 objects 52%, 4 objects 46%, 5 objects 40%, 6 objects 39%, held-out pairs (2-3 obj.) 55%

### Prompt-level accuracy, guidance 1 (mean over seeds, ±SD across seeds, [95% bootstrap interval])

| Prompt | loom | units | weft | compose |
|---|---|---|---|---|
| 1 object | 99.6% ±0.4 [99-100] (n=5) | 99.3% ±0.5 [99-100] (n=4) | 99.3% ±0.3 [99-100] (n=4) | 27.3% ±2.3 [25-29] (n=5) |
| 2 objects | 92.6% ±1.7 [91-94] (n=5) | 90.4% ±3.6 [89-92] (n=4) | 91.2% ±1.2 [90-93] (n=4) | 30.4% ±3.0 [28-33] (n=5) |
| 3 objects | 77.3% ±4.5 [75-79] (n=5) | 78.0% ±3.1 [76-80] (n=4) | 79.1% ±4.5 [77-81] (n=4) | 14.8% ±1.4 [13-16] (n=5) |
| 4 objects | 48.5% ±5.3 [46-51] (n=5) | 52.3% ±1.5 [50-55] (n=4) | 55.4% ±4.5 [53-58] (n=4) | 1.9% ±1.0 [1-3] (n=5) |
| 5 objects | 15.5% ±6.9 [14-17] (n=5) | 25.9% ±5.2 [23-29] (n=4) | 25.5% ±4.9 [23-28] (n=4) | 0.1% ±0.1 [0-0] (n=5) |
| 6 objects | 2.7% ±2.0 [2-4] (n=5) | 12.8% ±2.0 [11-15] (n=4) | 11.5% ±3.4 [10-13] (n=4) | 0.0% ±0.0 [0-0] (n=5) |
| held-out pairs (2-3 obj.) | 51.2% ±16.9 [50-52] (n=5) | 56.7% ±12.5 [55-58] (n=4) | 78.8% ±5.8 [78-80] (n=4) | 1.3% ±0.5 [1-2] (n=5) |

Weft routing accuracy (share of each found object's tokens routed to its own unit, t ≈ 0.6), mean over 4 seed(s): 1 object 77%, 2 objects 58%, 3 objects 53%, 4 objects 46%, 5 objects 40%, 6 objects 40%, held-out pairs (2-3 obj.) 55%

### Held-out pairs, guidance 3: seed spread vs sampling noise

- loom: seed-to-seed SD 13.1 points over 5 seeds; sampling-noise SD 0.6 points (5 checkpoint(s) scored twice)
- units: seed-to-seed SD 5.8 points over 4 seeds; sampling-noise SD 0.8 points (4 checkpoint(s) scored twice)
- weft: seed-to-seed SD 2.3 points over 4 seeds; sampling-noise SD 0.8 points (4 checkpoint(s) scored twice)
- compose: seed-to-seed SD 3.4 points over 5 seeds; sampling-noise SD 1.1 points (5 checkpoint(s) scored twice)

## Decision (PAPER_PLAN.md, stage 1, guidance 3)

**Decision: not yet.** The rule needs at least 3 seeds with loom, units and weft all finished; have 2 ([1, 2]).
