# Seismic Reporter evaluation report

- Generated: 2026-12-05T12:41:56.570089+00:00
- Generator: `extractive` | questions: 10 | answered: 10 | errors: 0 | blocked: 0
- k=5 | re-rank=True | guardrails=True
- Mean latency: 20410.5 ms (p95 1473.4 ms)

| Metric | Score |
|---|---|
| Faithfulness | 1.000 |
| Answer relevance | 0.749 |
| Context recall | 0.675 |

## By question type

| Type | n | Faithfulness | Answer relevance | Context recall |
|---|---|---|---|---|
| aggregate_count | 1 | 1.000 | 0.754 | 1.000 |
| aggregate_depth | 1 | 1.000 | 0.790 | 1.000 |
| aggregate_region | 1 | 1.000 | 0.658 | 0.500 |
| aggregate_shallow | 1 | 1.000 | 0.772 | 0.000 |
| aggregate_strongest | 1 | 1.000 | 0.669 | 1.000 |
| depth_lookup | 1 | 1.000 | 0.746 | 0.250 |
| magnitude_lookup | 1 | 1.000 | 0.795 | 0.000 |
| pager_alert | 1 | 1.000 | 0.694 | 1.000 |
| time_lookup | 1 | 1.000 | 0.806 | 1.000 |
| tsunami_check | 1 | 1.000 | 0.802 | 1.000 |

## Failures (3)

- `qa-005` (aggregate_shallow, low score): How many earthquakes this month were shallower than 70 km? - recall=0.0, faithfulness=1.0
- `qa-006` (magnitude_lookup, low score): What was the magnitude of earthquake us6000uee5 near 295 km ESE of Attu Station, Alaska? - recall=0.0, faithfulness=1.0
- `qa-008` (depth_lookup, low score): How deep was earthquake us6000uee5 near 295 km ESE of Attu Station, Alaska? - recall=0.25, faithfulness=1.0
