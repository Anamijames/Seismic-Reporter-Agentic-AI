# Seismic Reporter evaluation report

- Generated: 2026-12-05T05:58:46.695569+00:00
- Generator: `groq` | questions: 60 | answered: 60 | errors: 0 | blocked: 0
- k=5 | re-rank=True | guardrails=True
- Mean latency: 4965.4 ms (p95 10217.4 ms)

| Metric | Score |
|---|---|
| Faithfulness | 1.000 |
| Answer relevance | 0.750 |
| Context recall | 0.975 |

## By question type

| Type | n | Faithfulness | Answer relevance | Context recall |
|---|---|---|---|---|
| aggregate_count | 1 | 1.000 | 0.754 | 1.000 |
| aggregate_depth | 1 | 1.000 | 0.790 | 1.000 |
| aggregate_region | 1 | 1.000 | 0.672 | 0.500 |
| aggregate_shallow | 1 | 1.000 | 0.794 | 0.000 |
| aggregate_strongest | 1 | 1.000 | 0.669 | 1.000 |
| depth_lookup | 11 | 1.000 | 0.758 | 1.000 |
| magnitude_lookup | 11 | 1.000 | 0.757 | 1.000 |
| pager_alert | 11 | 1.000 | 0.736 | 1.000 |
| time_lookup | 11 | 1.000 | 0.710 | 1.000 |
| tsunami_check | 11 | 1.000 | 0.793 | 1.000 |

## Failures (1)

- `qa-005` (aggregate_shallow, low score): How many earthquakes this month were shallower than 70 km? - recall=0.0, faithfulness=1.0
