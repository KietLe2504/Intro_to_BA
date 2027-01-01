---
title: PaySim Fraud Review
emoji: 🛡️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
# Fraud scoring and analyst review

[Dashboard](https://tonyshelby-paysim-fraud-review.hf.space/) · [Interactive API](https://tonyshelby-paysim-fraud-review.hf.space/docs) · [Reproduction instructions](https://github.com/KietLe2504/Intro_to_BA)

Classroom simulation only. Use fictional inputs, **not personal or payment data**. Some contextual signals were generated using the fraud label. This is not a production risk estimate. The free instance sleeps when idle; allow time to start.

Select **Human review** and start a session to see a flagged transaction, its top three model contributions and analyst actions. **Monitoring** supports a simulated stream and replay of saved validation/test predictions. It is not monitoring live visitors.

## API

`POST /score` accepts a JSON object; `POST /score_batch` accepts `{"transactions": [...]}` (1–1,000). `GET /health` loads the model; `GET /model-info` lists the feature and policy contract.

```sh
curl -fsS https://tonyshelby-paysim-fraud-review.hf.space/score -H 'Content-Type: application/json' -d '{"type":"TRANSFER","amount":420000,"step":16,"dest_prior_tx_count":0,"account_age":"180-365d","device_status":"new","failed_attempts":"0","addr_mismatch":"match","ip_billing_dist":"same_city"}'
```

The example should return `MANUAL_REVIEW`. Calibrated scores below 0.01001 are approved; scores at least 0.34 are blocked. Omitted synthetic fields use low-risk defaults. `hour_of_day` overrides `(step - 1) % 24`; if both are missing, the fallback is noon. Simulation steps may start at zero with an explicit hour.

Provide `dest_prior_tx_count` for reproducible stateless replay. Otherwise, with both `nameDest` and `step`, a single worker counts previously submitted events at strictly earlier steps. Submit in time order: late arrivals cannot correct past responses. Demo history is shared, evicted after 10,000 distinct recent destinations and lost on restart. Missing identifiers or steps give zero without updating history. Use a feature store for real serving. The public container disables score logging; analyst demo decisions are ephemeral.
