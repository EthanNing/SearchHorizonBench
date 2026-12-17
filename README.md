# Search value in AI agents

This offline benchmark lets you test a decision faced by a search agent. Given its current history, how much would another search change its chance of answering correctly?

Each saved history has two continuations. THINK answers from the available evidence. SEARCH permits further retrieval. The evaluation scores answer probabilities, predicted gains, and decisions after charging for prediction and execution. Across the study, 45,632 distinct executions and 8,880 forecasts cover 3,168 questions. Repeated scoring rules reuse the same executions.

## Reproduce the measurements

Use Python 3.10 or newer and NumPy. All three commands run offline with the supplied predictions. They write JSON files to `results/`.

```bash
python -m pip install -r requirements.txt
python scripts/replay_examples.py
python scripts/replay_comparisons.py
python scripts/replay_models.py
```

The first command after installation checks the original Test-1632 calibration, the costed policy and the set-completion scorer. Expected action Brier is 0.179699 and corrected gain MSE is 0.045859. The other two scripts check the additional analyses against stored values.

| Scientific question | Files to inspect in [measurements](measurements/) |
| --- | --- |
| What changes after a search? | [Full baseline and router results](measurements/all_checkpoints.json), [Brier decomposition, gain scores, actor and backend contrasts](measurements/checkpoints.json), [information by depth](measurements/information_by_depth.json) |
| Does the comparison depend on scoring or weighting? | [All 15 combinations, probe reuse and continuous gain controls](measurements/replay.json), [source-supported questions](measurements/supported_stages.json) |
| When do retrieval costs change the action? | [Five token prices](measurements/decision_information.json), [alternative utilities](measurements/utility_scenarios.json) |
| Can a reader stop after the first retrieval? | [Two-round replay](measurements/early_reader.json), [per-question inputs to the calculation](measurements/round_costs.json) |
| How stable are the rankings? | [One, four and eight draws](measurements/ranking.json), [separate 16-state panel](measurements/rank_panel.json) |
| How does the first query affect evaluation? | [Paired query histories](measurements/history_outcomes.json), [fixed replay protocol](measurements/history_plan.json) |
| What does a stronger predictor learn? | [Direct tuning and margin routing](measurements/models.json), [folds and training samples](measurements/folds.json) |
| What accounts for scoring disagreements? | [Separate target and factual checks](measurements/audit_tables.json), [masked AI review](measurements/masked_target_summary.json) |

## Evaluate your own predictions

Use the public `input` fields, keep `unit_id` as an opaque join key, and fit on development tasks only. Write one JSON object per line with the unit ID and a signed `delta`. Provide `p_reuse_correct` and `p_new_correct` for action probability scoring, and `inference_API_tokens` for priced routing. Keep evaluation outcomes, labels and support groups outside the prediction inputs.

```bash
python scripts/score_value_forecasts.py \
  --draws data/forecast_benchmark/cost_confirmation/semantic_flash_v1_draws.jsonl \
  --predictions data/forecast_benchmark/cost_confirmation/predictions/source120_probability_affine.jsonl \
  --baseline data/forecast_benchmark/cost_confirmation/source120_baseline.json \
  --actor-model deepseek-flash --weighting equal_strata --output results/my_forecast.json
```

Replace the predictions path with your own file. The policy and collection scorers provide their options through `--help`. The [data card](DATA_CARD.md) explains the populations, and [source attribution](ATTRIBUTION.md) lists the underlying resources. The [inventory](manifest.json) covers 998 original exported data files. Additional analyses are separate in `measurements/`. Original collection paths in historical metadata identify provenance. The replay commands use the files in this snapshot.

## Optional model fits

The baseline recipe uses four disjoint sets of questions grouped by supporting page and ten nested samples per training size. Each fit receives 120 or 1,100 training questions. The comparison averages individual losses and decisions. The stored arrays allow evaluation without a model download.

For the margin classifier, install scikit-learn and run `python scripts/fit_margin.py`. This adapts the clear-margin label construction in CoBRA (arXiv 2609.00967, Eqs. 2 and 3) to a fixed actor. A class-balanced logistic classifier learns from the saved MiniLM question embeddings. The full CoBRA system also trains experts and a policy with reinforcement learning.

For encoder fine-tuning, install PyTorch and Transformers and run `python scripts/fit_direct.py --encoder PATH_TO_LOCAL_MINILM`. The reference encoder is sentence-transformers/all-MiniLM-L6-v2 at revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. Use `--repeats 1` for a short run. The reported fits used the development-selected one-epoch recipe in [training_plan.json](measurements/training_plan.json). Hardware and numerical libraries can affect refits.

## Reading the results

The main reward measures equivalence to the frozen answer. Containment and exact match score different answer properties. The audits use AI judgments. A later checkpoint contains questions that reached it naturally. The fixed two-round replay uses the 171 questions with both histories. The paired Qwen replay uses first queries from each model and common additional cached packets. These are separate populations.

Utility is success minus the token price times total charged tokens divided by 1,000. Observing two labeled draws per action for free measures the value of information. Paid policies include their decision costs. Intervals in the main evaluation resample linked questions together and condition on the fitted predictors. In the overlap-filtered equal-stratum analysis, the single remaining four-hop question carries 20% of the weight, so that row reports point estimates. Sampling and weighting details accompany the numerical results.
