# gepa-rs

Rust port of [GEPA](https://github.com/gepa-ai/gepa) (Generalized Evolutionary Prompt Architecture) — an LLM-driven reflective optimization framework for text artifacts.

GEPA uses iterative LLM reflection to optimize prompts, code, agent architectures, configurations, or any string-representable object. Given a seed candidate, an evaluator function, and an LLM, it proposes improvements, evaluates them, and keeps strictly better candidates.

## Quick start

```rust
use gepa_rs::*;

let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
    let score = (candidate.len() as f64 / 100.0).min(1.0);
    Ok(EvalResult { score, side_info: SideInfo::new() })
};

let lm = |prompt: &str| -> Result<String, GEPAError> {
    // Your LLM call here — any function that takes a prompt and returns text
    Ok(format!("```\nImproved candidate\n```"))
};

let config = GEPAConfig {
    engine: EngineConfig { max_metric_calls: Some(10), ..Default::default() },
    ..Default::default()
};

let result = optimize_anything(
    Some(Candidate::Str("Initial seed".into())),
    &evaluator,
    "Make the text better",
    None,
    &lm,
    &config,
)?;

println!("Best: {:?} (score: {:.2})", result.best_candidate(), result.best_score());
```

## What works

- **Single-task optimization** — seed candidate + evaluator + LLM reflection loop
- **Seedless mode** — LLM generates the initial candidate from the objective
- **Dict candidates** — multi-component optimization with round-robin updates
- **Budget control** — `max_metric_calls` and `max_candidate_proposals` stopping criteria
- **Strict acceptance** — new candidates must score strictly better to be kept
- **Lineage tracking** — parent chain for every accepted candidate
- **Error handling** — configurable propagation vs absorption (score 0.0)
- **Pluggable evaluators and LMs** — any closure or trait impl works

## Missing features (contributions welcome!)

The Python GEPA has additional capabilities not yet ported:

- [ ] **Dataset/valset mode** — optimize over a collection of test instances, not just one
- [ ] **Pareto frontiers** — track non-dominated candidates across multiple objectives
- [ ] **Merge proposer** — combine strengths of two parent candidates
- [ ] **Parallel evaluation** — evaluate candidates concurrently (async/rayon)
- [ ] **Caching** — avoid re-evaluating identical candidates
- [ ] **Pluggable selectors** — tournament, roulette, etc. (currently always picks argmax)
- [ ] **Experiment tracking** — structured logging of runs, configs, and results
- [ ] **Subsample evaluation** — evaluate on a random subset before full validation
- [ ] **Configurable acceptance criteria** — threshold-based, statistical tests, etc.
- [ ] **Serde serialization** — serialize/deserialize `GEPAResult` for persistence

## License

MIT
