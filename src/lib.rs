//! # GEPA — Generalized Evolutionary Prompt Architecture
//!
//! A Rust implementation of the GEPA `optimize_anything` framework. GEPA uses
//! LLM-driven reflective iteration to optimize text artifacts: prompts, code,
//! agent architectures, configurations, or any string-representable object.
//!
//! ## Quick start
//!
//! ```rust
//! use gepa_rs::*;
//!
//! // Define an evaluator
//! let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
//!     let score = (candidate.len() as f64 / 100.0).min(1.0);
//!     Ok(EvalResult { score, side_info: SideInfo::new() })
//! };
//!
//! // Define a language model (mock for testing)
//! let lm = |_prompt: &str| -> Result<String, GEPAError> {
//!     Ok("```\nImproved candidate text\n```".to_string())
//! };
//!
//! let config = GEPAConfig {
//!     engine: EngineConfig { max_metric_calls: Some(10), ..Default::default() },
//!     ..Default::default()
//! };
//!
//! let result = optimize_anything(
//!     Some(Candidate::Str("Initial seed".to_string())),
//!     &evaluator,
//!     "Make the text better",
//!     None,
//!     &lm,
//!     &config,
//! ).unwrap();
//!
//! println!("Best: {:?} (score: {:.2})", result.best_candidate(), result.best_score());
//! ```
//!
//! ## Core concepts
//!
//! - **Candidate**: Either a single string (`Candidate::Str`) or a multi-component
//!   dict (`Candidate::Dict`) where each component is optimized via round-robin.
//! - **Evaluator**: Scores a candidate in `[0.0, 1.0]` (higher is better) and
//!   returns diagnostic side information that feeds into the reflection prompt.
//! - **LanguageModel**: Proposes improved candidates by analyzing evaluation feedback.
//! - **Acceptance**: New candidates must score *strictly* better to be accepted.
//! - **Budget**: `max_metric_calls` soft-limits total evaluator invocations.
//!
//! ## Behavioral contract
//!
//! This implementation satisfies the invariants established by the Python GEPA
//! `optimize_anything` test suite:
//!
//! - `best_idx == argmax(val_aggregate_scores)`
//! - Accepted candidates have strictly increasing scores
//! - Lineage tracks parent indices; seed has parent `[None]`
//! - Budget overshoot is bounded by 3 evaluator calls
//! - Seedless mode (`None` seed) asks the LLM to generate an initial candidate

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Error type for GEPA operations.
#[derive(Debug)]
pub enum GEPAError {
    /// An evaluator returned an error.
    EvaluatorError(String),
    /// The LLM returned an error.
    LmError(String),
    /// A general error.
    Other(String),
}

impl std::fmt::Display for GEPAError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GEPAError::EvaluatorError(msg) => write!(f, "Evaluator error: {}", msg),
            GEPAError::LmError(msg) => write!(f, "LM error: {}", msg),
            GEPAError::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for GEPAError {}

impl From<String> for GEPAError {
    fn from(s: String) -> Self {
        GEPAError::Other(s)
    }
}

impl From<&str> for GEPAError {
    fn from(s: &str) -> Self {
        GEPAError::Other(s.to_string())
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Top-level configuration for a GEPA optimization run.
#[derive(Debug, Clone)]
pub struct GEPAConfig {
    pub engine: EngineConfig,
    pub reflection: ReflectionConfig,
}

impl Default for GEPAConfig {
    fn default() -> Self {
        Self {
            engine: EngineConfig::default(),
            reflection: ReflectionConfig::default(),
        }
    }
}

/// Engine-level configuration: budget, stopping, parallelism.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Maximum number of evaluator calls before stopping (soft limit).
    pub max_metric_calls: Option<usize>,
    /// Maximum number of LLM proposal rounds before stopping.
    pub max_candidate_proposals: Option<usize>,
    /// Whether to propagate evaluator errors or absorb them as score 0.0.
    pub raise_on_exception: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_metric_calls: None,
            max_candidate_proposals: None,
            raise_on_exception: true,
        }
    }
}

/// Reflection (LLM proposer) configuration.
#[derive(Debug, Clone)]
pub struct ReflectionConfig {
    /// Model identifier for the reflection LLM (litellm format).
    pub reflection_lm: Option<String>,
    /// Stop proposing once the candidate achieves this score.
    pub skip_perfect_score: bool,
    /// The score threshold for "perfect" (used with `skip_perfect_score`).
    pub perfect_score: Option<f64>,
}

impl Default for ReflectionConfig {
    fn default() -> Self {
        Self {
            reflection_lm: None,
            skip_perfect_score: false,
            perfect_score: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate types
// ---------------------------------------------------------------------------

/// A candidate is either a single string or a multi-component dict.
#[derive(Debug, Clone, PartialEq)]
pub enum Candidate {
    /// Single-string candidate.
    Str(String),
    /// Multi-component candidate: component_name -> component_text.
    Dict(HashMap<String, String>),
}

impl Candidate {
    /// Convert to the internal dict representation.
    pub fn to_dict(&self) -> HashMap<String, String> {
        match self {
            Candidate::Str(s) => {
                let mut m = HashMap::new();
                m.insert(STR_CANDIDATE_KEY.to_string(), s.clone());
                m
            }
            Candidate::Dict(d) => d.clone(),
        }
    }

    /// Extract text for a single-string candidate.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Candidate::Str(s) => Some(s),
            Candidate::Dict(_) => None,
        }
    }
}

/// Internal key used to wrap string candidates in dict form.
pub const STR_CANDIDATE_KEY: &str = "current_candidate";

// ---------------------------------------------------------------------------
// Evaluator trait
// ---------------------------------------------------------------------------

/// Side information returned by the evaluator alongside the score.
pub type SideInfo = HashMap<String, serde_json::Value>;

/// Result of a single evaluation: score + optional diagnostics.
#[derive(Debug, Clone)]
pub struct EvalResult {
    pub score: f64,
    pub side_info: SideInfo,
}

/// Trait for candidate evaluators.
///
/// Evaluators take a candidate string and return a score in `[0.0, 1.0]`
/// (higher is better) plus optional side information that feeds into the
/// LLM reflection prompt.
pub trait Evaluator: Send {
    fn evaluate(&self, candidate: &str) -> Result<EvalResult, GEPAError>;
}

/// Blanket impl: any matching closure is an Evaluator.
impl<F> Evaluator for F
where
    F: Fn(&str) -> Result<EvalResult, GEPAError> + Send,
{
    fn evaluate(&self, candidate: &str) -> Result<EvalResult, GEPAError> {
        (self)(candidate)
    }
}

// ---------------------------------------------------------------------------
// Language model trait
// ---------------------------------------------------------------------------

/// Trait for language models used in reflection.
///
/// Implementations should call an LLM with the given prompt and return the
/// raw response text. The framework will extract fenced code blocks from
/// the response as the proposed candidate text.
pub trait LanguageModel: Send {
    fn call(&self, prompt: &str) -> Result<String, GEPAError>;
}

/// Blanket impl: any matching closure is a LanguageModel.
impl<F> LanguageModel for F
where
    F: Fn(&str) -> Result<String, GEPAError> + Send,
{
    fn call(&self, prompt: &str) -> Result<String, GEPAError> {
        (self)(prompt)
    }
}

// ---------------------------------------------------------------------------
// Result
// ---------------------------------------------------------------------------

/// Result of a GEPA optimization run.
#[derive(Debug, Clone)]
pub struct GEPAResult {
    /// All accepted candidates (internal dict representation).
    pub candidates: Vec<HashMap<String, String>>,
    /// Parent indices for each candidate. Seed has parent `[None]`.
    pub parents: Vec<Vec<Option<usize>>>,
    /// Per-candidate aggregate validation score.
    pub val_aggregate_scores: Vec<f64>,
    /// Per-candidate per-validation-instance scores.
    pub val_subscores: Vec<HashMap<usize, f64>>,
    /// Total number of evaluator calls.
    pub total_metric_calls: usize,
    /// Number of full validation evaluations.
    pub num_full_val_evals: usize,
    /// How many metric calls had been made when each candidate was discovered.
    pub discovery_eval_counts: Vec<usize>,
    /// If the seed was a string, this is set to `STR_CANDIDATE_KEY`.
    str_candidate_key: Option<String>,
}

impl GEPAResult {
    /// Index of the best candidate (argmax of val_aggregate_scores).
    pub fn best_idx(&self) -> usize {
        self.val_aggregate_scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// The best candidate, unwrapped to string if the seed was a string.
    pub fn best_candidate(&self) -> Candidate {
        let idx = self.best_idx();
        let dict = &self.candidates[idx];
        if let Some(ref key) = self.str_candidate_key {
            if let Some(s) = dict.get(key) {
                return Candidate::Str(s.clone());
            }
        }
        Candidate::Dict(dict.clone())
    }

    /// The best candidate's score.
    pub fn best_score(&self) -> f64 {
        self.val_aggregate_scores[self.best_idx()]
    }
}

// ---------------------------------------------------------------------------
// Prompt building
// ---------------------------------------------------------------------------

/// Build the seed generation prompt (for seedless mode).
pub fn build_seed_generation_prompt(objective: &str, background: Option<&str>) -> String {
    let mut prompt = String::from(
        "You are an expert assistant. Your task is to generate an initial candidate \
         that will be iteratively refined by an optimization system.\n\n\
         ## Goal\n\n",
    );
    prompt.push_str(objective);
    if let Some(bg) = background {
        prompt.push_str("\n\n## Domain Context & Constraints\n\n");
        prompt.push_str(bg);
    }
    prompt.push_str(
        "\n\n## Output Format\n\n\
         Generate a strong initial candidate based on the goal above.\n\
         Provide ONLY the candidate within ``` blocks. \
         Do not include explanations or commentary outside the ``` blocks.\n",
    );
    prompt
}

/// Build the reflection prompt for proposing improved candidates.
pub fn build_reflection_prompt(
    current_text: &str,
    objective: &str,
    background: Option<&str>,
    eval_feedback: &str,
) -> String {
    let mut prompt = String::from(
        "You are an expert optimization assistant. Your task is to analyze evaluation \
         feedback and propose an improved version of a system component.\n\n\
         ## Optimization Goal\n\n",
    );
    prompt.push_str(objective);
    if let Some(bg) = background {
        prompt.push_str("\n\n## Domain Context & Constraints\n\n");
        prompt.push_str(bg);
    }
    prompt.push_str("\n\n## Current Component\n\nThe component being optimized:\n\n```\n");
    prompt.push_str(current_text);
    prompt.push_str("\n```\n\n## Evaluation Results\n\n");
    prompt.push_str(
        "Performance data from evaluating the current component across test cases:\n\n```\n",
    );
    prompt.push_str(eval_feedback);
    prompt.push_str(
        "\n```\n\n## Your Task\n\n\
         Analyze the evaluation results systematically and propose an improved version \
         of the component. Provide the new component within ``` blocks.\n",
    );
    prompt
}

/// Format evaluation side info into a human-readable string for the reflection prompt.
pub fn format_eval_feedback(side_info: &SideInfo) -> String {
    let mut parts = Vec::new();
    for (key, value) in side_info {
        match value {
            serde_json::Value::String(s) => parts.push(format!("## {}\n{}", key, s)),
            serde_json::Value::Number(n) => parts.push(format!("## {}\n{}", key, n)),
            serde_json::Value::Bool(b) => parts.push(format!("## {}\n{}", key, b)),
            other => parts.push(format!("## {}\n{}", key, other)),
        }
    }
    if parts.is_empty() {
        "(no evaluation details)".to_string()
    } else {
        format!("# Example 1\n{}", parts.join("\n"))
    }
}

/// Extract text between the first and last ``` blocks in LLM output.
pub fn extract_fenced_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let start = trimmed.find("```")?;
    let after_fence = &trimmed[start + 3..];
    let content_start = after_fence.find('\n').map(|i| i + 1).unwrap_or(0);
    let content = &after_fence[content_start..];
    let end = content.find("```")?;
    Some(content[..end].trim().to_string())
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Run the GEPA optimization loop.
///
/// This is the core entry point. It takes a seed candidate (or generates one),
/// iteratively proposes improvements via the language model, evaluates them,
/// and accepts strictly better candidates.
///
/// # Arguments
///
/// * `seed_candidate` - Starting text, multi-component dict, or `None` for seedless mode
/// * `evaluator` - Scores candidates in `[0.0, 1.0]` with diagnostic side info
/// * `objective` - Natural-language description of the optimization goal
/// * `background` - Optional domain context and constraints
/// * `lm` - Language model for generating candidate proposals
/// * `config` - Engine and reflection configuration
pub fn optimize_anything(
    seed_candidate: Option<Candidate>,
    evaluator: &dyn Evaluator,
    objective: &str,
    background: Option<&str>,
    lm: &dyn LanguageModel,
    config: &GEPAConfig,
) -> Result<GEPAResult, GEPAError> {
    let mut total_metric_calls: usize = 0;
    let mut candidates: Vec<HashMap<String, String>> = Vec::new();
    let mut parents: Vec<Vec<Option<usize>>> = Vec::new();
    let mut val_aggregate_scores: Vec<f64> = Vec::new();
    let mut val_subscores: Vec<HashMap<usize, f64>> = Vec::new();
    let mut discovery_eval_counts: Vec<usize> = Vec::new();
    let mut num_full_val_evals: usize = 0;
    let mut proposal_count: usize = 0;

    // Determine if the seed was a string (affects result unwrapping).
    let str_candidate_key = match &seed_candidate {
        Some(Candidate::Str(_)) | None => Some(STR_CANDIDATE_KEY.to_string()),
        Some(Candidate::Dict(_)) => None,
    };

    // Step 0: Generate or use seed candidate
    let seed_dict = match seed_candidate {
        Some(c) => c.to_dict(),
        None => {
            // Seedless mode: ask LLM to generate initial candidate
            let prompt = build_seed_generation_prompt(objective, background);
            let response = lm.call(&prompt)?;
            let text = extract_fenced_text(&response)
                .unwrap_or_else(|| response.trim().to_string());
            let mut m = HashMap::new();
            m.insert(STR_CANDIDATE_KEY.to_string(), text);
            m
        }
    };

    // Get component names for round-robin
    let component_names: Vec<String> = {
        let mut names: Vec<String> = seed_dict.keys().cloned().collect();
        names.sort();
        names
    };

    // Step 1: Evaluate seed on full valset (single-task mode: one instance, id=0)
    let seed_text = candidate_text(&seed_dict, &str_candidate_key);
    let seed_eval = eval_candidate(evaluator, &seed_text, config.engine.raise_on_exception)?;
    total_metric_calls += 1;
    num_full_val_evals += 1;

    let seed_score = seed_eval.score;
    candidates.push(seed_dict);
    parents.push(vec![None]);
    val_aggregate_scores.push(seed_score);
    val_subscores.push(HashMap::from([(0, seed_score)]));
    discovery_eval_counts.push(total_metric_calls);

    // Track which component to update next (round-robin)
    let mut next_component_idx: usize = 0;

    // Step 2: Main optimization loop
    loop {
        // Check stopping conditions
        if let Some(max) = config.engine.max_metric_calls {
            if total_metric_calls >= max {
                break;
            }
        }
        if let Some(max) = config.engine.max_candidate_proposals {
            if proposal_count >= max {
                break;
            }
        }

        // Select current best candidate
        let current_best_idx = argmax(&val_aggregate_scores);
        let current_best = &candidates[current_best_idx];
        let current_best_score = val_aggregate_scores[current_best_idx];

        // Skip if perfect score achieved
        if config.reflection.skip_perfect_score {
            if let Some(perfect) = config.reflection.perfect_score {
                if current_best_score >= perfect {
                    total_metric_calls += 1;
                    continue;
                }
            }
        }

        // Determine which component to update (round-robin)
        let component_to_update = &component_names[next_component_idx % component_names.len()];

        // Evaluate current candidate on subsample
        let current_text_for_eval = candidate_text(current_best, &str_candidate_key);
        let current_eval =
            eval_candidate(evaluator, &current_text_for_eval, config.engine.raise_on_exception)?;
        total_metric_calls += 1;
        let current_subsample_score = current_eval.score;

        // Check budget again after eval
        if let Some(max) = config.engine.max_metric_calls {
            if total_metric_calls >= max {
                break;
            }
        }

        // Build reflection prompt
        let feedback = format_eval_feedback(&current_eval.side_info);
        let current_component_text = current_best
            .get(component_to_update)
            .map(|s| s.as_str())
            .unwrap_or("");
        let prompt =
            build_reflection_prompt(current_component_text, objective, background, &feedback);

        // Call LLM to propose new text
        let response = lm.call(&prompt)?;
        proposal_count += 1;
        let new_text = extract_fenced_text(&response)
            .unwrap_or_else(|| response.trim().to_string());

        // Build new candidate (update only the selected component)
        let mut new_candidate = current_best.clone();
        new_candidate.insert(component_to_update.clone(), new_text);

        // Evaluate new candidate on subsample
        let new_text_for_eval = candidate_text(&new_candidate, &str_candidate_key);
        let new_eval =
            eval_candidate(evaluator, &new_text_for_eval, config.engine.raise_on_exception)?;
        total_metric_calls += 1;
        let new_subsample_score = new_eval.score;

        // Acceptance test: strictly better
        if new_subsample_score > current_subsample_score {
            total_metric_calls += 1;
            num_full_val_evals += 1;

            candidates.push(new_candidate);
            parents.push(vec![Some(current_best_idx)]);
            val_aggregate_scores.push(new_subsample_score);
            val_subscores.push(HashMap::from([(0, new_subsample_score)]));
            discovery_eval_counts.push(total_metric_calls);
        }

        // Advance round-robin
        next_component_idx += 1;
    }

    Ok(GEPAResult {
        candidates,
        parents,
        val_aggregate_scores,
        val_subscores,
        total_metric_calls,
        num_full_val_evals,
        discovery_eval_counts,
        str_candidate_key,
    })
}

/// Get the text representation of a candidate for evaluation.
fn candidate_text(dict: &HashMap<String, String>, str_key: &Option<String>) -> String {
    if let Some(key) = str_key {
        dict.get(key).cloned().unwrap_or_default()
    } else {
        let mut parts: Vec<(&String, &String)> = dict.iter().collect();
        parts.sort_by_key(|(k, _)| (*k).clone());
        parts
            .into_iter()
            .map(|(k, v)| format!("{}: {}", k, v))
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

/// Evaluate a candidate, handling errors per config.
fn eval_candidate(
    evaluator: &dyn Evaluator,
    text: &str,
    raise_on_exception: bool,
) -> Result<EvalResult, GEPAError> {
    match evaluator.evaluate(text) {
        Ok(result) => Ok(result),
        Err(e) => {
            if raise_on_exception {
                Err(e)
            } else {
                Ok(EvalResult {
                    score: 0.0,
                    side_info: HashMap::from([(
                        "error".to_string(),
                        serde_json::Value::String(e.to_string()),
                    )]),
                })
            }
        }
    }
}

/// Find the index of the maximum value.
fn argmax(scores: &[f64]) -> usize {
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    fn length_evaluator(divisor: f64) -> impl Evaluator {
        move |candidate: &str| -> Result<EvalResult, GEPAError> {
            let score = (candidate.len() as f64 / divisor).min(1.0);
            let mut side_info = SideInfo::new();
            side_info.insert(
                "length".to_string(),
                serde_json::Value::Number(serde_json::Number::from(candidate.len())),
            );
            Ok(EvalResult { score, side_info })
        }
    }

    fn fixed_score_evaluator(scores: Vec<(&'static str, f64)>, default: f64) -> impl Evaluator {
        move |candidate: &str| -> Result<EvalResult, GEPAError> {
            for (key, score) in &scores {
                if candidate.contains(key) {
                    return Ok(EvalResult {
                        score: *score,
                        side_info: SideInfo::new(),
                    });
                }
            }
            Ok(EvalResult {
                score: default,
                side_info: SideInfo::new(),
            })
        }
    }

    fn constant_lm(text: &str) -> impl LanguageModel + '_ {
        move |_prompt: &str| -> Result<String, GEPAError> {
            Ok(format!("```\n{}\n```", text))
        }
    }

    fn logging_lm(
        response: &str,
    ) -> (impl LanguageModel + '_, std::sync::Arc<Mutex<Vec<String>>>) {
        let prompts = std::sync::Arc::new(Mutex::new(Vec::new()));
        let prompts_clone = prompts.clone();
        let response = response.to_string();
        let lm = move |prompt: &str| -> Result<String, GEPAError> {
            prompts_clone.lock().unwrap().push(prompt.to_string());
            Ok(format!("```\n{}\n```", response))
        };
        (lm, prompts)
    }

    struct CounterLm {
        prefix: String,
        count: AtomicUsize,
    }

    impl CounterLm {
        fn new(prefix: &str) -> Self {
            Self {
                prefix: prefix.to_string(),
                count: AtomicUsize::new(0),
            }
        }
        fn call_count(&self) -> usize {
            self.count.load(Ordering::SeqCst)
        }
    }

    impl LanguageModel for CounterLm {
        fn call(&self, _prompt: &str) -> Result<String, GEPAError> {
            let n = self.count.fetch_add(1, Ordering::SeqCst) + 1;
            let words = "word ".repeat(n * 5);
            Ok(format!("```\n{} v{} {}\n```", self.prefix, n, words.trim()))
        }
    }

    fn default_config(max_metric_calls: usize) -> GEPAConfig {
        GEPAConfig {
            engine: EngineConfig {
                max_metric_calls: Some(max_metric_calls),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    // -- Result structure --

    #[test]
    fn result_has_required_fields() {
        let lm = constant_lm("Better text here");
        let config = default_config(5);
        let result = optimize_anything(
            Some(Candidate::Str("Seed".into())),
            &length_evaluator(100.0),
            "Improve",
            None,
            &lm,
            &config,
        )
        .unwrap();
        assert!(!result.candidates.is_empty());
        assert!(!result.val_aggregate_scores.is_empty());
        assert!(!result.parents.is_empty());
        assert!(result.total_metric_calls >= 1);
    }

    #[test]
    fn best_idx_points_to_max_score() {
        let lm = CounterLm::new("Candidate");
        let config = default_config(15);
        let result = optimize_anything(
            Some(Candidate::Str("S".into())),
            &length_evaluator(100.0),
            "Improve",
            None,
            &lm,
            &config,
        )
        .unwrap();
        let max_score = result.val_aggregate_scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let max_idx = result.val_aggregate_scores.iter().position(|&s| (s - max_score).abs() < f64::EPSILON).unwrap();
        assert_eq!(result.best_idx(), max_idx);
    }

    #[test]
    fn candidates_and_scores_same_length() {
        let lm = CounterLm::new("C");
        let config = default_config(10);
        let result = optimize_anything(Some(Candidate::Str("Seed".into())), &length_evaluator(100.0), "Improve", None, &lm, &config).unwrap();
        assert_eq!(result.candidates.len(), result.val_aggregate_scores.len());
        assert_eq!(result.candidates.len(), result.parents.len());
        assert_eq!(result.candidates.len(), result.val_subscores.len());
        assert_eq!(result.candidates.len(), result.discovery_eval_counts.len());
    }

    #[test]
    fn str_candidate_unwrapped() {
        let lm = constant_lm("Better");
        let config = default_config(5);
        let result = optimize_anything(Some(Candidate::Str("Original".into())), &length_evaluator(100.0), "Improve", None, &lm, &config).unwrap();
        assert!(matches!(result.best_candidate(), Candidate::Str(_)));
    }

    #[test]
    fn dict_candidate_stays_dict() {
        let lm = constant_lm("Improved component");
        let config = default_config(5);
        let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
            Ok(EvalResult { score: (candidate.len() as f64 / 100.0).min(1.0), side_info: SideInfo::new() })
        };
        let mut seed = HashMap::new();
        seed.insert("role".into(), "Brief role".into());
        seed.insert("objective".into(), "Brief obj".into());
        let result = optimize_anything(Some(Candidate::Dict(seed)), &evaluator, "Improve", None, &lm, &config).unwrap();
        match result.best_candidate() {
            Candidate::Dict(d) => { assert!(d.contains_key("role")); assert!(d.contains_key("objective")); }
            _ => panic!("Expected Dict"),
        }
    }

    // -- Acceptance logic --

    #[test]
    fn accepted_scores_strictly_increasing() {
        let lm = CounterLm::new("Candidate");
        let config = default_config(30);
        let result = optimize_anything(Some(Candidate::Str("S".into())), &length_evaluator(100.0), "Longer", None, &lm, &config).unwrap();
        let scores = &result.val_aggregate_scores;
        for i in 1..scores.len() {
            assert!(scores[i] > scores[i - 1], "Score at {} not > score at {}", i, i - 1);
        }
    }

    #[test]
    fn equal_score_rejected() {
        let lm = constant_lm("Same candidate always");
        let evaluator = fixed_score_evaluator(vec![("Same candidate always", 0.5)], 0.3);
        let config = default_config(10);
        let result = optimize_anything(Some(Candidate::Str("Original".into())), &evaluator, "Improve", None, &lm, &config).unwrap();
        assert_eq!(result.candidates.len(), 2);
        assert_eq!(result.val_aggregate_scores, vec![0.3, 0.5]);
    }

    #[test]
    fn worse_candidate_rejected() {
        let call_count = AtomicUsize::new(0);
        let lm = move |_prompt: &str| -> Result<String, GEPAError> {
            let n = call_count.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 { Ok("```\nExcellent improved candidate with lots of detail\n```".into()) }
            else { Ok("```\nBad\n```".into()) }
        };
        let config = default_config(15);
        let result = optimize_anything(Some(Candidate::Str("Start here".into())), &length_evaluator(50.0), "Improve", None, &lm, &config).unwrap();
        assert_eq!(result.candidates.len(), 2);
        assert!(result.val_aggregate_scores[1] > result.val_aggregate_scores[0]);
    }

    // -- Budget --

    #[test]
    fn metric_calls_near_budget_3() { budget_test(3); }
    #[test]
    fn metric_calls_near_budget_5() { budget_test(5); }
    #[test]
    fn metric_calls_near_budget_10() { budget_test(10); }
    #[test]
    fn metric_calls_near_budget_20() { budget_test(20); }

    fn budget_test(budget: usize) {
        let lm = CounterLm::new("C");
        let config = default_config(budget);
        let result = optimize_anything(Some(Candidate::Str("Seed".into())), &length_evaluator(50.0), "Improve", None, &lm, &config).unwrap();
        assert!(result.total_metric_calls <= budget + 3, "budget={}, actual={}", budget, result.total_metric_calls);
        assert!(result.total_metric_calls >= 1);
    }

    #[test]
    fn max_candidate_proposals_stops() {
        let lm = CounterLm::new("C");
        let config = GEPAConfig {
            engine: EngineConfig { max_metric_calls: Some(1000), max_candidate_proposals: Some(3), ..Default::default() },
            ..Default::default()
        };
        let _result = optimize_anything(Some(Candidate::Str("Seed".into())), &length_evaluator(50.0), "Improve", None, &lm, &config).unwrap();
        assert_eq!(lm.call_count(), 3);
    }

    // -- Lineage --

    #[test]
    fn seed_has_none_parent() {
        let lm = constant_lm("Better");
        let config = default_config(5);
        let result = optimize_anything(Some(Candidate::Str("Seed".into())), &length_evaluator(100.0), "Improve", None, &lm, &config).unwrap();
        assert_eq!(result.parents[0], vec![None]);
    }

    #[test]
    fn chain_lineage() {
        let lm = CounterLm::new("C");
        let config = default_config(30);
        let result = optimize_anything(Some(Candidate::Str("S".into())), &length_evaluator(100.0), "Longer", None, &lm, &config).unwrap();
        assert_eq!(result.parents[0], vec![None]);
        for i in 1..result.parents.len() {
            assert_eq!(result.parents[i], vec![Some(i - 1)]);
        }
    }

    // -- Seedless --

    #[test]
    fn seedless_generates_initial() {
        let lm = constant_lm("Generated from objective");
        let config = default_config(5);
        let result = optimize_anything(None, &length_evaluator(100.0), "Create a role", None, &lm, &config).unwrap();
        assert!(!result.candidates.is_empty());
        assert!(matches!(result.best_candidate(), Candidate::Str(s) if !s.is_empty()));
    }

    #[test]
    fn seedless_prompt_contains_objective() {
        let (lm, prompts) = logging_lm("Generated seed");
        let config = default_config(3);
        let _ = optimize_anything(None, &length_evaluator(100.0), "Create a role for reviewing Python code", Some("The agent works on ML projects"), &lm, &config).unwrap();
        let prompts = prompts.lock().unwrap();
        assert!(prompts[0].contains("Create a role for reviewing Python code"));
        assert!(prompts[0].contains("ML projects"));
    }

    // -- Reflection prompt --

    #[test]
    fn prompt_contains_current_candidate() {
        let (lm, prompts) = logging_lm("Better version");
        let config = default_config(5);
        let _ = optimize_anything(Some(Candidate::Str("My specific seed text".into())), &length_evaluator(100.0), "Improve", None, &lm, &config).unwrap();
        let prompts = prompts.lock().unwrap();
        assert!(prompts.iter().any(|p| p.contains("My specific seed text")));
    }

    #[test]
    fn prompt_contains_objective() {
        let (lm, prompts) = logging_lm("Better");
        let config = default_config(5);
        let _ = optimize_anything(Some(Candidate::Str("Seed".into())), &length_evaluator(100.0), "Make this text much longer", None, &lm, &config).unwrap();
        let prompts = prompts.lock().unwrap();
        assert!(prompts.iter().any(|p| p.contains("Make this text much longer")));
    }

    #[test]
    fn prompt_contains_background() {
        let (lm, prompts) = logging_lm("Better");
        let config = default_config(5);
        let _ = optimize_anything(Some(Candidate::Str("Seed".into())), &length_evaluator(100.0), "Improve", Some("Important domain context here"), &lm, &config).unwrap();
        let prompts = prompts.lock().unwrap();
        assert!(prompts.iter().any(|p| p.contains("Important domain context here")));
    }

    #[test]
    fn prompt_contains_evaluation_feedback() {
        let (lm, prompts) = logging_lm("Better");
        let evaluator = |_candidate: &str| -> Result<EvalResult, GEPAError> {
            let mut si = SideInfo::new();
            si.insert("quality".into(), serde_json::Value::String("medium".into()));
            si.insert("suggestion".into(), serde_json::Value::String("add more detail".into()));
            Ok(EvalResult { score: 0.5, side_info: si })
        };
        let config = default_config(5);
        let _ = optimize_anything(Some(Candidate::Str("Seed text".into())), &evaluator, "Improve", None, &lm, &config).unwrap();
        let prompts = prompts.lock().unwrap();
        assert!(prompts.iter().any(|p| p.contains("medium")));
        assert!(prompts.iter().any(|p| p.contains("add more detail")));
    }

    // -- Error handling --

    #[test]
    fn exception_propagates_by_default() {
        let lm = constant_lm("Trigger error");
        let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
            if candidate.contains("Trigger") { Err(GEPAError::EvaluatorError("Evaluator failed".into())) }
            else { Ok(EvalResult { score: 0.5, side_info: SideInfo::new() }) }
        };
        let config = GEPAConfig { engine: EngineConfig { max_metric_calls: Some(5), raise_on_exception: true, ..Default::default() }, ..Default::default() };
        assert!(optimize_anything(Some(Candidate::Str("Safe seed".into())), &evaluator, "Improve", None, &lm, &config).is_err());
    }

    #[test]
    fn exception_caught_with_flag() {
        let lm = constant_lm("Trigger error");
        let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
            if candidate.contains("Trigger") { Err(GEPAError::EvaluatorError("Evaluator failed".into())) }
            else { Ok(EvalResult { score: 0.5, side_info: SideInfo::new() }) }
        };
        let config = GEPAConfig { engine: EngineConfig { max_metric_calls: Some(5), raise_on_exception: false, ..Default::default() }, ..Default::default() };
        let result = optimize_anything(Some(Candidate::Str("Safe seed".into())), &evaluator, "Improve", None, &lm, &config).unwrap();
        assert!(matches!(result.best_candidate(), Candidate::Str(s) if s == "Safe seed"));
    }

    // -- Round-robin --

    #[test]
    fn round_robin_updates_one_component() {
        let lm = constant_lm("Updated component text that is longer");
        let config = default_config(15);
        let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
            Ok(EvalResult { score: (candidate.len() as f64 / 150.0).min(1.0), side_info: SideInfo::new() })
        };
        let mut seed = HashMap::new();
        seed.insert("comp_a".into(), "Short A".into());
        seed.insert("comp_b".into(), "Short B".into());
        let result = optimize_anything(Some(Candidate::Dict(seed)), &evaluator, "Improve both", None, &lm, &config).unwrap();
        assert!(result.candidates.len() >= 2);
        let c0 = &result.candidates[0];
        let c1 = &result.candidates[1];
        let changed: Vec<_> = c0.keys().filter(|k| c0.get(*k) != c1.get(*k)).collect();
        assert_eq!(changed.len(), 1);
    }

    // -- Misc invariants --

    #[test]
    fn val_subscores_keyed_by_zero() {
        let lm = CounterLm::new("C");
        let config = default_config(15);
        let result = optimize_anything(Some(Candidate::Str("S".into())), &length_evaluator(100.0), "Improve", None, &lm, &config).unwrap();
        for subscores in &result.val_subscores { assert!(subscores.contains_key(&0)); }
    }

    #[test]
    fn discovery_counts_monotonic() {
        let lm = CounterLm::new("C");
        let config = default_config(20);
        let result = optimize_anything(Some(Candidate::Str("S".into())), &length_evaluator(100.0), "Improve", None, &lm, &config).unwrap();
        for i in 1..result.discovery_eval_counts.len() {
            assert!(result.discovery_eval_counts[i] >= result.discovery_eval_counts[i - 1]);
        }
    }

    #[test]
    fn workgraph_role_optimization_pattern() {
        let lm = CounterLm::new("Optimized role description");
        let config = default_config(10);
        let evaluator = |candidate: &str| -> Result<EvalResult, GEPAError> {
            let score = (candidate.len() as f64 / 200.0).min(1.0);
            let mut si = SideInfo::new();
            si.insert("dimensions".into(), serde_json::json!({"clarity": score}));
            si.insert("notes".into(), serde_json::Value::String("Test".into()));
            Ok(EvalResult { score, side_info: si })
        };
        let result = optimize_anything(
            Some(Candidate::Str("A brief role that needs improvement".into())),
            &evaluator,
            "Optimize the 'Code Reviewer' role",
            Some("Mean reward: 0.45. Skills: python, code-review."),
            &lm,
            &config,
        ).unwrap();
        assert!(matches!(result.best_candidate(), Candidate::Str(s) if !s.is_empty()));
        assert!(result.best_score() >= result.val_aggregate_scores[0]);
    }

    // -- Utilities --

    #[test]
    fn extract_fenced_text_basic() {
        assert_eq!(extract_fenced_text("```\nHello world\n```"), Some("Hello world".into()));
    }
    #[test]
    fn extract_fenced_text_with_lang() {
        assert_eq!(extract_fenced_text("```python\nprint('hello')\n```"), Some("print('hello')".into()));
    }
    #[test]
    fn extract_fenced_text_with_surrounding() {
        assert_eq!(extract_fenced_text("Here:\n```\nContent\n```\nDone."), Some("Content".into()));
    }
    #[test]
    fn extract_fenced_text_no_fences() {
        assert_eq!(extract_fenced_text("just plain text"), None);
    }
    #[test]
    fn format_eval_feedback_empty() {
        assert!(format_eval_feedback(&SideInfo::new()).contains("no evaluation details"));
    }
    #[test]
    fn format_eval_feedback_with_entries() {
        let mut si = SideInfo::new();
        si.insert("quality".into(), serde_json::Value::String("good".into()));
        let result = format_eval_feedback(&si);
        assert!(result.contains("quality"));
        assert!(result.contains("good"));
    }
    #[test]
    fn seed_generation_prompt_includes_objective_and_background() {
        let p = build_seed_generation_prompt("Write a role", Some("ML context"));
        assert!(p.contains("Write a role"));
        assert!(p.contains("ML context"));
    }
    #[test]
    fn reflection_prompt_includes_all_parts() {
        let p = build_reflection_prompt("Current text", "Make better", Some("Context"), "# Example 1\n## length\n42");
        assert!(p.contains("Current text"));
        assert!(p.contains("Make better"));
        assert!(p.contains("Context"));
        assert!(p.contains("42"));
    }
}
