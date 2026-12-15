//! One test in its own binary to isolate changes to the startup environment.

extern crate alloc;

use alloc::sync::Arc;
use ar_llm::{
    testing::ScriptedProvider, CompleteRequest, CompleteResponse, Error, ModelTier, Router,
};
use std::{env, fs};

/// Cost of the token limit at one dollar per million input tokens.
const TOKEN_LIMIT_SPEND: f64 = 0.5;
/// Operator dollar limit.
const USD_LIMIT: f64 = 1.0;

#[tokio::test]
#[expect(
    clippy::tests_outside_test_module,
    reason = "This function is an entry point in a Cargo integration-test target"
)]
async fn review_budget_uses_startup_prices_and_operator_settings() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("prices.json");
    fs::write(&path, r#"{"completion-model":{"input":1}}"#)?;
    env::set_var("AR_PRICE_TABLE_PATH", &path);
    env::set_var("AR_REVIEW_COST_CAP_USD", "1");
    env::set_var("AR_REVIEW_COST_SOFT_FRACTION", "0.25");
    env::set_var("AR_REVIEW_TOKEN_CAP", "500000");
    env::remove_var("AR_AGENTIC_GENERATION_TURNS");
    anyhow::ensure!(ar_gateway::agentic_generation_turns() == 0);
    for (raw, expected) in [("0", 0), ("invalid", 0), ("3", 3)] {
        env::set_var("AR_AGENTIC_GENERATION_TURNS", raw);
        anyhow::ensure!(ar_gateway::agentic_generation_turns() == expected);
    }
    let provider =
        ScriptedProvider::with_responses([250_000, 250_000, 1_000_000].map(|input_tokens| {
            CompleteResponse {
                content: "ok".into(),
                input_tokens,
                output_tokens: 0,
            }
        }));
    let router =
        ar_gateway::with_review_defaults(Router::new().with(ModelTier::Cheap, Arc::new(provider)));
    fs::remove_file(path)?;

    let review = router.for_review(None, None);
    review
        .complete(ModelTier::Cheap, CompleteRequest::default())
        .await?;
    anyhow::ensure!(review.soft_exhausted());
    anyhow::ensure!(review.budget_error().is_none());
    review
        .complete(ModelTier::Cheap, CompleteRequest::default())
        .await?;
    anyhow::ensure!(matches!(
        review.budget_error(),
        Some(Error::BudgetExceeded {
            spent_usd: TOKEN_LIMIT_SPEND,
            cap_usd: None
        })
    ));

    let next = router.for_review(None, Some(2_000_000));
    next.complete(ModelTier::Cheap, CompleteRequest::default())
        .await?;
    anyhow::ensure!(matches!(
        next.budget_error(),
        Some(Error::BudgetExceeded {
            spent_usd: USD_LIMIT,
            cap_usd: Some(USD_LIMIT)
        })
    ));
    Ok(())
}
