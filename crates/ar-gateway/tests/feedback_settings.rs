//! Startup validation in an isolated process.
use std::env;

#[tokio::test]
#[expect(clippy::tests_outside_test_module, reason = "integration test binary")]
async fn invalid_feedback_settings_fail_before_provider_setup() -> anyhow::Result<()> {
    env::remove_var("WEBHOOK_SECRET");
    for (name, raw) in [
        ("AR_FEEDBACK_SUPPRESSION", "always"),
        ("AR_FEEDBACK_SIMILARITY", "NaN"),
        ("AR_FEEDBACK_SIMILARITY", "1.1"),
        ("AR_FEEDBACK_SIMILARITY", "-0.1"),
        ("AR_FEEDBACK_MIN_MATCHES", "0"),
        ("AR_FEEDBACK_MIN_MATCHES", "x"),
        ("AR_FEEDBACK_MAX_AGE_DAYS", "0"),
        ("AR_FEEDBACK_MAX_AGE_DAYS", "-1"),
        ("AR_FEEDBACK_MAX_AGE_DAYS", "9223372036854775807"),
    ] {
        env::set_var(name, raw);
        let result = ar_gateway::run_from_env(ar_gateway::StartupOptions { bare: true }).await;
        env::remove_var(name);
        anyhow::ensure!(
            matches!(&result, Err(error) if error.to_string().contains(name)),
            "{name}={raw} produced {result:?}"
        );
    }
    Ok(())
}
