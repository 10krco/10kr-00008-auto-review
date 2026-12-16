use crate::budget::{CostBudget, ReviewDefaults};
use crate::pricing::PriceTable;
use crate::types::{CompleteRequest, CompleteResponse, Error, LlmProvider, ModelTier};
use alloc::sync::Arc;
use std::collections::HashMap;
use tokio::sync::{Semaphore, SemaphorePermit};

/// Callback told the tier, provider base URL, model name, input tokens and
/// output tokens of every successful call.
type UsageCollector = Arc<dyn Fn(ModelTier, &str, &str, u32, u32) + Send + Sync>;

/// Maps `ModelTier` → provider instance.
///
/// Activities don't talk to providers directly — they ask the router for a
/// completion at a given tier, and the router routes. This makes swapping the
/// cheap-tier model from cloud to local a single config change.
#[derive(Clone, Default)]
pub struct Router {
    /// Spend shared by every clone in this review.
    budget: Option<Arc<CostBudget>>,
    /// Prices and limits to apply on the next review.
    defaults: ReviewDefaults,
    /// Process-wide cap on in-flight provider calls. Shared (never
    /// copied) across every clone of this router, including clones that
    /// add usage collectors, so the cap holds no matter how many agents a
    /// review fans out to. `None` means unlimited.
    inflight: Option<Arc<Semaphore>>,
    /// Provider serving each configured tier.
    providers: HashMap<ModelTier, Arc<dyn LlmProvider>>,
    /// Usage callback chain; `None` records nothing.
    usage_collector: Option<UsageCollector>,
}

impl Router {
    /// Wait for an in-flight slot when a limit is configured. The permit
    /// is RAII: dropping it (on success or error) frees the slot.
    async fn acquire_inflight(&self) -> Option<SemaphorePermit<'_>> {
        let semaphore = self.inflight.as_ref()?;
        // `acquire` only fails on a closed semaphore. The router never
        // closes it, but if that ever happened we proceed without a
        // permit rather than panic or fail the call.
        semaphore.acquire().await.ok()
    }

    /// The hard-limit result, including when a review ends on the call
    /// that used the last of the budget.
    #[inline]
    #[must_use = "handle exhausted budgets before publishing the review"]
    pub fn budget_error(&self) -> Option<Error> {
        self.budget.as_ref()?.error()
    }

    /// Run a completion on the provider configured for `tier`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoProvider`] when `tier` has no provider, or the
    /// provider's own error when the call fails. Returns [`Error::BudgetExceeded`]
    /// without dispatch when prior calls have exhausted this review's limit.
    #[inline]
    pub async fn complete(
        &self,
        tier: ModelTier,
        req: CompleteRequest,
    ) -> Result<CompleteResponse, Error> {
        // Resolve the provider first so configuration errors return at
        // once instead of queueing behind the in-flight limit.
        let provider = self.provider(tier)?;
        let _permit = self.acquire_inflight().await;
        if let Some(error) = self.budget_error() {
            return Err(error);
        }
        let resp = provider.complete(req).await?;
        self.record_usage(&**provider, tier, resp.input_tokens, resp.output_tokens);
        Ok(resp)
    }

    /// Embed `texts` on the provider configured for `tier`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoProvider`] when `tier` has no provider, or the
    /// provider's own error when the call fails. Returns [`Error::BudgetExceeded`]
    /// without dispatch when prior calls have exhausted this review's limit.
    #[inline]
    pub async fn embed(&self, tier: ModelTier, texts: &[String]) -> Result<Vec<Vec<f32>>, Error> {
        let provider = self.provider(tier)?;
        let _permit = self.acquire_inflight().await;
        if let Some(error) = self.budget_error() {
            return Err(error);
        }
        let (vectors, input_tokens, output_tokens) = provider.embed_with_usage(texts).await?;
        self.record_usage(&**provider, tier, input_tokens, output_tokens);
        Ok(vectors)
    }

    /// Begin a review with fresh spend counters. Unspecified limits inherit
    /// this router’s effective limits, even on an already scoped router.
    #[inline]
    #[must_use = "use the returned router for the review"]
    pub fn for_review(&self, repo_cost_cap_usd: Option<f64>, repo_token_cap: Option<u64>) -> Self {
        let cost_cap_usd = repo_cost_cap_usd.or(self.defaults.cost_cap_usd);
        let token_cap = repo_token_cap.or(self.defaults.token_cap);
        if cost_cap_usd.is_none() && token_cap.is_none() {
            return self.clone();
        }
        self.clone().with_budget(Arc::new(CostBudget::new(
            Arc::clone(&self.defaults.prices),
            cost_cap_usd,
            token_cap,
            self.defaults.soft_fraction,
        )))
    }

    #[inline]
    #[must_use = "an empty router routes nothing until providers are added"]
    pub fn new() -> Self {
        Self::default()
    }

    /// Price table used to report the review's cost.
    #[inline]
    #[must_use = "consult this table for review cost estimates"]
    pub fn prices(&self) -> &PriceTable {
        &self.defaults.prices
    }

    /// The provider configured for `tier`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoProvider`] when `tier` has no provider.
    #[inline]
    pub fn provider(&self, tier: ModelTier) -> Result<&Arc<dyn LlmProvider>, Error> {
        self.providers.get(&tier).ok_or(Error::NoProvider(tier))
    }

    /// Report one successful call to the usage collector, if any.
    fn record_usage(
        &self,
        provider: &dyn LlmProvider,
        tier: ModelTier,
        input_tokens: u32,
        output_tokens: u32,
    ) {
        if self.budget.is_none() && self.usage_collector.is_none() {
            return;
        }
        let provider_base_url = provider.provider_base_url();
        let model_name = provider.provider_model_name(tier);
        if let Some(budget) = self.budget.as_ref() {
            budget.record(
                tier,
                &provider_base_url,
                &model_name,
                input_tokens,
                output_tokens,
            );
        }
        if let Some(collector) = self.usage_collector.as_ref() {
            collector(
                tier,
                &provider_base_url,
                &model_name,
                input_tokens,
                output_tokens,
            );
        }
    }

    /// Whether exploration should stop and remaining calls focus on a verdict.
    #[inline]
    #[must_use = "check the soft limit before continuing exploration"]
    pub fn soft_exhausted(&self) -> bool {
        self.budget
            .as_ref()
            .is_some_and(|budget| budget.soft_exhausted())
    }

    #[inline]
    #[must_use = "the builder returns the configured router; dropping it discards the provider"]
    pub fn with(mut self, tier: ModelTier, provider: Arc<dyn LlmProvider>) -> Self {
        self.providers.insert(tier, provider);
        self
    }

    /// Attach an existing budget to share spend across agents.
    #[inline]
    #[must_use = "the returned router enforces the supplied budget"]
    pub fn with_budget(mut self, budget: Arc<CostBudget>) -> Self {
        self.defaults = budget.defaults();
        self.budget = Some(budget);
        self
    }

    /// Cap the number of simultaneous provider calls (`complete` and
    /// `embed`, across all tiers) made through this router and every
    /// clone of it. `0` is clamped to `1` so a zero setting can never
    /// deadlock, and values above `Semaphore::MAX_PERMITS` are clamped
    /// down to it so an oversized setting cannot panic.
    #[inline]
    #[must_use = "the builder returns the configured router; dropping it discards the limit"]
    pub fn with_inflight_limit(mut self, n: usize) -> Self {
        self.inflight = Some(Arc::new(Semaphore::new(n.clamp(1, Semaphore::MAX_PERMITS))));
        self
    }

    /// Configure pricing and per-review defaults without limiting unrelated calls.
    #[inline]
    #[must_use = "the returned router carries the review defaults"]
    pub fn with_review_defaults(
        mut self,
        prices: PriceTable,
        cost_cap_usd: Option<f64>,
        token_cap: Option<u64>,
        soft_fraction: f64,
    ) -> Self {
        self.budget = None;
        self.defaults = ReviewDefaults {
            cost_cap_usd,
            prices: Arc::new(prices),
            soft_fraction,
            token_cap,
        };
        self
    }

    #[inline]
    #[must_use = "the builder returns the configured router; dropping it discards the collector"]
    pub fn with_usage_collector<F>(mut self, collector: F) -> Self
    where
        F: Fn(ModelTier, &str, &str, u32, u32) + Send + Sync + 'static,
    {
        let added = Arc::new(collector);
        self.usage_collector = match self.usage_collector {
            Some(existing) => Some(Arc::new(
                move |tier, provider_base_url, model_name, input_tokens, output_tokens| {
                    existing(
                        tier,
                        provider_base_url,
                        model_name,
                        input_tokens,
                        output_tokens,
                    );
                    added(
                        tier,
                        provider_base_url,
                        model_name,
                        input_tokens,
                        output_tokens,
                    );
                },
            )),
            None => Some(added),
        };
        self
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests unwrap call and join results so an unexpected error or a panicked task fails \
              the test at that line"
)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "each provider fake sits next to the tests that use it, so a reader sees the fake \
              and its tests together instead of every type hoisted above every test"
)]
mod tests {
    use super::*;
    use crate::types::{CompleteRequest, CompleteResponse, Message};
    use async_trait::async_trait;
    use core::iter;
    use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use core::time::Duration;
    use std::io::sink;
    use tokio::sync::Notify;
    use tokio::task::yield_now;
    use tokio::time::{sleep, timeout};
    use tracing::subscriber::set_default;

    const UNPRICED_COST: f64 = 0.0;
    const REVIEW_LIMIT: f64 = 1.75;
    const EMBEDDING_COST: f64 = 0.01;

    struct CountingProvider {
        label: &'static str,
        calls: AtomicU32,
    }

    #[async_trait]
    impl LlmProvider for CountingProvider {
        async fn complete(&self, _req: CompleteRequest) -> Result<CompleteResponse, Error> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(CompleteResponse {
                content: self.label.into(),
                input_tokens: 0,
                output_tokens: 0,
            })
        }
    }

    #[tokio::test]
    async fn completion_only_provider_rejects_embeddings_without_dispatch() {
        let provider = CountingProvider {
            label: "completion only",
            calls: AtomicU32::new(0),
        };
        let texts = ["a".to_owned(), "b".to_owned()];
        assert_eq!(provider.provider_base_url(), "");
        assert!(matches!(
            provider.embed(&texts).await,
            Err(Error::Unsupported)
        ));
        assert!(matches!(
            provider.embed_with_usage(&texts).await,
            Err(Error::Unsupported)
        ));
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    #[expect(
        clippy::min_ident_chars,
        reason = "`r` is read by the assertions below; renaming it would edit those assertion \
                  lines, which this lint-only change leaves untouched"
    )]
    #[expect(
        clippy::shadow_unrelated,
        reason = "the second `r` is read by an assertion below; renaming it would edit that \
                  assertion line, which this lint-only change leaves untouched"
    )]
    async fn router_dispatches_by_tier() {
        let cheap = Arc::new(CountingProvider {
            label: "cheap",
            calls: AtomicU32::new(0),
        });
        let reasoning = Arc::new(CountingProvider {
            label: "reasoning",
            calls: AtomicU32::new(0),
        });
        let router = Router::new()
            .with(ModelTier::Cheap, Arc::<CountingProvider>::clone(&cheap))
            .with(
                ModelTier::Reasoning,
                Arc::<CountingProvider>::clone(&reasoning),
            );

        let r = router
            .complete(
                ModelTier::Cheap,
                CompleteRequest {
                    messages: vec![Message::user("x")],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(r.content, "cheap");

        let r = router
            .complete(
                ModelTier::Reasoning,
                CompleteRequest {
                    messages: vec![Message::user("x")],
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(r.content, "reasoning");

        assert_eq!(cheap.calls.load(Ordering::SeqCst), 1);
        assert_eq!(reasoning.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn reaching_token_cap_stops_calls_across_review_clones() {
        use crate::testing::ScriptedProvider;

        let provider = Arc::new(ScriptedProvider::with_responses([CompleteResponse {
            content: "ok".into(),
            input_tokens: 7,
            output_tokens: 3,
        }]));
        let review = Router::new()
            .with(ModelTier::Cheap, Arc::<ScriptedProvider>::clone(&provider))
            .for_review(None, Some(10));
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        let result = review.clone().complete(ModelTier::Cheap, req()).await;
        assert_eq!(provider.call_count(), 1, "cap must stop provider dispatch");
        assert!(matches!(
            result,
            Err(Error::BudgetExceeded {
                cap_usd: None,
                spent_usd: UNPRICED_COST
            })
        ));
    }

    #[test]
    fn review_prices_charge_embedding_rates_only_when_available_and_applicable() {
        const STANDARD: f64 = 2.0;
        const EMBEDDING: f64 = 2.5;
        let prices = serde_json::from_str(
            r#"{"shared":{"input":2,"output":4,"embedding":3},"legacy":{"input":2,"output":4}}"#,
        )
        .unwrap();
        let review = Router::new()
            .with_review_defaults(prices, Some(REVIEW_LIMIT), None, 0.5)
            .for_review(None, None);
        let estimate = |tier, model| {
            review
                .prices()
                .estimate_call_usd(tier, "", model, 500_000, 250_000)
        };
        assert_eq!(estimate(ModelTier::Embedding, "shared"), Some(EMBEDDING));
        assert_eq!(estimate(ModelTier::Reasoning, "shared"), Some(STANDARD));
        assert_eq!(estimate(ModelTier::Embedding, "legacy"), Some(STANDARD));
    }

    #[tokio::test]
    async fn penny_charges_reach_the_soft_and_hard_dollar_limits() {
        use crate::testing::ScriptedProvider;
        const DOLLAR: f64 = 1.0;
        const CENTS_PER_DOLLAR: usize = 100;
        let prices = serde_json::from_str(r#"{"completion-model":{"input":1}}"#).unwrap();
        let provider = ScriptedProvider::with_responses(iter::repeat_n(
            CompleteResponse {
                content: "ok".into(),
                input_tokens: 10_000,
                output_tokens: 0,
            },
            CENTS_PER_DOLLAR,
        ));
        let review = Router::new()
            .with(ModelTier::Cheap, Arc::new(provider))
            .with_review_defaults(prices, Some(DOLLAR), None, 0.5)
            .for_review(None, None);
        for cents in 0..CENTS_PER_DOLLAR {
            assert_eq!(review.soft_exhausted(), cents >= 50, "after {cents} cents");
            review.complete(ModelTier::Cheap, req()).await.unwrap();
        }
        assert!(matches!(
            review.budget_error(),
            Some(Error::BudgetExceeded {
                cap_usd: Some(DOLLAR),
                spent_usd: DOLLAR
            })
        ));
    }

    #[tokio::test]
    async fn accumulated_decimal_charges_reach_the_dollar_limit() {
        const CAP: f64 = 0.07;
        use crate::testing::ScriptedProvider;
        let prices = serde_json::from_str(r#"{"completion-model":{"input":5}}"#).unwrap();
        let provider = Arc::new(ScriptedProvider::with_responses([2_000, 12_000].map(
            |input_tokens| CompleteResponse {
                content: "ok".into(),
                input_tokens,
                output_tokens: 0,
            },
        )));
        let review = Router::new()
            .with(ModelTier::Cheap, Arc::<ScriptedProvider>::clone(&provider))
            .with_review_defaults(prices, Some(CAP), None, 0.6)
            .for_review(None, None);
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        let result = review.complete(ModelTier::Cheap, req()).await;
        assert_eq!(
            provider.call_count(),
            2,
            "a cent plus six cents reaches the seven-cent cap"
        );
        assert!(matches!(
            result,
            Err(Error::BudgetExceeded {
                cap_usd: Some(_),
                spent_usd
            }) if spent_usd > UNPRICED_COST
        ));
    }

    #[tokio::test]
    async fn review_defaults_price_both_sides_and_keep_the_unoverridden_cap() {
        use crate::testing::ScriptedProvider;
        let prices =
            serde_json::from_str(r#"{"completion-model":{"input":2,"output":3}}"#).unwrap();
        let provider = Arc::new(ScriptedProvider::with_responses([CompleteResponse {
            content: "ok".into(),
            input_tokens: 500_000,
            output_tokens: 250_000,
        }]));
        let router = Router::new()
            .with(
                ModelTier::Reasoning,
                Arc::<ScriptedProvider>::clone(&provider),
            )
            .with_review_defaults(prices, Some(REVIEW_LIMIT), Some(1), 0.6);
        let review = router.for_review(None, Some(1_000_000));
        review.complete(ModelTier::Reasoning, req()).await.unwrap();
        assert!(matches!(
            review.budget_error(),
            Some(Error::BudgetExceeded {
                cap_usd: Some(REVIEW_LIMIT),
                spent_usd: REVIEW_LIMIT
            })
        ));
        assert!(router.for_review(None, None).budget_error().is_none());
    }

    #[tokio::test]
    async fn soft_limit_allows_a_verdict_until_the_hard_cap() {
        use crate::testing::ScriptedProvider;
        let provider = Arc::new(ScriptedProvider::with_responses([6, 4].map(
            |input_tokens| CompleteResponse {
                content: "ok".into(),
                input_tokens,
                output_tokens: 0,
            },
        )));
        let review = Router::new()
            .with(ModelTier::Cheap, provider)
            .for_review(None, Some(10));
        assert!(!review.soft_exhausted());
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        assert!(
            review.soft_exhausted(),
            "must signal soft exhaustion at 60%"
        );
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        assert!(review.budget_error().is_some());
    }

    #[tokio::test]
    async fn decimal_token_soft_limit_is_inclusive() {
        use crate::pricing::default_openai_price_table;
        use crate::testing::ScriptedProvider;
        let provider = Arc::new(ScriptedProvider::with_responses([54_999, 1].map(
            |input_tokens| CompleteResponse {
                content: "ok".into(),
                input_tokens,
                output_tokens: 0,
            },
        )));
        let review = Router::new()
            .with(ModelTier::Cheap, provider)
            .with_review_defaults(default_openai_price_table(), None, Some(100_000), 0.55)
            .for_review(None, None);
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        assert!(!review.soft_exhausted());
        review.complete(ModelTier::Cheap, req()).await.unwrap();
        assert!(review.soft_exhausted(), "55,000 tokens reaches 55%");
        assert!(review.budget_error().is_none());
    }

    struct EmbeddingProvider(AtomicU32);

    #[async_trait]
    impl LlmProvider for EmbeddingProvider {
        async fn complete(&self, _req: CompleteRequest) -> Result<CompleteResponse, Error> {
            Err(Error::Unsupported)
        }

        async fn embed_with_usage(
            &self,
            _texts: &[String],
        ) -> Result<(Vec<Vec<f32>>, u32, u32), Error> {
            self.0.fetch_add(1, Ordering::SeqCst);
            yield_now().await;
            Ok((vec![vec![1.0]], 500_000, 0))
        }

        fn embedding_model_name(&self) -> String {
            "text-embedding-3-small".to_owned()
        }
    }

    #[tokio::test]
    async fn queued_embedding_rechecks_the_budget_after_acquiring_its_permit() {
        let provider = Arc::new(EmbeddingProvider(AtomicU32::new(0)));
        let review = Router::new()
            .with(
                ModelTier::Embedding,
                Arc::<EmbeddingProvider>::clone(&provider),
            )
            .with_inflight_limit(1)
            .for_review(Some(EMBEDDING_COST), None);
        let texts = ["text".to_owned()];
        let (first, queued) = tokio::join!(
            biased;
            review.embed(ModelTier::Embedding, &texts),
            review.embed(ModelTier::Embedding, &texts),
        );
        first.unwrap();
        assert_eq!(provider.0.load(Ordering::SeqCst), 1);
        assert!(matches!(
            queued,
            Err(Error::BudgetExceeded {
                cap_usd: Some(EMBEDDING_COST),
                spent_usd: EMBEDDING_COST
            })
        ));
    }

    #[tokio::test]
    async fn unknown_model_warns_once_per_review_and_still_spends_tokens() {
        use crate::testing::ScriptedProvider;
        let warnings = Arc::new(AtomicU32::new(0));
        let count = Arc::clone(&warnings);
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || {
                count.fetch_add(1, Ordering::SeqCst);
                sink()
            })
            .finish();
        let _guard = set_default(subscriber);
        let provider = Arc::new(ScriptedProvider::with_responses([1, 1, 1, 1].map(
            |input_tokens| CompleteResponse {
                content: "ok".into(),
                input_tokens,
                output_tokens: 0,
            },
        )));
        let router = Router::new().with(ModelTier::Cheap, provider);
        for expected in 1..=2 {
            let review = router.for_review(Some(REVIEW_LIMIT), Some(2));
            review.complete(ModelTier::Cheap, req()).await.unwrap();
            review
                .clone()
                .complete(ModelTier::Cheap, req())
                .await
                .unwrap();
            assert!(matches!(
                review.budget_error(),
                Some(Error::BudgetExceeded {
                    spent_usd: UNPRICED_COST,
                    cap_usd: None
                })
            ));
            assert_eq!(warnings.load(Ordering::SeqCst), expected);
        }
    }

    #[tokio::test]
    async fn starting_another_review_resets_spend_and_preserves_the_limit() {
        use crate::testing::ScriptedProvider;
        let provider = Arc::new(ScriptedProvider::with_responses([1, 1].map(
            |input_tokens| CompleteResponse {
                content: "ok".into(),
                input_tokens,
                output_tokens: 0,
            },
        )));
        let first = Router::new()
            .with(ModelTier::Cheap, provider)
            .for_review(None, Some(1));
        first.complete(ModelTier::Cheap, req()).await.unwrap();
        let next = first.for_review(None, None);
        next.complete(ModelTier::Cheap, req()).await.unwrap();
        assert!(next.budget_error().is_some());
        assert!(first.budget_error().is_some());
    }

    #[tokio::test]
    async fn router_errors_when_tier_unconfigured() {
        let router = Router::new();
        let err = router
            .complete(
                ModelTier::Cheap,
                CompleteRequest {
                    messages: vec![Message::user("x")],
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::NoProvider(ModelTier::Cheap)));
    }

    /// Records the peak number of simultaneous `complete`/`embed` calls.
    #[derive(Default)]
    struct PeakProvider {
        in_flight: AtomicUsize,
        peak: AtomicUsize,
    }

    impl PeakProvider {
        async fn enter_and_park(&self) {
            let now = self
                .in_flight
                .fetch_add(1, Ordering::SeqCst)
                .saturating_add(1);
            self.peak.fetch_max(now, Ordering::SeqCst);
            sleep(Duration::from_millis(20)).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl LlmProvider for PeakProvider {
        async fn complete(&self, _req: CompleteRequest) -> Result<CompleteResponse, Error> {
            self.enter_and_park().await;
            Ok(CompleteResponse {
                content: "ok".into(),
                input_tokens: 0,
                output_tokens: 0,
            })
        }

        async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, Error> {
            self.enter_and_park().await;
            Ok(texts.iter().map(|_| vec![0.0]).collect())
        }
    }

    fn req() -> CompleteRequest {
        CompleteRequest {
            messages: vec![Message::user("x")],
            ..Default::default()
        }
    }

    #[derive(Clone, Copy)]
    enum Call {
        Complete,
        Embed,
    }

    fn peak_router(provider: &Arc<PeakProvider>) -> Router {
        Router::new()
            .with(ModelTier::Cheap, Arc::<PeakProvider>::clone(provider))
            .with(ModelTier::Embedding, Arc::<PeakProvider>::clone(provider))
    }

    /// Runs `tasks` concurrent calls through clones of `router`, asserts
    /// every call succeeded, and returns the provider's peak concurrency.
    async fn run_fan_out(
        router: Router,
        provider: Arc<PeakProvider>,
        tasks: usize,
        call: Call,
    ) -> usize {
        let handles: Vec<_> = iter::repeat_with(|| {
            let task_router = router.clone();
            tokio::spawn(async move {
                match call {
                    Call::Complete => task_router
                        .complete(ModelTier::Cheap, req())
                        .await
                        .map(|_| ()),
                    Call::Embed => task_router
                        .embed(ModelTier::Embedding, &["t".to_owned()])
                        .await
                        .map(|_| ()),
                }
            })
        })
        .take(tasks)
        .collect();
        for handle in handles {
            handle.await.unwrap().unwrap();
        }
        provider.peak.load(Ordering::SeqCst)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn inflight_limit_caps_concurrent_complete_calls() {
        let n = 2;
        let provider = Arc::new(PeakProvider::default());
        let router = peak_router(&provider).with_inflight_limit(n);
        let peak = run_fan_out(router, provider, 3 * n, Call::Complete).await;
        assert!(peak <= n, "peak {peak} exceeded limit {n}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn inflight_limit_caps_concurrent_embed_calls() {
        let n = 2;
        let provider = Arc::new(PeakProvider::default());
        let router = peak_router(&provider).with_inflight_limit(n);
        let peak = run_fan_out(router, provider, 3 * n, Call::Embed).await;
        assert!(peak <= n, "peak {peak} exceeded limit {n}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn router_without_limit_is_unbounded() {
        let n = 2;
        let provider = Arc::new(PeakProvider::default());
        let peak = run_fan_out(peak_router(&provider), provider, 3 * n, Call::Complete).await;
        assert!(peak > n, "expected unlimited fan-out above {n}, got {peak}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[expect(
        clippy::min_ident_chars,
        reason = "`a` and `b` are read by the assertion below; renaming them would edit that \
                  assertion line, which this lint-only change leaves untouched"
    )]
    #[expect(
        clippy::panic,
        reason = "the let-else fails the test when either router lacks the semaphore"
    )]
    async fn collector_clone_shares_the_inflight_semaphore() {
        let n = 2;
        let provider = Arc::new(PeakProvider::default());
        let original = peak_router(&provider).with_inflight_limit(n);
        let augmented = original
            .clone()
            .with_usage_collector(|_, _, _, _, _| {})
            .with(ModelTier::Reasoning, Arc::<PeakProvider>::clone(&provider));
        let (Some(a), Some(b)) = (original.inflight.as_ref(), augmented.inflight.as_ref()) else {
            panic!("both routers should carry the in-flight semaphore");
        };
        assert!(Arc::ptr_eq(a, b));

        let handles: Vec<_> = (0..3 * n)
            .map(|i| {
                let router = if i.is_multiple_of(2) {
                    original.clone()
                } else {
                    augmented.clone()
                };
                tokio::spawn(async move { router.complete(ModelTier::Cheap, req()).await })
            })
            .collect();
        for handle in handles {
            handle.await.unwrap().unwrap();
        }
        let peak = provider.peak.load(Ordering::SeqCst);
        assert!(peak <= n, "peak {peak} exceeded limit {n}");
    }

    #[tokio::test]
    async fn inflight_limit_zero_clamps_to_one() {
        let provider = Arc::new(PeakProvider::default());
        let router = peak_router(&provider).with_inflight_limit(0);
        let result = timeout(
            Duration::from_secs(5),
            router.complete(ModelTier::Cheap, req()),
        )
        .await;
        assert!(matches!(result, Ok(Ok(_))));
    }

    #[tokio::test]
    #[expect(
        clippy::assertions_on_result_states,
        reason = "the assertion below checks only that an oversized limit does not fail the \
                  call; it stays unedited in this lint-only change"
    )]
    async fn inflight_limit_above_max_permits_clamps_instead_of_panicking() {
        let provider = Arc::new(PeakProvider::default());
        let router = peak_router(&provider).with_inflight_limit(usize::MAX);
        let result = router.complete(ModelTier::Cheap, req()).await;
        assert!(result.is_ok());
    }

    /// Parks inside `complete` until released, holding the router permit.
    struct ParkedProvider {
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }

    #[async_trait]
    impl LlmProvider for ParkedProvider {
        async fn complete(&self, _req: CompleteRequest) -> Result<CompleteResponse, Error> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(CompleteResponse {
                content: "parked".into(),
                input_tokens: 0,
                output_tokens: 0,
            })
        }
    }

    #[tokio::test]
    async fn no_provider_error_does_not_wait_for_a_permit() {
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let router = Router::new()
            .with(
                ModelTier::Reasoning,
                Arc::new(ParkedProvider {
                    entered: Arc::clone(&entered),
                    release: Arc::clone(&release),
                }),
            )
            .with_inflight_limit(1);

        let holder = {
            let holder_router = router.clone();
            tokio::spawn(async move { holder_router.complete(ModelTier::Reasoning, req()).await })
        };
        entered.notified().await;

        let result = timeout(
            Duration::from_millis(100),
            router.complete(ModelTier::Cheap, req()),
        )
        .await;
        assert!(matches!(
            result,
            Ok(Err(Error::NoProvider(ModelTier::Cheap)))
        ));

        release.notify_one();
        holder.await.unwrap().unwrap();
    }
}
