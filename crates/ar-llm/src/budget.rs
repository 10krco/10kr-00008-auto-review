//! Limits shared by all LLM calls in a single review.

use crate::pricing::{default_openai_price_table, PriceTable};
use crate::types::{Error, ModelTier};
use alloc::sync::Arc;
use std::sync::{Mutex, Once, PoisonError};

/// Operator defaults are inert until a review starts. The table can be
/// shared across reviews, unlike the spend counters.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt uses shorthand for crate scope"
)]
#[derive(Clone)]
pub(crate) struct ReviewDefaults {
    /// Default spend limit for priced models.
    pub cost_cap_usd: Option<f64>,
    /// Price table shared by the budget and footer.
    pub prices: Arc<PriceTable>,
    /// Fraction of each cap reserved for exploration.
    pub soft_fraction: f64,
    /// Default token limit, including unpriced models.
    pub token_cap: Option<u64>,
}

impl Default for ReviewDefaults {
    fn default() -> Self {
        Self {
            cost_cap_usd: None,
            prices: Arc::new(default_openai_price_table()),
            soft_fraction: 0.6,
            token_cap: None,
        }
    }
}

/// Usage reported by successful calls. Calls already in flight can still
/// spend beyond the cap, since their token counts are known only on return.
#[derive(Default)]
struct Spend {
    /// Low-order bits carried to the next charge by compensated summation.
    correction: f64,
    /// Total input and output tokens, including unpriced calls.
    tokens: u64,
    /// Estimated cost from calls with known prices.
    usd: f64,
}

impl Spend {
    /// Keep rounding error bounded across many small calls. Allow for
    /// rounding in the decimal rates, multiplication and division, and
    /// the cap itself without treating zero spend as a positive charge.
    #[expect(
        clippy::float_arithmetic,
        reason = "compare estimated USD to within eight machine epsilons"
    )]
    fn reaches(&self, cap: f64) -> bool {
        self.usd >= cap || cap - self.usd <= self.usd * (8.0 * f64::EPSILON)
    }
}

/// Shared across a review's agents, independent of the process-wide
/// semaphore that limits simultaneous requests across reviews.
#[expect(
    clippy::module_name_repetitions,
    reason = "CostBudget is the public name for a review's token and USD limits"
)]
pub struct CostBudget {
    /// Effective limits and prices to carry forward for a fresh review.
    defaults: ReviewDefaults,
    /// Update both totals together without holding a lock across awaits.
    spend: Mutex<Spend>,
    /// Warn at most once across concurrently running agents.
    unknown_price: Once,
}

impl CostBudget {
    /// Apply these effective limits to the next review.
    pub(crate) fn defaults(&self) -> ReviewDefaults {
        self.defaults.clone()
    }

    /// Report which hard limit has been reached.
    pub(crate) fn error(&self) -> Option<Error> {
        let spend = self.spend.lock().unwrap_or_else(PoisonError::into_inner);
        let cap_usd = self.defaults.cost_cap_usd.filter(|cap| spend.reaches(*cap));
        (self
            .defaults
            .token_cap
            .is_some_and(|cap| spend.tokens >= cap)
            || cap_usd.is_some())
        .then_some(Error::BudgetExceeded {
            cap_usd,
            spent_usd: spend.usd,
        })
    }

    /// Track spending against either or both limits.
    #[inline]
    #[must_use = "attach the budget to a router to enforce it"]
    pub fn new(
        prices: impl Into<Arc<PriceTable>>,
        cap_usd: Option<f64>,
        token_cap: Option<u64>,
        soft_fraction: f64,
    ) -> Self {
        Self {
            defaults: ReviewDefaults {
                cost_cap_usd: cap_usd,
                prices: prices.into(),
                soft_fraction,
                token_cap,
            },
            spend: Mutex::default(),
            unknown_price: Once::new(),
        }
    }

    /// Charge one successful call before the router releases its permit.
    #[expect(
        clippy::float_arithmetic,
        reason = "USD estimates use per-million floating-point rates"
    )]
    pub(crate) fn record(
        &self,
        tier: ModelTier,
        base_url: &str,
        model: &str,
        input: u32,
        output: u32,
    ) {
        let estimate = self
            .defaults
            .prices
            .estimate_call_usd(tier, base_url, model, input, output);
        let mut spend = self.spend.lock().unwrap_or_else(PoisonError::into_inner);
        spend.tokens = spend
            .tokens
            .saturating_add(u64::from(input))
            .saturating_add(u64::from(output));
        if let Some(cost) = estimate.filter(|cost| !cost.is_sign_negative()) {
            let charge = cost - spend.correction;
            let total = spend.usd + charge;
            if total.is_finite() {
                spend.correction = (total - spend.usd) - charge;
            }
            spend.usd = total;
        } else {
            drop(spend);
            self.unknown_price.call_once(|| {
                tracing::warn!(
                    model,
                    "no price for model, only the token limit applies to its usage"
                );
            });
        }
    }

    /// True once either limit reaches its soft threshold. This is advisory,
    /// so agents may finish work before the hard cap.
    #[inline]
    #[must_use = "use the soft limit to decide whether to continue exploring"]
    #[expect(
        clippy::float_arithmetic,
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "fractions are approximate above 2^53 tokens, while the hard cap compares exact integers"
    )]
    pub fn soft_exhausted(&self) -> bool {
        let spend = self.spend.lock().unwrap_or_else(PoisonError::into_inner);
        self.defaults
            .token_cap
            .is_some_and(|cap| spend.tokens as f64 >= cap as f64 * self.defaults.soft_fraction)
            || self
                .defaults
                .cost_cap_usd
                .is_some_and(|cap| spend.reaches(cap * self.defaults.soft_fraction))
    }
}
