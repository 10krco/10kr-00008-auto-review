//! Read a single consistent snapshot without opening a write-capable gateway store.
use crate::cli::{OutcomeProvider, StatsArgs};
use alloc::collections::BTreeMap;
use anyhow::{Context as _, Result};
use serde_json::{json, Value};
use sqlx::{sqlite::SqliteConnectOptions, Connection as _, SqliteConnection};
use std::io::{stdout, Write as _};
use std::path::Path;

/// Aggregate row from either findings or feedback.
#[derive(sqlx::FromRow)]
struct Group {
    /// Finding category.
    category: String,
    /// Whether the verdict applies to a merged PR.
    merged: bool,
    /// Negative reactions.
    negative: i64,
    /// Current verdict.
    outcome: String,
    /// Positive reactions.
    positive: i64,
    /// Rows in the group.
    quantity: i64,
    /// Finding severity.
    severity: String,
    /// Present only on feedback rows.
    verb: Option<String>,
}

/// Counts for one merged, evaluated cohort.
#[derive(Default)]
struct Rate {
    /// Total addressed.
    addressed: f64,
    /// Total with known verdicts.
    evaluated: f64,
}

/// Apply the same selection to runs and their findings.
struct Selection<'args> {
    /// First included Unix second.
    cutoff: i64,
    /// Repository namespace.
    owner: Option<&'args str>,
    /// Host kind.
    provider: Option<&'args str>,
    /// Repository name.
    repo: Option<&'args str>,
}

#[expect(
    clippy::float_arithmetic,
    reason = "reporting fractions and USD requires floating-point arithmetic"
)]
impl Rate {
    #[expect(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        reason = "SQLite counts fit exactly for practical review volumes"
    )]
    /// Include the findings from one SQL group.
    fn add(&mut self, addressed: bool, quantity: i64) {
        self.evaluated += quantity as f64;
        if addressed {
            self.addressed += quantity as f64;
        }
    }

    /// Spread all review costs over addressed findings.
    fn cost(&self, total: f64) -> f64 {
        if self.addressed > 0.0 {
            total / self.addressed
        } else {
            0.0
        }
    }

    /// Fraction addressed, or zero without observations.
    fn value(&self) -> f64 {
        if self.evaluated > 0.0 {
            self.addressed / self.evaluated
        } else {
            0.0
        }
    }
}

impl Selection<'_> {
    /// Count feedback separately so multiple replies cannot multiply a finding.
    /// A merge applies to every finding, including legacy feedback rows
    /// that only have a merge observation on another run of the same PR.
    async fn groups(&self, db: &mut SqliteConnection) -> Result<Vec<Group>> {
        Ok(sqlx::query_as(
            "WITH runs AS (
                SELECT provider,owner,repo,pr_number,review_id FROM review_runs
                WHERE posted_at >= ?1 AND (?2 IS NULL OR provider=?2)
                  AND (?3 IS NULL OR (owner=?3 COLLATE NOCASE AND repo=?4 COLLATE NOCASE))
             ), prs AS (
                SELECT DISTINCT provider,owner,repo,pr_number FROM runs
             ), merged_prs AS (
                SELECT provider,owner,repo,pr_number,
                       COALESCE(MAX(CASE WHEN observed_state='merged' THEN observed_head END),
                                MAX(CASE WHEN pr_state_at_eval='merged' THEN final_head_sha END)) AS head
                FROM prs JOIN review_findings USING(provider,owner,repo,pr_number)
                WHERE observed_state='merged' OR pr_state_at_eval='merged'
                GROUP BY provider,owner,repo,pr_number
             ), selected AS (
                SELECT f.finding_id, f.review_id, f.outcome, f.severity, f.category,
                       m.pr_number IS NOT NULL AND (
                           f.outcome_source IS 'feedback' OR m.head IS NULL OR f.final_head_sha IS m.head
                       ) AS merged,
                       f.reactions_positive, f.reactions_negative
                FROM runs JOIN review_findings f USING(provider,owner,repo,pr_number,review_id)
                LEFT JOIN merged_prs m USING(provider,owner,repo,pr_number)
             )
             SELECT NULL AS verb, outcome, severity, category, merged, COUNT(*) AS quantity,
                    SUM(reactions_positive) AS positive,SUM(reactions_negative) AS negative
               FROM selected GROUP BY outcome,severity,category,merged
             UNION ALL
             SELECT verb,'','','',0,COUNT(*),0,0 FROM selected JOIN finding_feedback
               USING(finding_id,review_id) GROUP BY verb"
        )
        .bind(self.cutoff)
        .bind(self.provider)
        .bind(self.owner)
        .bind(self.repo)
        .fetch_all(db).await?)
    }

    /// Rank costs and finding counts independently. SQLite integer division
    /// picks the middle pair and the nearest rank at the 95th percentile.
    async fn report(&self, db: &mut SqliteConnection) -> Result<Value> {
        let (reviews, posted, mean, median, total, average, p95): (i64, i64, f64, f64, f64, f64, f64) =
            sqlx::query_as(
                "WITH ranked AS (
                   SELECT findings_posted, cost_usd, COUNT(*) OVER () AS n,
                          ROW_NUMBER() OVER (ORDER BY findings_posted) AS volume_rank,
                          ROW_NUMBER() OVER (ORDER BY cost_usd) AS cost_rank
                   FROM review_runs WHERE posted_at >= ?1 AND (?2 IS NULL OR provider=?2)
                     AND (?3 IS NULL OR (owner=?3 COLLATE NOCASE AND repo=?4 COLLATE NOCASE))
                 )
                 SELECT COUNT(*), COALESCE(SUM(findings_posted),0), COALESCE(AVG(findings_posted),0.0),
                        COALESCE(AVG(findings_posted) FILTER (WHERE volume_rank IN ((n+1)/2,(n+2)/2)),0.0),
                        TOTAL(cost_usd), COALESCE(AVG(cost_usd),0.0),
                        COALESCE(MAX(cost_usd) FILTER (WHERE cost_rank=(95*n+99)/100),0.0)
                 FROM ranked"
            )
            .bind(self.cutoff)
            .bind(self.provider)
            .bind(self.owner)
            .bind(self.repo)
            .fetch_one(&mut *db).await?;
        let mut outcomes = BTreeMap::<String, i64>::new();
        let mut feedback = BTreeMap::<String, i64>::new();
        let mut overall = Rate::default();
        let mut severity = BTreeMap::<String, Rate>::new();
        let mut category = BTreeMap::<String, Rate>::new();
        let mut positive: i64 = 0;
        let mut negative: i64 = 0;
        for group in self.groups(db).await? {
            if let Some(verb) = group.verb {
                feedback.insert(verb, group.quantity);
                continue;
            }
            positive = positive.saturating_add(group.positive);
            negative = negative.saturating_add(group.negative);
            if group.merged && !matches!(group.outcome.as_str(), "pending" | "unknown") {
                let addressed = group.outcome == "addressed";
                overall.add(addressed, group.quantity);
                severity
                    .entry(group.severity)
                    .or_default()
                    .add(addressed, group.quantity);
                category
                    .entry(group.category)
                    .or_default()
                    .add(addressed, group.quantity);
            }
            let count = outcomes.entry(group.outcome).or_default();
            *count = count.saturating_add(group.quantity);
        }
        Ok(json!({
            "reviews": reviews,
            "findings_posted": posted,
            "findings_per_review": {"mean": mean, "median": median},
            "addressed_rate": {
                "overall": overall.value(),
                "by_severity": rates(severity),
                "by_category": rates(category)
            },
            "outcomes": outcomes,
            "feedback": feedback,
            "reactions": {"positive": positive, "negative": negative},
            "cost_usd": {
                "total": total, "mean": average, "p95": p95,
                "per_addressed_finding": overall.cost(total)
            }
        }))
    }
}

/// Map groups to their observed fractions.
fn rates(groups: BTreeMap<String, Rate>) -> BTreeMap<String, f64> {
    groups
        .into_iter()
        .map(|(key, rate)| (key, rate.value()))
        .collect()
}

/// Report reviews including runs that posted no findings.
pub async fn run(args: StatsArgs) -> Result<()> {
    let path = match args.findings_db {
        Some(path) => path,
        None => ar_gateway::findings_path()?.context("stats requires persistent findings")?,
    };
    anyhow::ensure!(
        path != Path::new(":memory:"),
        "stats requires persistent findings"
    );
    let options = SqliteConnectOptions::new().filename(&path).read_only(true);
    let mut db = SqliteConnection::connect_with(&options)
        .await
        .with_context(|| format!("open findings database at {}", path.display()))?;
    let mut tx = db.begin().await?;
    let now: i64 = sqlx::query_scalar("SELECT unixepoch()")
        .fetch_one(&mut *tx)
        .await?;
    let selection = Selection {
        cutoff: args.since.map_or(i64::MIN, |age| now.saturating_sub(age)),
        provider: args.provider.map(|host| match host {
            OutcomeProvider::Forgejo => "forgejo",
            OutcomeProvider::Github => "github",
        }),
        owner: args.repo.as_ref().map(ar_index::RepoScope::owner),
        repo: args.repo.as_ref().map(ar_index::RepoScope::repo),
    };
    let report = selection.report(&mut tx).await?;
    tx.commit().await?;
    let mut out = stdout().lock();
    if args.json {
        writeln!(out, "{report}")?;
    } else {
        let fields = report.as_object().context("expected a stats object")?;
        for (field, value) in fields {
            writeln!(out, "{}: {value}", field.replace('_', " "))?;
        }
    }
    Ok(())
}
