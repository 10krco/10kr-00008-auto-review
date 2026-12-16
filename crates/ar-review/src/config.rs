//! Repo-level `.auto_review.yaml` configuration.
//!
//! This module only parses config bodies. Runtime loading goes through
//! [`crate::trusted_files::load_repo_config_from_base`], which reads the
//! file from the pull request's base branch, never from the head checkout,
//! so a pull request cannot change how it is reviewed. Anything missing
//! falls back to defaults.

use crate::approval::ApprovalPolicy;
use crate::checks;
use crate::feedback::Policy;
use alloc::collections::BTreeMap;
use ar_llm::Router;
use ar_prompts::{FindingCategory, ReviewSeverity};
use core::fmt::Write as _;
use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use serde::de::Error as _;
use serde::{Deserialize, Serialize};

/// Allow-list of every top-level key the loader recognizes. Kept
/// in sync with [`RepoConfig`] manually — the contract test
/// `strict_allowlist_matches_struct_fields` in `config.rs` pins
/// the relationship.
const KNOWN_KEYS: &[&str] = &[
    "approval",
    "automatic_review",
    "enabled",
    "feedback_suppression",
    "github_automatic_review",
    "guideline_files",
    "guidelines",
    "ignored_paths",
    "linked_issues",
    "pr_metadata_check",
    "override_approvers",
    "path_instructions",
    "pre_merge_checks",
    "review",
    "review_agents",
];

/// Supported fields of the merge recommendation policy.
const KNOWN_APPROVAL_KEYS: &[&str] = &[
    "allowed_authors",
    "critical_paths",
    "exclude_authors",
    "max_changed_files",
    "max_changed_lines",
    "max_finding_severity",
    "mode",
];

/// Supported fields of a path-scoped guideline.
const KNOWN_PATH_INSTRUCTION_KEYS: &[&str] = &["instructions", "path"];
/// Runtime considers only the first 50 entries, including invalid ones.
const MAX_PATH_INSTRUCTIONS: usize = 50;

/// Allow-list of the keys inside a `pr_metadata_check` mapping.
const KNOWN_PR_METADATA_CHECK_KEYS: &[&str] = &["enabled", "checks", "additional_rules"];
/// Allow-list of the keys inside `pr_metadata_check.checks`.
const KNOWN_PR_METADATA_CHECKS_KEYS: &[&str] = &["body_required"];

/// Keys in the review policy.
const KNOWN_REVIEW_KEYS: &[&str] = &[
    "agent_prompts",
    "allow_categories",
    "cost_cap_usd",
    "max_inline_comments",
    "profile",
    "severity_floor",
    "suppress_categories",
    "token_cap",
];

/// One validated rule and the matcher derived from its pattern.
#[derive(Debug, Clone)]
struct CompiledPathInstruction {
    /// Matcher built once during validation.
    matcher: GlobSet,
    /// Original scope and text for rendering.
    rule: PathInstruction,
}

impl Eq for CompiledPathInstruction {}

impl PartialEq for CompiledPathInstruction {
    fn eq(&self, other: &Self) -> bool {
        self.rule == other.rule
    }
}

/// One base-branch rule before glob compilation.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
struct PathInstruction {
    /// Guidance for matched files.
    instructions: String,
    /// Repository-relative glob.
    path: String,
}

impl PathInstruction {
    /// Validate one entry independently so a typo cannot discard adjacent rules.
    fn decode(value: &serde_yaml::Value) -> Result<CompiledPathInstruction, serde_yaml::Error> {
        let mapping = value
            .as_mapping()
            .ok_or_else(|| serde_yaml::Error::custom("expected a mapping"))?;
        for key in mapping.keys() {
            let field = key
                .as_str()
                .ok_or_else(|| serde_yaml::Error::custom("expected a string key"))?;
            if !KNOWN_PATH_INSTRUCTION_KEYS.contains(&field) {
                return Err(serde_yaml::Error::unknown_field(
                    field,
                    KNOWN_PATH_INSTRUCTION_KEYS,
                ));
            }
        }
        let rule: Self = serde_yaml::from_value(value.clone())?;
        if rule.path.trim().is_empty() {
            return Err(serde_yaml::Error::custom("path must be a nonempty glob"));
        }
        if rule.instructions.len() > 4096 {
            return Err(serde_yaml::Error::custom("instructions exceed 4 KiB"));
        }
        let pattern = GlobBuilder::new(&rule.path)
            .literal_separator(true)
            .backslash_escape(true)
            .build()
            .map_err(serde_yaml::Error::custom)?;
        let matcher = GlobSetBuilder::new()
            .add(pattern)
            .build()
            .map_err(serde_yaml::Error::custom)?;
        Ok(CompiledPathInstruction { matcher, rule })
    }
}

/// Named baseline for repository review settings.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) enum Profile {
    /// Only serious sharing risks or unusable demos.
    Prototype,
    /// Focus on correctness, security, reliability and compatibility.
    Quiet,
    /// Inherit the operator floor.
    #[default]
    Standard,
    /// Include every category by default.
    Thorough,
}

/// Base-branch policy for optional issue context.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt normalizes restricted visibility"
)]
pub(crate) struct LinkedIssueSettings {
    /// Permit explicitly qualified references to other repositories.
    pub allow_cross_repo: bool,
    /// Fetch issue context during hosted reviews.
    pub enabled: bool,
    /// Maximum number of distinct lookups per review.
    pub max_issues: usize,
}

impl Default for LinkedIssueSettings {
    fn default() -> Self {
        Self {
            allow_cross_repo: false,
            enabled: true,
            max_issues: 3,
        }
    }
}

/// A finite nonnegative amount. Excluding NaN makes equality reflexive.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64")]
struct DollarCap(f64);

impl Eq for DollarCap {}

impl TryFrom<f64> for DollarCap {
    type Error = &'static str;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if value.is_finite() && value >= 0.0 {
            Ok(Self(value))
        } else {
            Err("cost_cap_usd must be finite and nonnegative")
        }
    }
}

/// Keep the allowed names separate from untrusted checklist prose.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ReviewChecklists {
    /// Exact slugs from the base configuration.
    names: Vec<String>,
    /// Labelled items for the generation prompt.
    rendered: String,
}

/// Review policy selected by the repository.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct ReviewSettings {
    /// Include copyable prompts unless the repository opts out.
    #[serde(deserialize_with = "explicit", skip_serializing_if = "Option::is_none")]
    agent_prompts: Option<bool>,
    /// Explicit opt-ins, including default exclusions.
    allow_categories: Vec<FindingCategory>,
    /// Override the operator default dollar cap for this repository.
    #[serde(deserialize_with = "explicit", skip_serializing_if = "Option::is_none")]
    cost_cap_usd: Option<DollarCap>,
    /// Enabled custom checks, resolved only from the base configuration.
    #[serde(skip)]
    custom_checks: checks::Policy,
    /// Operator settings cannot come from repository YAML.
    #[serde(skip)]
    feedback: Policy,
    /// Repository opt-out also takes precedence over operator overrides.
    #[serde(skip)]
    feedback_disabled: bool,
    /// Operator approvals never come from repository YAML.
    #[serde(skip)]
    issue_sharing: String,
    /// Resolved separately from the top-level mapping.
    #[serde(skip)]
    linked_issues: LinkedIssueSettings,
    /// Maximum number of new inline conversations per review.
    #[serde(deserialize_with = "explicit", skip_serializing_if = "Option::is_none")]
    max_inline_comments: Option<usize>,
    /// Runtime rules resolved from the top-level key, independent of the review mapping.
    #[serde(skip)]
    path_instructions: Vec<CompiledPathInstruction>,
    /// Defaults for all omitted keys.
    profile: Profile,
    /// Validated, labelled repository checks for the generation prompt.
    #[serde(skip)]
    review_checklists: ReviewChecklists,
    /// Explicit repository floor.
    #[serde(deserialize_with = "explicit", skip_serializing_if = "Option::is_none")]
    severity_floor: Option<ReviewSeverity>,
    /// Additional exclusions.
    suppress_categories: Vec<FindingCategory>,
    /// Override the combined input and output token cap.
    #[serde(deserialize_with = "explicit", skip_serializing_if = "Option::is_none")]
    token_cap: Option<u64>,
}

impl ReviewSettings {
    /// Shared with standalone review mapping.
    pub(crate) const DEFAULT_MAX_INLINE_COMMENTS: usize = 6;

    /// Enable prompts by default on both hosts.
    pub(crate) fn agent_prompts(&self) -> bool {
        self.agent_prompts.unwrap_or(true)
    }

    /// Start a review with fresh accounting before any context embedding.
    #[inline]
    #[must_use = "the returned router carries this review budget"]
    pub fn budgeted_router(&self, router: &Router) -> Router {
        router.for_review(self.cost_cap_usd.map(|cap| cap.0), self.token_cap)
    }

    /// Entries after validating the complete policy and removing disabled checks.
    pub(crate) fn custom_checks(&self) -> &checks::Policy {
        &self.custom_checks
    }

    /// Resolve the repository opt-out before any candidate embedding.
    pub(crate) fn feedback(&self) -> Policy {
        if self.feedback_disabled {
            Policy::off()
        } else {
            self.feedback
        }
    }

    /// Only configured slugs can identify a checklist in review output.
    pub(crate) fn has_agent(&self, name: &str) -> bool {
        self.review_checklists.names.iter().any(|slug| slug == name)
    }

    /// Return stable source and destination IDs only for an approved direction.
    pub(crate) fn issue_sharing_ids(&self, source: &str, destination: &str) -> Option<(u64, u64)> {
        self.issue_sharing.split(',').find_map(|entry| {
            let (source_spec, destination_spec) = entry.trim().split_once('>')?;
            let (from, source_id) = source_spec.rsplit_once('@')?;
            let (to, destination_id) = destination_spec.rsplit_once('@')?;
            if !from.eq_ignore_ascii_case(source) || !to.eq_ignore_ascii_case(destination) {
                return None;
            }
            let ids = (source_id.parse().ok()?, destination_id.parse().ok()?);
            (ids.0 != 0 && ids.1 != 0).then_some(ids)
        })
    }

    /// Closing reference policy from the base branch.
    pub(crate) fn linked_issues(&self) -> &LinkedIssueSettings {
        &self.linked_issues
    }

    /// Yield each matching rule once, in declaration order.
    pub(crate) fn matching_instructions<'review>(
        &'review self,
        files: &'review [String],
    ) -> impl Iterator<Item = (&'review str, &'review str)> {
        self.path_instructions.iter().filter_map(move |entry| {
            files
                .iter()
                .any(|file| entry.matcher.is_match(file))
                .then_some((entry.rule.path.as_str(), entry.rule.instructions.as_str()))
        })
    }

    /// Repository selection before resolving profile defaults.
    pub(crate) const fn max_inline_comments(&self) -> Option<usize> {
        self.max_inline_comments
    }

    /// Repository selection before resolving profile defaults.
    pub(crate) const fn profile(&self) -> Profile {
        self.profile
    }

    /// Protected categories take precedence over all repository choices.
    fn protected(category: FindingCategory) -> bool {
        matches!(
            category,
            FindingCategory::Security | FindingCategory::Correctness
        )
    }

    /// Labelled items for the generation prompt's untrusted-data fence.
    pub(crate) fn review_checklists(&self) -> &str {
        &self.review_checklists.rendered
    }

    /// Repository selection before resolving profile defaults.
    pub(crate) const fn severity_floor(&self) -> Option<ReviewSeverity> {
        self.severity_floor
    }

    /// Explicit allowances override both defaults and additional exclusions.
    pub(crate) fn suppresses(&self, category: FindingCategory) -> bool {
        let excluded = match self.profile {
            Profile::Prototype | Profile::Quiet => !matches!(
                category,
                FindingCategory::Reliability | FindingCategory::Compatibility
            ),
            Profile::Standard => matches!(
                category,
                FindingCategory::Tests
                    | FindingCategory::Documentation
                    | FindingCategory::Refactor
                    | FindingCategory::Naming
                    | FindingCategory::Style
            ),
            Profile::Thorough => false,
        };
        !Self::protected(category)
            && !self.allow_categories.contains(&category)
            && (excluded || self.suppress_categories.contains(&category))
    }

    /// Apply startup feedback policy without overriding a repository opt-out.
    #[inline]
    #[must_use = "use the returned policy for the review"]
    pub fn with_feedback(mut self, policy: Policy) -> Self {
        self.feedback = policy;
        self
    }

    /// Supply the operator's comma-separated provider:source>destination approvals.
    #[inline]
    #[must_use = "the result carries the operator approvals"]
    pub fn with_issue_sharing(mut self, approvals: String) -> Self {
        self.issue_sharing = approvals;
        self
    }
}

/// Parsed `.auto_review.yaml` body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[expect(
    clippy::module_name_repetitions,
    reason = "ar-orchestrator (dispatcher) and ar-chat (handler) import this as \
              ar_review::RepoConfig; renaming it breaks those crates"
)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "field order is the serialized YAML key order and matches the documented key order \
              in KNOWN_KEYS; reordering changes serialized config output"
)]
#[expect(
    clippy::partial_pub_fields,
    reason = "deferred admission policies must be decoded through their validating accessors"
)]
pub struct RepoConfig {
    /// Advisory merge recommendation settings.
    #[serde(default)]
    approval: serde_yaml::Value,

    /// Shared admission policy, decoded separately from the review pipeline settings.
    #[serde(default)]
    automatic_review: serde_yaml::Value,

    /// Top-level switch. When false, the bot skips reviewing this repo
    /// entirely (still posts a "skipped (config)" status).
    #[serde(default = "default_true")]
    pub enabled: bool,

    /// Admission policy, decoded separately so a GitHub-only error does not discard shared settings.
    #[serde(default)]
    github_automatic_review: serde_yaml::Value,

    /// Isolate malformed feedback settings from other admission controls.
    #[serde(default = "empty_guideline_mapping")]
    feedback_suppression: serde_yaml::Value,

    /// Optional instruction files from the base branch.
    #[serde(default = "empty_guideline_mapping")]
    guideline_files: serde_yaml::Value,

    /// Repo-author free-form project conventions ("we never use raw
    /// SQL", "always prefer immutable types", etc.). They reach the
    /// review prompt inside a `guidelines` untrusted-data fence, so they
    /// shape what the reviewer flags but cannot override the system
    /// prompt's rules, severity definitions or output contract.
    #[serde(default)]
    pub guidelines: String,

    /// Path globs to skip reviewing. Gitignore-flavored — anything
    /// matching is filtered out of the changed-files list before prompt
    /// rendering.
    #[serde(default)]
    pub ignored_paths: Vec<String>,

    /// Keep invalid issue settings isolated from the rest of the review.
    #[serde(default = "empty_guideline_mapping")]
    linked_issues: serde_yaml::Value,

    #[serde(default, deserialize_with = "deserialize_pr_metadata_check")]
    pub pr_metadata_check: PrMetadataCheck,

    /// Forgejo or GitHub logins permitted to override the chat approval policy.
    /// An empty list disables overrides. Matching is case-insensitive.
    #[serde(default)]
    pub override_approvers: Vec<String>,

    /// Keep malformed entries isolated from the other repository settings.
    #[serde(default = "empty_path_instructions")]
    path_instructions: serde_yaml::Value,

    /// Decode separately so retired list-form settings cannot reset other policy.
    #[serde(default = "empty_guideline_mapping")]
    pre_merge_checks: serde_yaml::Value,

    /// Decode separately so invalid categories cannot reset admission controls.
    #[serde(default)]
    review: serde_yaml::Value,

    /// Decode separately so an invalid checklist leaves other policies intact.
    #[serde(default = "empty_guideline_mapping")]
    review_agents: serde_yaml::Value,
}

/// Available base-branch conventions.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Source {
    /// Read AGENTS.md.
    AgentsMd,
    /// Read .cursor/BUGBOT.md.
    Bugbot,
    /// Read CLAUDE.md including .claude/CLAUDE.md at root.
    ClaudeMd,
    /// Read repository and path-specific Copilot instructions.
    Copilot,
    /// Read REVIEW.md outside excluded directories.
    ReviewMd,
}

/// How to interpret AGENTS.md.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AgentsMode {
    /// Include all sections, subject to the shared prompt budget.
    #[default]
    Full,
    /// Include only explicitly headed review sections.
    ReviewRulesOnly,
}

/// Optional repository conventions.
#[derive(Clone, Debug, Deserialize, Serialize, Eq, PartialEq)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct GuidelineFiles {
    /// Sections of AGENTS.md to use.
    pub agents_md: AgentsMode,
    /// Whether to fetch files from the base branch.
    pub enabled: bool,
    /// File families to include in fixed precedence order.
    pub sources: Vec<Source>,
}

impl Default for GuidelineFiles {
    #[inline]
    fn default() -> Self {
        Self {
            agents_md: AgentsMode::Full,
            enabled: true,
            sources: vec![
                Source::ReviewMd,
                Source::Bugbot,
                Source::Copilot,
                Source::AgentsMd,
                Source::ClaudeMd,
            ],
        }
    }
}

impl RepoConfig {
    /// Decode advisory settings independently of review and admission controls.
    ///
    /// # Errors
    ///
    /// Returns an error for malformed policy values or path patterns.
    #[inline]
    pub fn approval(&self) -> Result<ApprovalPolicy, serde_yaml::Error> {
        if self.approval.is_null() {
            return Ok(ApprovalPolicy::default());
        }
        if !self.approval.is_mapping() {
            return Err(serde_yaml::Error::custom("approval must be a mapping"));
        }
        let policy: ApprovalPolicy = serde_yaml::from_value(self.approval.clone())?;
        for path in &policy.critical_paths {
            globset::Glob::new(path).map_err(serde_yaml::Error::custom)?;
        }
        Ok(policy)
    }

    /// Decode the shared policy; Forgejo never reads the legacy GitHub key.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid policy values or unusable check names.
    #[inline]
    pub fn automatic_review(&self) -> Result<AutomaticReview, serde_yaml::Error> {
        decode_automatic_review(&self.automatic_review, "automatic_review")
    }

    /// Decode only mappings, avoiding serde's positional struct representation.
    fn decode_review(&self) -> Result<ReviewSettings, serde_yaml::Error> {
        if self.review.is_null() {
            return Ok(ReviewSettings::default());
        }
        if !self.review.is_mapping() {
            return Err(serde_yaml::Error::custom("review must be a mapping"));
        }
        serde_yaml::from_value(self.review.clone())
    }

    /// Decode only the repository opt-out. Thresholds belong to the operator.
    fn feedback_enabled(&self) -> Result<bool, serde_yaml::Error> {
        let values = self
            .feedback_suppression
            .as_mapping()
            .ok_or_else(|| serde_yaml::Error::custom("feedback_suppression must be a mapping"))?;
        if values.keys().any(|key| key.as_str() != Some("enabled")) {
            return Err(serde_yaml::Error::custom(
                "feedback_suppression accepts only enabled",
            ));
        }
        values.get("enabled").map_or(Ok(true), |value| {
            value.as_bool().ok_or_else(|| {
                serde_yaml::Error::custom("feedback_suppression.enabled must be boolean")
            })
        })
    }

    /// Whether the trusted config explicitly selected webhook admission for Forgejo.
    ///
    /// A malformed check requirement must not undo an otherwise unambiguous
    /// cutover. The webhook still needs a fully valid policy before dispatch.
    #[inline]
    #[must_use = "callers use the explicit cutover to suppress legacy callbacks"]
    pub fn forgejo_webhook_requested(&self) -> bool {
        self.automatic_review
            .get("forgejo_trigger")
            .and_then(serde_yaml::Value::as_str)
            == Some("webhook")
    }

    /// Decode the GitHub policy, preferring the shared section when present.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid policy values or unusable check names.
    #[inline]
    pub fn github_automatic_review(&self) -> Result<GitHubAutomaticReview, serde_yaml::Error> {
        if self.automatic_review.is_null() {
            decode_automatic_review(&self.github_automatic_review, "github_automatic_review")
        } else {
            self.automatic_review()
        }
    }

    /// Decode optional guidance independently of review admission.
    ///
    /// # Errors
    ///
    /// Reject invalid mappings, source names and modes.
    #[inline]
    pub fn guideline_files(&self) -> Result<GuidelineFiles, serde_yaml::Error> {
        let value = &self.guideline_files;
        if !value.is_mapping() {
            return Err(serde_yaml::Error::custom(
                "guideline_files must be a mapping",
            ));
        }
        serde_yaml::from_value(value.clone())
    }

    /// Whether `login` can request an override. An empty
    /// `override_approvers` list authorizes nobody. Matching is case-insensitive.
    #[inline]
    #[must_use = "the check has no side effects; callers act only on its answer"]
    pub fn is_override_approver(&self, login: &str) -> bool {
        self.override_approvers
            .iter()
            .any(|approver| approver.eq_ignore_ascii_case(login))
    }

    /// Reject malformed settings without changing other review policy.
    fn linked_issues(&self) -> Result<LinkedIssueSettings, serde_yaml::Error> {
        if !self.linked_issues.is_mapping() {
            return Err(serde_yaml::Error::custom("linked_issues must be a mapping"));
        }
        serde_yaml::from_value(self.linked_issues.clone())
    }

    /// Decode only the bounded prefix, logging entry positions without rule contents.
    fn path_rules(&self) -> Vec<CompiledPathInstruction> {
        let Some(entries) = self.path_instructions.as_sequence() else {
            tracing::warn!("ignoring path_instructions, expected a list");
            return Vec::new();
        };
        if too_many_path_instructions(entries.len()) {
            tracing::warn!("ignoring path_instructions after the first 50 entries");
        }
        entries
            .iter()
            .take(MAX_PATH_INSTRUCTIONS)
            .enumerate()
            .filter_map(|(index, entry)| {
                PathInstruction::decode(entry)
                    .map_err(|_error| {
                        tracing::warn!(index, "ignoring invalid path_instructions entry");
                    })
                    .ok()
            })
            .collect()
    }

    /// Resolve the runtime policy independently of other base-branch settings.
    #[inline]
    #[must_use = "the caller applies the policy during review"]
    pub fn review(&self) -> ReviewSettings {
        let mut settings = self
            .decode_review()
            .or_else(|error| {
                let mut value = self.review.clone();
                if value
                    .as_mapping_mut()
                    .and_then(|mapping| mapping.remove("profile"))
                    .is_none()
                {
                    return Err(error);
                }
                // Keep valid overrides even when a profile name is unknown.
                let fallback = serde_yaml::from_value(value)?;
                tracing::warn!("invalid review profile, using standard");
                Ok(fallback)
            })
            .unwrap_or_else(|_invalid| {
                tracing::warn!("invalid review settings, using default review settings");
                ReviewSettings::default()
            });
        settings.feedback_disabled = !self.feedback_enabled().unwrap_or_else(|_invalid| {
            tracing::warn!("invalid feedback_suppression settings, skipping feedback decisions");
            false
        });
        settings.linked_issues = self.linked_issues().unwrap_or_else(|_invalid| {
            tracing::warn!("invalid linked_issues settings, skipping issue lookup");
            LinkedIssueSettings {
                enabled: false,
                ..LinkedIssueSettings::default()
            }
        });
        settings.custom_checks =
            checks::decode(&self.pre_merge_checks).unwrap_or_else(|_invalid| {
                tracing::warn!("invalid pre_merge_checks settings, requiring human review");
                checks::Policy::Invalid
            });
        settings.path_instructions = self.path_rules();
        settings.review_checklists =
            decode_checklists(&self.review_agents).unwrap_or_else(|_invalid| {
                tracing::warn!("invalid review_agents settings, skipping review checklists");
                ReviewChecklists::default()
            });
        settings.suppress_categories.retain(|category| {
            if ReviewSettings::protected(*category) {
                tracing::warn!(
                    category = category.as_str(),
                    "ignoring protected category in review.suppress_categories"
                );
                return false;
            }
            true
        });
        settings
    }

    /// A failed base read cannot establish whether the repository opted out.
    pub(crate) fn unavailable() -> Self {
        let mut policy = serde_yaml::Mapping::new();
        policy.insert("enabled".into(), false.into());
        Self {
            feedback_suppression: serde_yaml::Value::Mapping(policy.clone()),
            linked_issues: serde_yaml::Value::Mapping(policy),
            ..Self::default()
        }
    }
}

impl Default for RepoConfig {
    #[inline]
    fn default() -> Self {
        Self {
            approval: serde_yaml::Value::Null,
            automatic_review: serde_yaml::Value::Null,
            enabled: true,
            feedback_suppression: empty_guideline_mapping(),
            github_automatic_review: serde_yaml::Value::Null,
            guideline_files: empty_guideline_mapping(),
            linked_issues: empty_guideline_mapping(),
            guidelines: String::new(),
            ignored_paths: Vec::new(),
            pr_metadata_check: PrMetadataCheck::default(),
            override_approvers: Vec::new(),
            path_instructions: empty_path_instructions(),
            pre_merge_checks: empty_guideline_mapping(),
            review: serde_yaml::Value::Null,
            review_agents: empty_guideline_mapping(),
        }
    }
}

/// Repository policy for automatic webhook reviews.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(default, deny_unknown_fields)]
pub struct AutomaticReview {
    /// Also review open draft PRs.
    pub allow_drafts: bool,
    /// Forgejo only: explicitly select webhook admission instead of CI callbacks.
    pub forgejo_trigger: ForgejoTrigger,
    /// Check-run names or commit status contexts that must be satisfied.
    pub required_checks: BTreeMap<String, CheckRequirement>,
}

/// Compatibility name for the policy formerly exclusive to GitHub.
pub type GitHubAutomaticReview = AutomaticReview;

/// Where automatic Forgejo reviews are triggered for this repository.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ForgejoTrigger {
    /// Keep the existing authenticated CI callback.
    #[default]
    Ci,
    /// Admit from signed PR webhooks; acknowledge but do not dispatch CI callbacks.
    Webhook,
}

/// Minimum result a named CI job must reach before automatic review.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CheckRequirement {
    /// Any completed outcome, including failure.
    Complete,
    /// Success, skipped or neutral.
    Pass,
}

/// `pr_metadata_check` section: whether and how PR title/body are checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::exhaustive_structs,
    reason = "the red-team tests build PrMetadataCheck with a struct literal; \
              #[non_exhaustive] would break that construction"
)]
#[expect(
    clippy::arbitrary_source_item_ordering,
    reason = "field order is the serialized YAML key order and matches \
              KNOWN_PR_METADATA_CHECK_KEYS; reordering changes serialized config output"
)]
pub struct PrMetadataCheck {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub checks: PrMetadataChecks,
    #[serde(default)]
    pub additional_rules: Vec<String>,
}

/// Individual built-in PR metadata checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PrMetadataChecks {
    #[serde(default = "default_true")]
    pub body_required: bool,
}

impl Default for PrMetadataCheck {
    #[inline]
    fn default() -> Self {
        Self {
            enabled: true,
            checks: PrMetadataChecks::default(),
            additional_rules: Vec::new(),
        }
    }
}

impl Default for PrMetadataChecks {
    #[inline]
    fn default() -> Self {
        Self {
            body_required: true,
        }
    }
}

/// Why [`parse_repo_config_strict`] rejected a config body.
#[derive(Debug, thiserror::Error)]
pub enum RepoConfigStrictError {
    #[error("yaml: {0}")]
    Parse(#[from] serde_yaml::Error),
    #[error("unknown top-level key(s): {}; valid keys are: {}",
        .0.join(", "),
        KNOWN_KEYS.join(", "))]
    UnknownKeys(Vec<String>),
}

/// Decode and validate one host's automatic review policy independently.
fn decode_automatic_review(
    value: &serde_yaml::Value,
    key: &str,
) -> Result<AutomaticReview, serde_yaml::Error> {
    if value.is_null() {
        return Ok(AutomaticReview::default());
    }
    let policy: AutomaticReview = serde_yaml::from_value(value.clone())?;
    if policy
        .required_checks
        .keys()
        .any(|name| name.trim().is_empty() || name.eq_ignore_ascii_case("auto_review"))
    {
        return Err(serde_yaml::Error::custom(format!(
            "{key}.required_checks cannot contain a blank name or the reserved auto_review context"
        )));
    }
    Ok(policy)
}

/// Accept `pr_metadata_check` as either a bare boolean (the `enabled`
/// switch, other fields defaulted) or a full mapping.
fn deserialize_pr_metadata_check<'de, D>(deserializer: D) -> Result<PrMetadataCheck, D::Error>
where
    D: serde::Deserializer<'de>,
{
    /// The two accepted YAML shapes of `pr_metadata_check`.
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum PrMetadataCheckConfig {
        /// Bare `true` / `false`.
        Bool(bool),
        /// Full mapping.
        Object(PrMetadataCheck),
    }

    Ok(match PrMetadataCheckConfig::deserialize(deserializer)? {
        PrMetadataCheckConfig::Bool(value) => PrMetadataCheck {
            enabled: value,
            ..PrMetadataCheck::default()
        },
        PrMetadataCheckConfig::Object(value) => value,
    })
}

/// Serde default for switches that are on unless configured off.
fn default_true() -> bool {
    true
}

/// Only an absent field uses defaults. Explicit YAML null remains invalid.
fn empty_guideline_mapping() -> serde_yaml::Value {
    serde_yaml::Value::Mapping(serde_yaml::Mapping::new())
}

/// Missing overrides inherit the profile. Explicit nulls are invalid.
fn explicit<'de, D, T>(decoder: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(decoder).map(Some)
}

/// Decode the two supported forms without YAML scalar coercion. Count raw
/// UTF-8 item bytes before adding the bounded labels and separators.
fn decode_checklists(value: &serde_yaml::Value) -> Result<ReviewChecklists, serde_yaml::Error> {
    let agents = value
        .as_mapping()
        .ok_or_else(|| serde_yaml::Error::custom("review_agents must be a mapping"))?;
    if agents.len() > 8 {
        return Err(serde_yaml::Error::custom(
            "review_agents allows at most 8 agents",
        ));
    }
    let mut checks = ReviewChecklists::default();
    let mut remaining: usize = 8_192;
    for (key, definition) in agents {
        let name = key
            .as_str()
            .filter(|slug| {
                slug.len() <= 50
                    && slug.split('-').all(|word| {
                        !word.is_empty()
                            && word
                                .bytes()
                                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
                    })
            })
            .ok_or_else(|| {
                serde_yaml::Error::custom(
                    "review_agents names must be lowercase slugs up to 50 bytes",
                )
            })?;
        let list = if let Some(fields) = definition.as_mapping() {
            if fields.len() != 1 {
                return Err(serde_yaml::Error::custom(format!(
                    "review_agents.{name} accepts only items"
                )));
            }
            fields.get("items")
        } else {
            Some(definition)
        };
        let items = list
            .and_then(serde_yaml::Value::as_sequence)
            .filter(|items| (1..=15).contains(&items.len()))
            .ok_or_else(|| {
                serde_yaml::Error::custom(format!(
                    "review_agents.{name} requires a list of 1 to 15 items"
                ))
            })?;
        checks.names.push(name.to_owned());
        let first: u8 = 1;
        for (number, item) in (first..).zip(items) {
            let text = item.as_str().filter(|text| text.chars().count() <= 300 && !text.trim().is_empty())
                .ok_or_else(|| serde_yaml::Error::custom(format!("review_agents.{name} item {number} must be a nonblank string of at most 300 characters")))?;
            remaining = remaining.checked_sub(text.len()).ok_or_else(|| {
                serde_yaml::Error::custom("review_agents items exceed 8 KiB in total")
            })?;
            let line = text.replace(['\r', '\n'], " ");
            writeln!(checks.rendered, "[{name}/{number}] {line}")
                .map_err(serde_yaml::Error::custom)?;
        }
    }
    Ok(checks)
}

/// Missing path guidance selects no rules. Explicit null is invalid.
fn empty_path_instructions() -> serde_yaml::Value {
    serde_yaml::Value::Sequence(Vec::new())
}

/// Parse a `.auto_review.yaml` body into a [`RepoConfig`], surfacing
/// errors verbatim. Used by the `auto_review validate-config` CLI
/// subcommand; the runtime loader
/// [`crate::trusted_files::load_repo_config_from_base`] swallows the
/// same errors and falls back to defaults so a malformed config
/// can't break the review pipeline.
///
/// # Errors
///
/// Returns the YAML error when the body is not valid YAML or does not
/// match the [`RepoConfig`] shape.
#[inline]
#[expect(
    clippy::module_name_repetitions,
    reason = "ar-cli (commands) calls this as ar_review::parse_repo_config; renaming it breaks \
              that crate"
)]
pub fn parse_repo_config(yaml: &str) -> Result<RepoConfig, serde_yaml::Error> {
    let config: RepoConfig = serde_yaml::from_str(yaml)?;
    config.approval()?;
    config.decode_review()?;
    decode_checklists(&config.review_agents)?;
    checks::decode(&config.pre_merge_checks)?;
    config.feedback_enabled()?;
    config.guideline_files()?;
    config.linked_issues()?;
    let entries = config
        .path_instructions
        .as_sequence()
        .ok_or_else(|| serde_yaml::Error::custom("path_instructions must be a list"))?;
    if too_many_path_instructions(entries.len()) {
        return Err(serde_yaml::Error::custom(
            "path_instructions allows at most 50 entries",
        ));
    }
    for (index, entry) in entries.iter().enumerate() {
        PathInstruction::decode(entry).map_err(|error| {
            serde_yaml::Error::custom(format!("path_instructions[{index}]: {error}"))
        })?;
    }
    config.automatic_review()?;
    decode_automatic_review(&config.github_automatic_review, "github_automatic_review")?;
    Ok(config)
}

/// Strict parser: surfaces unknown top-level keys as errors so a
/// typo like `enabld: true` (missing `e`) is caught at validation
/// time instead of silently parsing as default values.
///
/// Layered over [`parse_repo_config`] rather than replacing it
/// because the runtime loader is intentionally permissive — a
/// repo that's pinned to an older `auto_review` version shouldn't
/// break when someone adds a forward-compat field. The strict
/// check is opt-in via `auto_review validate-config --strict`.
///
/// # Errors
///
/// Returns [`RepoConfigStrictError::UnknownKeys`] listing every
/// unrecognized key, or [`RepoConfigStrictError::Parse`] when the body is
/// not valid YAML or does not match the [`RepoConfig`] shape.
#[inline]
pub fn parse_repo_config_strict(yaml: &str) -> Result<RepoConfig, RepoConfigStrictError> {
    // First: parse generically and inspect top-level keys.
    let raw: serde_yaml::Value =
        serde_yaml::from_str(yaml).map_err(RepoConfigStrictError::Parse)?;
    if let Some(map) = raw.as_mapping() {
        let mut unknown: Vec<String> = Vec::new();
        for (key, _) in map {
            if let Some(key_str) = key.as_str() {
                if !KNOWN_KEYS.contains(&key_str) {
                    unknown.push(key_str.to_owned());
                }
            }
        }

        if let Some(files) = map
            .get("guideline_files")
            .and_then(serde_yaml::Value::as_mapping)
        {
            for key in files.keys() {
                let name = key.as_str().ok_or_else(|| {
                    serde_yaml::Error::custom("guideline_files keys must be strings")
                })?;
                if !["enabled", "sources", "agents_md"].contains(&name) {
                    unknown.push(format!("guideline_files.{name}"));
                }
            }
        }
        if let Some(review) = map.get("review").and_then(serde_yaml::Value::as_mapping) {
            for key in review.keys() {
                let name = key
                    .as_str()
                    .ok_or_else(|| serde_yaml::Error::custom("review keys must be strings"))?;
                if !KNOWN_REVIEW_KEYS.contains(&name) {
                    unknown.push(format!("review.{name}"));
                }
            }
        }

        if let Some(approval) = map.get("approval").and_then(serde_yaml::Value::as_mapping) {
            for key in approval.keys().filter_map(serde_yaml::Value::as_str) {
                if !KNOWN_APPROVAL_KEYS.contains(&key) {
                    unknown.push(format!("approval.{key}"));
                }
            }
        }

        if let Some(pr_metadata_check) =
            map.get(serde_yaml::Value::String("pr_metadata_check".into()))
        {
            if let Some(pr_metadata_check_map) = pr_metadata_check.as_mapping() {
                for (key, value) in pr_metadata_check_map {
                    if let Some(key_str) = key.as_str() {
                        if !KNOWN_PR_METADATA_CHECK_KEYS.contains(&key_str) {
                            unknown.push(format!("pr_metadata_check.{key_str}"));
                        }
                        if key_str == "checks" {
                            if let Some(checks_map) = value.as_mapping() {
                                for (check_key, _) in checks_map {
                                    if let Some(check_key_str) = check_key.as_str() {
                                        if !KNOWN_PR_METADATA_CHECKS_KEYS.contains(&check_key_str) {
                                            unknown.push(format!(
                                                "pr_metadata_check.checks.{check_key_str}"
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if !unknown.is_empty() {
            unknown.sort();
            return Err(RepoConfigStrictError::UnknownKeys(unknown));
        }
    }
    // Then: defer to the permissive parser for value-level errors.
    let config = parse_repo_config(yaml)?;
    for category in config.decode_review()?.suppress_categories {
        if ReviewSettings::protected(category) {
            return Err(serde_yaml::Error::custom(format!(
                "review.suppress_categories cannot suppress {}",
                category.as_str()
            ))
            .into());
        }
    }
    Ok(config)
}

/// Runtime warns and truncates at the same limit that validation enforces.
fn too_many_path_instructions(count: usize) -> bool {
    count > MAX_PATH_INSTRUCTIONS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::expect_used, reason = "valid and invalid path rule fixtures")]
    fn path_instructions_match_in_order_once_per_rule_at_the_byte_limit() {
        let instructions = "\u{e9}".repeat(2048);
        let yaml = format!("path_instructions:\n  - {{path: 'src/*', instructions: {instructions}}}\n  - {{path: '**/*.rs', instructions: Rust}}");
        let review = parse_repo_config(&yaml).expect("4096 bytes").review();
        let files = ["src/a.rs".into(), "src/b.rs".into()];
        assert_eq!(
            review.matching_instructions(&files).collect::<Vec<_>>(),
            [("src/*", instructions.as_str()), ("**/*.rs", "Rust")]
        );
        assert_eq!(
            review,
            parse_repo_config(&yaml).expect("same rules").review()
        );
        assert_ne!(
            review,
            parse_repo_config(&yaml.replace("Rust", "Types"))
                .expect("new text")
                .review()
        );
        let oversized = yaml.replace(&instructions, &format!("{instructions}x"));
        assert!(parse_repo_config(&oversized)
            .expect_err("4097 bytes")
            .to_string()
            .contains("4 KiB"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "inspect runtime and validation boundaries"
    )]
    fn path_instruction_limit_counts_invalid_entries_at_runtime() {
        let rule = "  - {path: src, instructions: read}\n";
        let fifty = format!("path_instructions:\n{}", rule.repeat(50));
        assert_eq!(
            parse_repo_config(&fifty)
                .expect("50 rules")
                .review()
                .matching_instructions(&["src".into()])
                .count(),
            50
        );
        assert!(parse_repo_config(&format!("{fifty}{rule}"))
            .expect_err("51 rules")
            .to_string()
            .contains("at most 50"));
        let mixed = format!("path_instructions:\n  - {{path: src, instructions: typo, extra: true}}\n{}  - {{path: src, instructions: late}}", rule.repeat(49));
        let review = serde_yaml::from_str::<RepoConfig>(&mixed)
            .expect("runtime config")
            .review();
        assert_eq!(
            review
                .matching_instructions(&["src".into()])
                .collect::<Vec<_>>(),
            [("src", "read"); 49]
        );
    }

    #[test]
    fn cost_cap_requires_a_finite_nonnegative_amount() {
        assert!(parse_repo_config("review: {cost_cap_usd: 0}")
            .is_ok_and(|cfg| cfg.review().cost_cap_usd == Some(DollarCap(0.0))));
        for amount in ["-0.01", ".inf", ".nan"] {
            assert!(
                parse_repo_config(&format!("review: {{cost_cap_usd: {amount}}}")).is_err(),
                "{amount}"
            );
        }
    }

    #[test]
    fn unavailable_config_disables_feedback_and_linked_issues() {
        let review = RepoConfig::unavailable().review();
        assert_eq!(review.feedback(), Policy::off());
        assert!(!review.linked_issues().enabled);
    }

    #[test]
    fn issue_sharing_requires_two_nonzero_ids() {
        let settings =
            ReviewSettings::default().with_issue_sharing("a@0>b@2,a@1>b@0,a@1>b@2".into());
        assert_eq!(settings.issue_sharing_ids("a", "b"), Some((1, 2)));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "validate check names independently of trigger selection"
    )]
    fn automatic_review_rejects_blank_and_reserved_check_names() {
        let yaml = "automatic_review: {forgejo_trigger: ci, required_checks: {Test: pass}}";
        assert!(!parse_repo_config(yaml)
            .expect("CI trigger")
            .forgejo_webhook_requested());
        for name in ["'  '", "Auto_Review"] {
            assert!(parse_repo_config(&yaml.replace("Test", name))
                .expect_err("invalid check name")
                .to_string()
                .contains("required_checks"));
        }
    }

    #[test]
    fn strict_metadata_reports_the_unknown_key_with_its_section() {
        let yaml = "pr_metadata_check: {enabled: true, checkz: {}}";
        assert!(
            matches!(parse_repo_config_strict(yaml), Err(RepoConfigStrictError::UnknownKeys(keys)) if keys == ["pr_metadata_check.checkz"])
        );
    }

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn default_config_enables_review_with_no_overrides() {
        let cfg = RepoConfig::default();
        assert!(cfg.enabled);
        assert!(cfg.guidelines.is_empty());
        assert!(cfg.ignored_paths.is_empty());
        let value = serde_yaml::to_value(&cfg).unwrap();
        let map = value.as_mapping().unwrap();
        let metadata_check = map
            .get(serde_yaml::Value::String("pr_metadata_check".into()))
            .and_then(serde_yaml::Value::as_mapping)
            .and_then(|mapping| mapping.get(serde_yaml::Value::String("enabled".into())))
            .and_then(serde_yaml::Value::as_bool);
        assert_eq!(metadata_check, Some(true));
    }

    #[test]
    fn invalid_checks_do_not_erase_explicit_forgejo_cutover() {
        let yaml =
            "automatic_review:\n  forgejo_trigger: webhook\n  required_checks:\n    Test: typo\n";
        assert!(
            serde_yaml::from_str::<RepoConfig>(yaml).is_ok_and(|config| {
                config.forgejo_webhook_requested() && config.automatic_review().is_err()
            })
        );
    }

    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "both CLI validation modes must reject the fixture"
    )]
    fn invalid_github_admission_does_not_discard_other_runtime_settings() {
        let yaml = "enabled: false\ngithub_automatic_review:\n  required_checks:\n    Test: typo\n";
        assert!(parse_repo_config(yaml)
            .unwrap_err()
            .to_string()
            .contains("typo"));
        assert!(parse_repo_config_strict(yaml)
            .unwrap_err()
            .to_string()
            .contains("typo"));
        assert!(serde_yaml::from_str::<RepoConfig>(yaml)
            .is_ok_and(|config| !config.enabled && config.github_automatic_review().is_err()));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn parses_pr_metadata_check_false() {
        let cfg = parse_repo_config("pr_metadata_check: false\n").expect("parse config");
        let value = serde_yaml::to_value(&cfg).unwrap();
        let map = value.as_mapping().unwrap();
        let metadata_check = map
            .get(serde_yaml::Value::String("pr_metadata_check".into()))
            .and_then(serde_yaml::Value::as_mapping)
            .and_then(|mapping| mapping.get(serde_yaml::Value::String("enabled".into())))
            .and_then(serde_yaml::Value::as_bool);
        assert_eq!(metadata_check, Some(false));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn parses_object_pr_metadata_check_enabled_false() {
        let cfg =
            parse_repo_config("pr_metadata_check:\n  enabled: false\n").expect("parse config");
        let value = serde_yaml::to_value(&cfg).unwrap();
        let map = value.as_mapping().unwrap();
        let metadata_check = map
            .get(serde_yaml::Value::String("pr_metadata_check".into()))
            .and_then(serde_yaml::Value::as_mapping)
            .and_then(|mapping| mapping.get(serde_yaml::Value::String("enabled".into())))
            .and_then(serde_yaml::Value::as_bool);
        assert_eq!(metadata_check, Some(false));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn parses_override_approvers_list() {
        let cfg = parse_repo_config("override_approvers:\n  - jwilger\n  - alice\n")
            .expect("parse config");
        assert_eq!(cfg.override_approvers, vec!["jwilger", "alice"]);
    }

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
    )]
    fn default_override_approvers_is_empty_opt_in() {
        let cfg = RepoConfig::default();
        assert!(cfg.override_approvers.is_empty());
        // Opt-in: nobody is authorized when the list is empty.
        assert!(!cfg.is_override_approver("jwilger"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn override_approver_match_is_case_insensitive() {
        let cfg = parse_repo_config("override_approvers:\n  - JWilger\n").expect("parse config");
        assert!(cfg.is_override_approver("jwilger"));
        assert!(cfg.is_override_approver("JWILGER"));
        assert!(!cfg.is_override_approver("someone-else"));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn parses_full_yaml_config() {
        let cfg = parse_repo_config(
            r#"
enabled: true
guidelines: |
  Always prefer total functions over partial ones.
  Forbid unwrap() outside tests.
ignored_paths:
  - "vendor/**"
  - "src/generated/**"
"#,
        )
        .expect("parse config");
        assert!(cfg.enabled);
        assert!(cfg.guidelines.contains("total functions"));
        assert_eq!(cfg.ignored_paths.len(), 2);
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn enabled_false_disables_review() {
        let cfg = parse_repo_config("enabled: false\n").expect("parse config");
        assert!(!cfg.enabled);
    }

    #[test]
    #[expect(
        clippy::assertions_on_result_states,
        reason = "the assertion stays as written; it checks only whether the call failed or succeeded"
    )]
    fn malformed_yaml_is_a_parse_error() {
        // The runtime loader turns this error into defaults plus a
        // warning; see trusted_files::tests.
        assert!(parse_repo_config("enabled: not_a_bool\n").is_err());
    }

    /// Contract test: the `KNOWN_KEYS` allow-list must match the
    /// fields on `RepoConfig` exactly. Adding a field to the
    /// struct without updating `KNOWN_KEYS` would make
    /// `parse_repo_config_strict` reject legitimate configs.
    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn strict_allowlist_matches_struct_fields() {
        // Round-trip a default config through serde_yaml as JSON
        // (which exposes field names) and confirm every key is in
        // the allow-list.
        let cfg = RepoConfig::default();
        let value = serde_yaml::to_value(&cfg).unwrap();
        let map = value.as_mapping().unwrap();
        let serialised: alloc::collections::BTreeSet<&str> =
            map.iter().filter_map(|(key, _)| key.as_str()).collect();
        let allowed: alloc::collections::BTreeSet<&str> = KNOWN_KEYS.iter().copied().collect();
        assert_eq!(
            serialised, allowed,
            "RepoConfig fields and KNOWN_KEYS allow-list have drifted"
        );
        let instruction = serde_yaml::to_value(PathInstruction {
            path: "**".into(),
            instructions: "Check".into(),
        })
        .unwrap();
        let keys: alloc::collections::BTreeSet<_> = instruction
            .as_mapping()
            .unwrap()
            .keys()
            .filter_map(serde_yaml::Value::as_str)
            .collect();
        assert_eq!(keys, KNOWN_PATH_INSTRUCTION_KEYS.iter().copied().collect());
    }

    #[test]
    fn strict_reports_expected_approval_shape() {
        for yaml in ["approval: []", "approval: [[], [], [], 0, 0, warning]"] {
            let error = parse_repo_config_strict(yaml)
                .err()
                .map(|err| err.to_string());
            assert!(
                error
                    .as_deref()
                    .is_some_and(|message| message.contains("approval must be a mapping")),
                "{error:?}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::absolute_paths,
        reason = "the test spells out crate paths (std, tempfile, ar_prompts and similar) inline where it uses them, as written; importing each into the shared test module for one use would widen every test's namespace"
    )]
    #[expect(
        clippy::shadow_unrelated,
        reason = "successive values are bound under the name the assertions read; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::similar_names,
        reason = "serialised_checks_keys and allowed_checks_keys are the two key sets the assertion compares; the parallel names say so"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn strict_metadata_allowlists_match_struct_fields() {
        let review = serde_yaml::to_value(ReviewSettings {
            agent_prompts: Some(true),
            cost_cap_usd: Some(DollarCap(0.25)),
            token_cap: Some(10),
            max_inline_comments: Some(6),
            severity_floor: Some(ReviewSeverity::Warning),
            ..ReviewSettings::default()
        })
        .unwrap();
        let fields: alloc::collections::BTreeSet<_> = review
            .as_mapping()
            .unwrap()
            .keys()
            .filter_map(serde_yaml::Value::as_str)
            .collect();
        assert_eq!(fields, KNOWN_REVIEW_KEYS.iter().copied().collect());
        let approval = serde_yaml::to_value(ApprovalPolicy::default()).unwrap();
        let keys: alloc::collections::BTreeSet<_> = approval
            .as_mapping()
            .unwrap()
            .keys()
            .filter_map(serde_yaml::Value::as_str)
            .collect();
        assert_eq!(keys, KNOWN_APPROVAL_KEYS.iter().copied().collect());
        let pr_metadata_check = PrMetadataCheck::default();
        let value = serde_yaml::to_value(&pr_metadata_check).unwrap();
        let map = value.as_mapping().unwrap();
        let serialised_check_keys: alloc::collections::BTreeSet<&str> =
            map.iter().filter_map(|(key, _)| key.as_str()).collect();
        let allowed_check_keys: alloc::collections::BTreeSet<&str> =
            KNOWN_PR_METADATA_CHECK_KEYS.iter().copied().collect();
        assert_eq!(
            serialised_check_keys, allowed_check_keys,
            "PrMetadataCheck fields and KNOWN_PR_METADATA_CHECK_KEYS allow-list have drifted"
        );

        let pr_metadata_checks = PrMetadataChecks::default();
        let value = serde_yaml::to_value(&pr_metadata_checks).unwrap();
        let map = value.as_mapping().unwrap();
        let serialised_checks_keys: alloc::collections::BTreeSet<&str> =
            map.iter().filter_map(|(key, _)| key.as_str()).collect();
        let allowed_checks_keys: alloc::collections::BTreeSet<&str> =
            KNOWN_PR_METADATA_CHECKS_KEYS.iter().copied().collect();
        assert_eq!(
            serialised_checks_keys, allowed_checks_keys,
            "PrMetadataChecks fields and KNOWN_PR_METADATA_CHECKS_KEYS allow-list have drifted"
        );
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line; unwrap reports the error"
    )]
    fn strict_parses_known_config_cleanly() {
        let yaml = "enabled: true\npr_metadata_check: false\nignored_paths:\n  - vendor/**\n";
        let cfg = parse_repo_config_strict(yaml).expect("ok");
        assert!(cfg.enabled);
        assert_eq!(cfg.ignored_paths, vec!["vendor/**"]);
        let value = serde_yaml::to_value(&cfg).unwrap();
        let map = value.as_mapping().unwrap();
        let metadata_check = map
            .get(serde_yaml::Value::String("pr_metadata_check".into()))
            .and_then(serde_yaml::Value::as_mapping)
            .and_then(|mapping| mapping.get(serde_yaml::Value::String("enabled".into())))
            .and_then(serde_yaml::Value::as_bool);
        assert_eq!(metadata_check, Some(false));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn strict_rejects_typo_in_top_level_key() {
        // Missing 'e' in 'enabled'.
        let yaml = "enabld: true\n";
        let err = parse_repo_config_strict(yaml).expect_err("should fail");
        let msg = format!("{err}");
        assert!(msg.contains("enabld"), "{msg}");
        assert!(msg.contains("valid keys"), "{msg}");
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn strict_lists_multiple_unknown_keys_alphabetically() {
        let yaml = "ignord: x\nbogus: 1\n";
        let err = parse_repo_config_strict(yaml).expect_err("should fail");
        let msg = format!("{err}");
        // Sorted alphabetically.
        let bogus_pos = msg.find("bogus").expect("bogus");
        let ignord_pos = msg.find("ignord").expect("ignord");
        assert!(bogus_pos < ignord_pos, "{msg}");
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn strict_rejects_retired_linter_keys() {
        let yaml = "mode: linter_only\ndisabled_tools:\n  - ruff\n";
        let err = parse_repo_config_strict(yaml).expect_err("retired keys should fail");
        let msg = format!("{err}");
        assert!(msg.contains("disabled_tools"), "{msg}");
        assert!(msg.contains("mode"), "{msg}");
        parse_repo_config_strict("pre_merge_checks: [old]").expect_err("retired list");
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn strict_propagates_value_level_errors_through_serde() {
        let yaml = "enabled: not_a_bool\n";
        let err = parse_repo_config_strict(yaml).expect_err("should fail");
        assert!(matches!(err, RepoConfigStrictError::Parse(_)));
    }

    #[test]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    #[expect(
        clippy::min_ident_chars,
        reason = "short bindings are read by this test's assertions; renaming them would edit those assertions"
    )]
    #[expect(
        clippy::semicolon_if_nothing_returned,
        reason = "the assertion stays as written"
    )]
    fn strict_rejects_unknown_pr_metadata_check_keys() {
        let yaml =
            "pr_metadata_check:\n  checks:\n    body_requred: true\n    unsupported_nested: true\n";

        let err = parse_repo_config_strict(yaml).expect_err("should fail");
        match err {
            RepoConfigStrictError::UnknownKeys(keys) => {
                assert!(keys.iter().any(|k| k.contains("pr_metadata_check.checks")))
            }
            RepoConfigStrictError::Parse(parse_err) => {
                let msg = parse_err.to_string();
                assert!(
                    msg.contains("body_requred") || msg.contains("unsupported_nested"),
                    "{msg}"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::assert_is_empty,
        reason = "the emptiness assertion stays as written; this lint-only change leaves assertions unedited"
    )]
    #[expect(
        clippy::expect_used,
        reason = "a failed setup, fixture or tool call should fail this test at that line with the labelled message"
    )]
    fn partial_config_merges_with_defaults() {
        let cfg = parse_repo_config("ignored_paths:\n  - vendor/**\n").expect("parse config");
        // Unset fields keep their defaults.
        assert!(cfg.enabled);
        assert!(cfg.guidelines.is_empty());
        assert_eq!(cfg.ignored_paths, vec!["vendor/**"]);
    }
}
