//! In-memory conditional writes and key queries. No scan capability.
use alloc::collections::BTreeMap;
use ar_index::dynamodb_findings::{Change, DynamoDbFindingStoreClient, Recent};
use ar_index::findings::FindingEmbedding;
use async_trait::async_trait;
use core::error::Error;
use core::future::Future;
use core::mem::take;
use tokio::sync::{Mutex, Notify};

/// Items and observed reads, shared by independent store instances.
#[derive(Default)]
pub struct Fake {
    /// Fail once after this many successful transactions.
    pub interrupt: Mutex<Option<usize>>,
    /// Partition and sort key to serialized payload.
    pub items: Mutex<BTreeMap<(String, String), String>>,
    /// Pause a writer once the requested number of transactions commits.
    pub pause_after: Mutex<Option<usize>>,
    /// Hold the next write before checking conditions.
    pub pause_before: Mutex<bool>,
    /// Let a concurrent client run while the first writer is waiting.
    pub paused: Notify,
    /// Key conditions sent to the fake.
    pub reads: Mutex<Vec<(String, String)>>,
    /// Release the waiting client.
    pub resume: Notify,
    /// Immutable binary attributes survive payload-only updates.
    pub vectors: Mutex<BTreeMap<(String, String), FindingEmbedding>>,
}

impl Fake {
    /// Run the competing operation only while the first writer is blocked.
    /// A skipped write must fail the test instead of stranding the other client.
    pub async fn interleave(
        &self,
        writer: impl Future<Output = Result<(), sqlx::Error>>,
        competing: impl Future<Output = Result<(), sqlx::Error>>,
    ) -> Result<(), sqlx::Error> {
        tokio::pin!(writer);
        tokio::select! {
            () = self.paused.notified() => {}
            result = &mut writer => {
                result?;
                return Err(sqlx::Error::Protocol("writer finished before pause".into()));
            }
        }
        competing.await?;
        self.resume.notify_one();
        writer.await
    }

    /// Even the largest fixture (135 findings) needs only tens of reads.
    /// Bound retries by work so a stalled purge fails regardless of CI speed.
    async fn record_read(&self, pk: &str, prefix: &str) {
        let mut reads = self.reads.lock().await;
        assert!(
            reads.len() < 256,
            "DynamoDB query budget exhausted at {prefix}"
        );
        reads.push((pk.into(), prefix.into()));
    }
}

#[async_trait]
impl DynamoDbFindingStoreClient for Fake {
    async fn query(
        &self,
        table: &str,
        pk: &str,
        prefix: &str,
    ) -> Result<BTreeMap<String, String>, sqlx::Error> {
        assert_eq!(table, "findings");
        self.record_read(pk, prefix).await;
        Ok(self
            .items
            .lock()
            .await
            .iter()
            .filter(|pair| pair.0 .0 == pk && pair.0 .1.starts_with(prefix))
            .map(|(key, value)| (key.1.clone(), value.clone()))
            .collect())
    }
    #[expect(
        clippy::little_endian_bytes,
        reason = "simulate the binary finding format"
    )]
    async fn recent(
        &self,
        table: &str,
        pk: &str,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Recent>, Option<String>), sqlx::Error> {
        assert_eq!(table, "findings");
        assert!(limit > 0, "DynamoDB requires a positive query limit");
        self.record_read(pk, "RECENT#").await;
        let items = self.items.lock().await;
        let vectors = self.vectors.lock().await;
        let rows: Vec<_> = items
            .iter()
            .rev()
            .filter(|pair| {
                pair.0 .0 == pk
                    && pair.0 .1.starts_with("RECENT#")
                    && cursor.is_none_or(|last| pair.0 .1.as_str() < last)
            })
            .take(limit)
            .map(|(key, outcome)| Recent {
                sk: key.1.clone(),
                outcome: outcome.clone(),
                embedding_model: vectors
                    .get(key)
                    .map(|vector| vector.embedding_model.clone()),
                embedding: vectors.get(key).map(|vector| {
                    vector
                        .embedding
                        .iter()
                        .flat_map(|value| value.to_le_bytes())
                        .collect()
                }),
            })
            .collect();
        let next = if rows.len() == limit {
            rows.last().map(|row| row.sk.clone())
        } else {
            None
        };
        Ok((rows, next))
    }
    async fn write(&self, table: &str, changes: Vec<Change>) -> Result<bool, sqlx::Error> {
        assert_eq!(table, "findings");
        assert!(
            changes.len() <= 100,
            "transaction has {} actions",
            changes.len()
        );
        {
            let mut n = self.interrupt.lock().await;
            if let Some(left) = *n {
                *n = left.checked_sub(1);
                if n.is_none() {
                    return Err(sqlx::Error::Protocol("offline".into()));
                }
            }
        }
        if take(&mut *self.pause_before.lock().await) {
            self.paused.notify_one();
            self.resume.notified().await;
        }
        let mut items = self.items.lock().await;
        if changes.iter().any(|change| {
            items.get(&(change.pk.clone(), change.sk.clone())) != change.before.as_ref()
        }) {
            return Ok(false);
        }
        let mut vectors = self.vectors.lock().await;
        for change in changes {
            let key = (change.pk, change.sk);
            if let Some(value) = change.after {
                if let Some(embedding) = change.embedding {
                    vectors.insert(key.clone(), embedding);
                }
                items.insert(key, value);
            } else {
                vectors.remove(&key);
                items.remove(&key);
            }
        }
        drop(vectors);
        drop(items);
        let mut pause = self.pause_after.lock().await;
        if let Some(left) = *pause {
            *pause = left.checked_sub(1);
            if *pause == Some(0) {
                *pause = None;
                drop(pause);
                self.paused.notify_one();
                self.resume.notified().await;
            }
        }
        Ok(true)
    }
}

fn local_store(server: &wiremock::MockServer) -> ar_index::DynamoDbFindingStore {
    use ar_index::DynamoDbFindingStore;
    use aws_sdk_dynamodb::config::{BehaviorVersion, Credentials, Region};
    let config = aws_sdk_dynamodb::Config::builder()
        .behavior_version(BehaviorVersion::latest())
        .credentials_provider(Credentials::new(
            "fixture", "fixture", None, None, "fixture",
        ))
        .region(Region::new("us-east-1"))
        .endpoint_url(server.uri())
        .build();
    DynamoDbFindingStore::new(aws_sdk_dynamodb::Client::from_conf(config), "findings")
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert the repeated cursor error"
)]
async fn empty_history_pages_require_advancing_cursors() -> Result<(), Box<dyn Error>> {
    use ar_index::FindingStore as _;
    use serde_json::json;
    use wiremock::matchers::header;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    for second in ["RECENT#1", "RECENT#2"] {
        let server = MockServer::start().await;
        let query = || header("x-amz-target", "DynamoDB_20120810.Query");
        for key in ["RECENT#2", second] {
            let page = json!({"Items":[], "LastEvaluatedKey":{
                "pk":{"S":"REPO#github#o/r"}, "sk":{"S":key}
            }});
            Mock::given(query())
                .respond_with(ResponseTemplate::new(200).set_body_json(page))
                .up_to_n_times(1)
                .expect(1)
                .mount(&server)
                .await;
        }
        // A finite last page keeps an unexpected retry observable.
        let repeated = second == "RECENT#2";
        Mock::given(query())
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"Items":[]})))
            .expect(u64::from(!repeated))
            .mount(&server)
            .await;
        let result = local_store(&server)
            .dismissal_history("github", "o", "r")
            .await;
        if repeated {
            assert!(matches!(result, Err(sqlx::Error::Protocol(_))));
        } else {
            result?;
        }
    }
    Ok(())
}

/// An in-process endpoint checks the SDK wire encoding and page budget.
#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert on the captured transaction"
)]
async fn embeddings_use_binary_and_a_bounded_reverse_query() -> Result<(), Box<dyn Error>> {
    use ar_index::FindingStore as _;
    use serde_json::{json, Value};
    use wiremock::matchers::{body_partial_json, header};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let query = || header("x-amz-target", "DynamoDB_20120810.Query");
    let pk = "REPO#github#o/r";
    let first = "RECENT#09223372036854775818#00000000000000000001#00000000000000000002#Fother";
    let second = "RECENT#09223372036854775818#00000000000000000001#00000000000000000002#Fid";
    let cursor = json!({"pk":{"S":pk},"sk":{"S":first}});
    let pages: [(usize, Value); 2] = [
        (
            5000,
            json!({"Items":[super::attribute(first,"pending")],"LastEvaluatedKey":cursor}),
        ),
        (
            4999,
            json!({"Items":[{
                "sk":{"S":second}, "payload":{"S":"addressed"},
                "embedding":{"B":"AACAPw=="}, "embedding_model":{"S":"model"}
            }]}),
        ),
    ];
    for (budget, page) in pages {
        let mut request = json!({"ConsistentRead":true, "ScanIndexForward":false, "Limit":budget,
            "KeyConditionExpression":"pk = :pk AND begins_with(sk, :prefix)",
            "ExpressionAttributeValues":{":pk":{"S":pk},":prefix":{"S":"RECENT#"}}});
        if budget < 5000 {
            request
                .as_object_mut()
                .ok_or("request")?
                .insert("ExclusiveStartKey".into(), cursor.clone());
        }
        Mock::given(query())
            .and(body_partial_json(request))
            .respond_with(ResponseTemplate::new(200).set_body_json(page))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
    }
    Mock::given(query())
        .and(body_partial_json(
            json!({"ExpressionAttributeValues":{":pk":{"S":pk}}}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"Items":[]})))
        .expect(2)
        .with_priority(10)
        .mount(&server)
        .await;
    Mock::given(header(
        "x-amz-target",
        "DynamoDB_20120810.TransactWriteItems",
    ))
    .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
    .expect(1)
    .mount(&server)
    .await;
    let store = local_store(&server);
    let (run, findings) = super::fixture();
    store
        .record_embedded_findings(&run, &findings, &[super::vector(vec![1.0])])
        .await?;
    let requests = server.received_requests().await.ok_or("no requests")?;
    let write: Value = requests.last().ok_or("no transaction")?.body_json()?;
    let update = write
        .get("TransactItems")
        .and_then(Value::as_array)
        .ok_or("changes")?
        .iter()
        .filter_map(|action| action.get("Update"))
        .find(|change| change.pointer("/Key/sk/S") == Some(&json!(second)))
        .ok_or("time index")?;
    let values = update.get("ExpressionAttributeValues").ok_or("values")?;
    assert_eq!(values.get(":embedding"), Some(&json!({"B":"AACAPw=="})));
    assert_eq!(values.get(":model"), Some(&json!({"S":"model"})));
    assert_eq!(
        values.get(":text"),
        Some(&json!({"S":"correctness: message"}))
    );
    let result = store
        .dismissal_neighbours("github", "o", "r", &[1.0], "model", 1.0, 2, 11, 5)
        .await?;
    assert_eq!(result, [("id".into(), 1, "addressed".into(), 1.0)]);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert atomic publication and removal"
)]
async fn interrupted_purge_hides_all_neighbours_before_cleanup() -> Result<(), Box<dyn Error>> {
    use alloc::sync::Arc;
    use ar_index::{
        findings::{EvaluationSource, Finding, FindingKey},
        DynamoDbFindingStore, FindingStore as _,
    };

    let fake = Arc::new(Fake::default());
    let store = DynamoDbFindingStore::from_parts(Arc::<Fake>::clone(&fake), "findings");
    let (mut run, [finding]) = super::fixture();
    run.findings_posted = 9;
    let findings: Vec<_> = (0..run.findings_posted)
        .map(|n| Finding {
            finding_id: format!("m{n}"),
            ..finding.clone()
        })
        .collect();
    let embeddings = vec![super::vector(vec![1.0]); findings.len()];
    *fake.interrupt.lock().await = Some(1);
    assert!(store
        .record_embedded_findings(&run, &findings, &embeddings)
        .await
        .is_err());
    let changed = vec![super::vector(vec![0.5]); findings.len()];
    assert!(
        matches!(store.record_embedded_findings(&run, &findings, &changed).await,
            Err(sqlx::Error::Protocol(message)) if message=="mismatched DynamoDB review retry")
    );
    assert!(store.record_findings(&run, &findings).await.is_err());
    store
        .record_embedded_findings(&run, &findings, &embeddings)
        .await?;
    let key = FindingKey {
        pr: run.pr.clone(),
        review_id: 2,
        finding_id: "m8".into(),
    };
    store
        .record_addressed(&key, EvaluationSource::Deterministic, 11, None)
        .await?;
    let query = || store.dismissal_neighbours("github", "o", "r", &[1.0], "model", 1.0, 2, 11, 5);
    assert_eq!(query().await?, [("m8".into(), 1, "addressed".into(), 1.0)]);
    *fake.interrupt.lock().await = Some(1);
    assert!(
        matches!(store.purge_older_than(11).await,Err(sqlx::Error::Protocol(message)) if message=="offline")
    );
    assert_eq!(query().await?, []);
    assert!(matches!(
        store.record_embedded_findings(&run, &findings, &embeddings).await,
        Err(sqlx::Error::Protocol(message)) if message == "review retention in progress"
    ));
    // Already hidden runs still need cleanup when the next cutoff moves back.
    assert_eq!(store.purge_older_than(run.posted_at).await?, 1);
    assert_eq!(*fake.vectors.lock().await, BTreeMap::new());
    assert!(fake
        .items
        .lock()
        .await
        .keys()
        .all(|pair| !pair.1.starts_with("RECENT#")));
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "verify the posting budget before visibility filtering"
)]
async fn staged_postings_use_the_same_five_thousand_row_budget() -> Result<(), Box<dyn Error>> {
    use alloc::sync::Arc;
    use ar_index::{DynamoDbFindingStore, FindingStore as _};

    const COUNT: usize = 5000;
    let fake = Arc::new(Fake::default());
    let store = DynamoDbFindingStore::from_parts(Arc::<Fake>::clone(&fake), "findings");
    super::addressed(&store).await?;
    let staged = |key: &str| {
        (
            "REPO#github#o/r".into(),
            format!("RECENT#09223372036854775819#00000000000000000002#00000000000000000003#{key}"),
        )
    };
    {
        let mut items = fake.items.lock().await;
        items.insert(staged("RUN"), "staging".into());
        for n in 1..COUNT {
            items.insert(staged(&format!("F{n}")), "pending".into());
        }
    }
    let query =
        || store.dismissal_neighbours("github", "o", "r", &[1.0, 0.0], "model", 1.0, 2, 11, 5);
    assert_eq!(query().await?.len(), 1);
    fake.items
        .lock()
        .await
        .insert(staged("F0"), "pending".into());
    assert_eq!(query().await?, []);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "verify compatibility with the original two-field run"
)]
async fn legacy_reviews_remain_readable_and_purgeable() -> Result<(), Box<dyn Error>> {
    use alloc::sync::Arc;
    use ar_index::{DynamoDbFindingStore, FindingStore as _};

    let fake = Arc::new(Fake::default());
    let store = DynamoDbFindingStore::from_parts(Arc::<Fake>::clone(&fake), "findings");
    let (run, findings) = super::fixture();
    store.record_findings(&run, &findings).await?;
    {
        let mut items = fake.items.lock().await;
        items.retain(|key, _| !key.1.starts_with("RECENT#"));
        for (key, payload) in items.iter_mut() {
            if key.0 != "RUNS" && key.1.ends_with("#RUN#2") {
                let mut value: serde_json::Value = serde_json::from_str(payload)?;
                value
                    .get_mut("Run")
                    .and_then(serde_json::Value::as_array_mut)
                    .and_then(Vec::pop)
                    .ok_or("run")?;
                *payload = value.to_string();
            }
            if key.1.ends_with("#FINDING#id") {
                let mut value: serde_json::Value = serde_json::from_str(payload)?;
                value
                    .pointer_mut("/Findings/0")
                    .and_then(serde_json::Value::as_object_mut)
                    .and_then(|marker| marker.remove("recent_key"))
                    .ok_or("posting")?;
                *payload = value.to_string();
            }
        }
    }
    assert_eq!(store.findings_for_pr(&run.pr).await?.len(), 1);
    assert_eq!(store.purge_older_than(11).await?, 1);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::panic_in_result_fn,
    reason = "assert fallback preserves all postings and writes no partial vectors"
)]
async fn oversized_embeddings_preserve_the_whole_review() -> Result<(), Box<dyn Error>> {
    use alloc::sync::Arc;
    use ar_index::{findings::Finding, DynamoDbFindingStore, FindingStore as _};

    let fake = Arc::new(Fake::default());
    let store = DynamoDbFindingStore::from_parts(Arc::<Fake>::clone(&fake), "findings");
    let (mut run, [finding]) = super::fixture();
    run.findings_posted = 9;
    let findings: Vec<_> = (0..run.findings_posted)
        .map(|n| Finding {
            finding_id: format!("m{n}"),
            ..finding.clone()
        })
        .collect();
    let mut vectors = vec![super::vector(vec![1.0; 3072]); findings.len()];
    // Only the last item overflows, and only when keys and attribute names count.
    vectors.last_mut().ok_or("last")?.embed_text = "x".repeat(400 * 1024 - 3072 * 4 - 64);
    store
        .record_embedded_findings(&run, &findings, &vectors)
        .await?;
    assert_eq!(store.findings_for_pr(&run.pr).await?.len(), findings.len());
    assert!(fake.vectors.lock().await.is_empty());
    Ok(())
}
