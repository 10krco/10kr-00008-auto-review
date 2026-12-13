//! In-memory conditional writes and key queries. No scan capability.
use alloc::collections::BTreeMap;
use ar_index::dynamodb_findings::{Change, DynamoDbFindingStoreClient};
use async_trait::async_trait;
use tokio::sync::Mutex;

/// Items and observed reads, shared by independent store instances.
#[derive(Default)]
pub struct Fake {
    /// Fail once after this many successful transactions.
    pub interrupt: Mutex<Option<usize>>,
    /// Partition and sort key to serialized payload.
    pub items: Mutex<BTreeMap<(String, String), String>>,
    /// Key conditions sent to the fake.
    pub reads: Mutex<Vec<(String, String)>>,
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
        self.reads.lock().await.push((pk.into(), prefix.into()));
        Ok(self
            .items
            .lock()
            .await
            .iter()
            .filter(|pair| pair.0 .0 == pk && pair.0 .1.starts_with(prefix))
            .map(|(key, value)| (key.1.clone(), value.clone()))
            .collect())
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
        let mut items = self.items.lock().await;
        if changes.iter().any(|change| {
            items.get(&(change.pk.clone(), change.sk.clone())) != change.before.as_ref()
        }) {
            return Ok(false);
        }
        for change in changes {
            let key = (change.pk, change.sk);
            if let Some(value) = change.after {
                items.insert(key, value);
            } else {
                items.remove(&key);
            }
        }
        Ok(true)
    }
}
