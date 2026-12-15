//! Consistent reads and conditional writes over the AWS SDK.
#![expect(
    clippy::pattern_type_mismatch,
    reason = "Destructure borrowed enum variants without ref bindings, which clippy::ref_patterns forbids"
)]
use crate::dynamodb_findings::{Change, DynamoDbFindingStoreClient, Recent};

use crate::sqlite_learnings::vec_f32_to_bytes;
use alloc::collections::BTreeMap;
use async_trait::async_trait;
use aws_sdk_dynamodb::operation::update_item::UpdateItemError;
use aws_sdk_dynamodb::primitives::Blob;
use aws_sdk_dynamodb::{
    operation::transact_write_items::TransactWriteItemsError,
    types::{AttributeValue, Delete, TransactWriteItem, Update},
    Client,
};
use core::fmt::Debug;
use sqlx::Error;
use std::collections::HashMap;

#[async_trait]
impl DynamoDbFindingStoreClient for Client {
    #[inline]
    async fn query(
        &self,
        table: &str,
        pk: &str,
        prefix: &str,
    ) -> Result<BTreeMap<String, String>, Error> {
        let mut result = BTreeMap::new();
        let mut cursor = None;
        loop {
            let response = self
                .query()
                .table_name(table)
                .consistent_read(true)
                .key_condition_expression("pk = :pk AND begins_with(sk, :prefix)")
                .expression_attribute_values(":pk", AttributeValue::S(pk.into()))
                .expression_attribute_values(":prefix", AttributeValue::S(prefix.into()))
                .set_exclusive_start_key(cursor)
                .send()
                .await
                .map_err(failed)?;
            for item in response.items() {
                let read = |key: &str| {
                    item.get(key)
                        .and_then(|value| value.as_s().ok())
                        .cloned()
                        .ok_or_else(|| failed(()))
                };
                result.insert(read("sk")?, read("payload")?);
            }
            cursor = response.last_evaluated_key.filter(|key| !key.is_empty());
            if cursor.is_none() {
                return Ok(result);
            }
        }
    }

    #[inline]
    async fn recent(
        &self,
        table: &str,
        pk: &str,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<(Vec<Recent>, Option<String>), Error> {
        let start = cursor.map(|sk| {
            HashMap::from([
                ("pk".into(), AttributeValue::S(pk.into())),
                ("sk".into(), AttributeValue::S(sk.into())),
            ])
        });
        let page = self
            .query()
            .table_name(table)
            .consistent_read(true)
            .key_condition_expression("pk = :pk AND begins_with(sk, :prefix)")
            .expression_attribute_values(":pk", AttributeValue::S(pk.into()))
            .expression_attribute_values(":prefix", AttributeValue::S("RECENT#".into()))
            .scan_index_forward(false)
            .limit(i32::try_from(limit).map_err(failed)?)
            .set_exclusive_start_key(start)
            .send()
            .await
            .map_err(failed)?;
        let mut items = Vec::new();
        for item in page.items() {
            let string = |name: &str| item.get(name).and_then(|value| value.as_s().ok()).cloned();
            items.push(Recent {
                sk: string("sk").ok_or_else(|| failed(()))?,
                outcome: string("payload").ok_or_else(|| failed(()))?,
                embedding_model: string("embedding_model"),
                embedding: item
                    .get("embedding")
                    .and_then(|value| value.as_b().ok())
                    .map(|blob| blob.as_ref().to_vec()),
            });
        }
        let next = page
            .last_evaluated_key()
            .and_then(|key| key.get("sk"))
            .and_then(|value| value.as_s().ok())
            .cloned();
        Ok((items, next))
    }
    #[inline]
    async fn write(&self, table: &str, changes: Vec<Change>) -> Result<bool, Error> {
        // A single outcome edit needs only UpdateItem. Compare the exact
        // marker snapshot (including every source) used to decide eligibility.
        if let [Change {
            pk,
            sk,
            embedding: None,
            before: Some(old),
            after: Some(new),
        }] = changes.as_slice()
        {
            let response = self
                .update_item()
                .table_name(table)
                .key("pk", AttributeValue::S(pk.clone()))
                .key("sk", AttributeValue::S(sk.clone()))
                .update_expression("SET #body = :new")
                .condition_expression("#body = :old")
                .expression_attribute_names("#body", "payload")
                .expression_attribute_values(":old", AttributeValue::S(old.clone()))
                .expression_attribute_values(":new", AttributeValue::S(new.clone()))
                .send()
                .await;
            return match response {
                Ok(_) => Ok(true),
                Err(error)
                    if error
                        .as_service_error()
                        .is_some_and(UpdateItemError::is_conditional_check_failed_exception) =>
                {
                    Ok(false)
                }
                Err(error) => Err(failed(error)),
            };
        }
        let items = changes
            .into_iter()
            .map(|change| transaction(table, change))
            .collect::<Result<Vec<_>, _>>()?;
        match self
            .transact_write_items()
            .set_transact_items(Some(items))
            .send()
            .await
        {
            Ok(_) => Ok(true),
            Err(error)
                if matches!(error.as_service_error(),Some(TransactWriteItemsError::TransactionCanceledException(cancel))
            if cancel.cancellation_reasons().iter().any(|reason|matches!(reason.code(),Some("ConditionalCheckFailed"|"TransactionConflict")))) =>
            {
                Ok(false)
            }
            Err(error) => Err(failed(error)),
        }
    }
}

/// Avoid exposing request or item contents on the error path.
fn failed(_: impl Debug) -> Error {
    Error::Protocol("DynamoDB findings request failed".into())
}

/// Translate one conditional replacement or deletion for an atomic batch.
fn transaction(table: &str, change: Change) -> Result<TransactWriteItem, Error> {
    let key = HashMap::from([
        ("pk".into(), AttributeValue::S(change.pk)),
        ("sk".into(), AttributeValue::S(change.sk)),
    ]);
    let request = TransactWriteItem::builder();
    if let Some(after) = change.after {
        let mut update = Update::builder()
            .table_name(table)
            .set_key(Some(key))
            .update_expression("SET #body = :new")
            .expression_attribute_names("#body", "payload")
            .expression_attribute_values(":new", AttributeValue::S(after));
        if let Some(vector) = change.embedding {
            update = update
                .update_expression(
                    "SET #body = :new, #text = :text, #vector = :embedding, #model = :model",
                )
                .expression_attribute_names("#text", "embed_text")
                .expression_attribute_names("#vector", "embedding")
                .expression_attribute_names("#model", "embedding_model")
                .expression_attribute_values(":text", AttributeValue::S(vector.embed_text))
                .expression_attribute_values(
                    ":embedding",
                    AttributeValue::B(Blob::new(vec_f32_to_bytes(&vector.embedding))),
                )
                .expression_attribute_values(":model", AttributeValue::S(vector.embedding_model));
        }
        update = if let Some(old) = change.before {
            update
                .condition_expression("#body = :old")
                .expression_attribute_values(":old", AttributeValue::S(old))
        } else {
            update.condition_expression("attribute_not_exists(pk)")
        };
        Ok(request.update(update.build().map_err(failed)?).build())
    } else {
        let delete = Delete::builder()
            .table_name(table)
            .set_key(Some(key))
            .condition_expression("#body = :old")
            .expression_attribute_names("#body", "payload")
            .expression_attribute_values(
                ":old",
                AttributeValue::S(change.before.ok_or_else(|| failed(()))?),
            )
            .build()
            .map_err(failed)?;
        Ok(request.delete(delete).build())
    }
}
