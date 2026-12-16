//! Dispatch admission and metadata-only review boundaries.
use super::*;
use core::future::ready;
use tokio::time::timeout;

async fn prepared(host: &RecordingReviewHost) -> PreparedReview {
    let snapshot = host.get_pull_request("alice", "widgets", 42).await.unwrap();
    PreparedReview::new(job_at("head"), snapshot)
}

#[tokio::test]
async fn default_completion_dispatches_without_claiming_a_terminal_outcome() {
    let dispatcher = RecordingDispatcher::new();
    let review = prepared(&RecordingReviewHost::default()).await;
    let (complete, done) = oneshot::channel();
    dispatcher
        .dispatch_when_ready_with_completion(
            review.job.pr_key(),
            Box::pin(async move { Some(review) }),
            complete,
        )
        .await;
    assert!(done.await.is_err());
    let jobs = dispatcher.seen.lock().unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].head_sha, "head");
}

#[tokio::test]
async fn inline_dispatch_revalidates_the_prepared_snapshot() {
    let host = Arc::new(RecordingReviewHost::default());
    let mut review = prepared(&host).await;
    review.snapshot.draft = true;
    let dispatcher = InlineDispatcher::new_with_host(
        Arc::<RecordingReviewHost>::clone(&host),
        Arc::new(Router::new()),
    );
    dispatcher
        .dispatch_when_ready(review.job.pr_key(), Box::pin(async move { Some(review) }))
        .await;
    assert_eq!(*host.pr_fetches.lock().unwrap(), 2);
    assert!(host.status_requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn spawning_dispatch_rejects_jobs_for_another_queue_before_fetching() {
    let host = Arc::new(RecordingReviewHost::default());
    let dispatcher = SpawningDispatcher::new_with_host(
        Arc::<RecordingReviewHost>::clone(&host),
        Arc::new(Router::new()),
        "",
        "",
    );
    let review = prepared(&host).await;
    let key = review.job.pr_key();
    for other in [
        PrKey {
            owner: "bob".into(),
            ..key.clone()
        },
        PrKey {
            repo: "other".into(),
            ..key.clone()
        },
        PrKey {
            pr_number: 43,
            ..key
        },
    ] {
        let (complete, done) = oneshot::channel();
        let job = review.clone();
        dispatcher
            .dispatch_when_ready_with_completion(
                other,
                Box::pin(async move { Some(job) }),
                complete,
            )
            .await;
        assert!(timeout(Duration::from_secs(5), done)
            .await
            .unwrap()
            .is_err());
        assert_eq!(*host.pr_fetches.lock().unwrap(), 1);
    }
}

#[tokio::test]
async fn queue_wait_counts_only_contended_admission() {
    let observer = RecordingObserver::default();
    let limit = Arc::new(Semaphore::new(1));
    let permit = acquire_review_permit(Some(&limit), Some(&observer))
        .await
        .unwrap();
    assert!(observer.seen.lock().unwrap().is_empty());
    let next = acquire_review_permit(Some(&limit), Some(&observer));
    tokio::pin!(next);
    tokio::select! {
        biased;
        _ = &mut next => panic!("worker already occupied"),
        () = ready(()) => {}
    }
    drop(permit);
    let _second = timeout(Duration::from_secs(5), next)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        observer.seen.lock().unwrap().as_slice(),
        [ReviewObservation::QueueWait]
    ));
}

#[tokio::test]
async fn metadata_recheck_skips_ineligible_snapshots_before_loading_config() {
    let host = Arc::new(RecordingReviewHost::default());
    let history = Arc::new(InMemoryReviewHistory::new());
    let dispatcher = InlineDispatcher::new_with_host(
        Arc::<RecordingReviewHost>::clone(&host),
        Arc::new(Router::new()),
    )
    .with_history(Arc::<InMemoryReviewHistory>::clone(&history));
    let key = job_at("head").pr_key();
    for (draft, merged, state, head) in [
        (true, false, "open", "head"),
        (false, true, "open", "head"),
        (false, false, "closed", "head"),
        (false, false, "open", ""),
    ] {
        let mut pr = prepared(&host).await.snapshot;
        pr.draft = draft;
        pr.merged = merged;
        pr.state = state.into();
        pr.head.sha = head.into();
        *host.pr_snapshot_override.lock().unwrap() = Some(*pr);
        history.record(&key, head).await.unwrap();
        dispatcher.dispatch_metadata_recheck(key.clone()).await;
        assert!(host.file_requests.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn metadata_recheck_stops_before_inventory_when_policy_is_invalid_or_disabled() {
    let key = job_at("head").pr_key();
    let history = Arc::new(InMemoryReviewHistory::new());
    history.record(&key, "head").await.unwrap();
    for config in [
        "enabled: [",
        "enabled: false",
        "pr_metadata_check: {enabled: false}",
    ] {
        let host = Arc::new(metadata_host("COMMENT", 0, config));
        let dispatcher = InlineDispatcher::new_with_host(
            Arc::<RecordingReviewHost>::clone(&host),
            Arc::new(Router::new()),
        )
        .with_history(Arc::<InMemoryReviewHistory>::clone(&history));
        dispatcher.dispatch_metadata_recheck(key.clone()).await;
        assert!(!host.file_requests.lock().unwrap().is_empty());
        assert!(!*host.inventory_seen.lock().unwrap(), "{config}");
    }
}

#[tokio::test]
async fn spawning_dispatch_rechecks_metadata_for_reviewed_head() {
    let host = Arc::new(metadata_host("COMMENT", 0, ""));
    let history = Arc::new(InMemoryReviewHistory::new());
    let key = job_at("head").pr_key();
    history.record(&key, "head").await.unwrap();
    let cheap = Arc::new(CannedProvider::new(vec![
        r#"{"passed":false,"rationale":"vague","offending_text":"title"}"#,
    ]));
    let dispatcher = SpawningDispatcher::new_with_host(
        Arc::<RecordingReviewHost>::clone(&host),
        Arc::new(Router::new().with(ModelTier::Cheap, cheap)),
        "",
        "",
    )
    .with_history(history);
    dispatcher.dispatch_metadata_recheck(key).await;
    timeout(Duration::from_secs(5), host.review_published.notified())
        .await
        .unwrap();
    assert_eq!(
        host.review_requests.lock().unwrap()[0].3.event,
        ar_forge::ReviewEvent::RequestChanges
    );
}
