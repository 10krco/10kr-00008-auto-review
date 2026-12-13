# AgentCore IAM Notes

This directory is an operator-owned deployment example for the no dedicated
gateway path. The runtime container runs `auto-review agentcore serve` on port
9000 and receives CI invocation payloads at `/invocations`.

Grant the runtime role read access to its normal secret source for Forgejo,
GitHub App, and LLM credentials. Do not bake tokens or private keys into the
image.

The DynamoDB tables are selected with:

- `AGENTCORE_IDEMPOTENCY_DYNAMODB_TABLE`
- `AGENTCORE_HISTORY_DYNAMODB_TABLE`
- `AGENTCORE_LEARNINGS_DYNAMODB_TABLE`
- `AGENTCORE_FINDINGS_DYNAMODB_TABLE` (optional)

The runtime needs these DynamoDB actions on those tables:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "AgentCoreStateTables",
      "Effect": "Allow",
      "Action": [
        "dynamodb:PutItem",
        "dynamodb:UpdateItem",
        "dynamodb:DeleteItem",
        "dynamodb:GetItem",
        "dynamodb:Scan"
      ],
      "Resource": [
        "arn:aws:dynamodb:REGION:ACCOUNT_ID:table/IDEMPOTENCY_TABLE",
        "arn:aws:dynamodb:REGION:ACCOUNT_ID:table/HISTORY_TABLE",
        "arn:aws:dynamodb:REGION:ACCOUNT_ID:table/LEARNINGS_TABLE"
      ]
    },
    {
      "Sid": "AgentCoreFindings",
      "Effect": "Allow",
      "Action": ["dynamodb:Query", "dynamodb:UpdateItem", "dynamodb:DeleteItem"],
      "Resource": "arn:aws:dynamodb:REGION:ACCOUNT_ID:table/FINDINGS_TABLE"
    }
  ]
}
```

Enable DynamoDB Time To Live on the idempotency table using the `expires_at`
attribute. Review history, learnings, and findings have no TTL by default.

Omit the findings statement if the table is disabled. The table uses string
keys `pk` and `sk`. Reads use Query and transactional changes use UpdateItem
and DeleteItem permissions. Keep Scan off this table.
