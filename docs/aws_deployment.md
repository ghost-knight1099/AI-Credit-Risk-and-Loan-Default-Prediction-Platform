# Optional AWS deployment guide

The application runs locally without AWS. This guide outlines an optional deployment,
starting with model storage in S3 while inference stays local. AWS resources can incur charges.

## Artifact storage

1. Select an AWS Region and review current S3 storage, request and transfer prices. Create a private
   bucket with Block Public Access, SSE-S3 encryption and versioning. Set a lifecycle policy for
   noncurrent model versions and incomplete multipart uploads.
2. Write a release manifest with the model version, schema, scikit-learn version, dataset archive
   SHA-256 and checksums of the exact files. Upload under `credit-risk/releases/<model-version>/`.
   Keep the raw dataset and audit records out of the artifact bucket.
3. Use a runtime role with read permissions restricted to the release prefix. For example, add the
   following identity policy statement after substituting your actual bucket and release prefix.
   Give artifact upload permission to a separate release role.

```json
{
  "Effect": "Allow",
  "Action": ["s3:GetObject", "s3:GetObjectVersion"],
  "Resource": "arn:aws:s3:::YOUR_PRIVATE_BUCKET/credit-risk/releases/YOUR_RELEASE/*"
}
```

4. Pin the expected release and integrity manifest before downloading weights. Confirm artifact hashes
   and versions before deserializing. Use role credentials supplied by AWS.

See [S3 access control](https://docs.aws.amazon.com/AmazonS3/latest/userguide/access-control-block-public-access.html)
and [versioned lifecycle configuration](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html).

## Optional training and inference

- **SageMaker training.** Package the CPU training entry point and configure read access to the
  training input and write access to a dedicated output prefix. Use one CPU instance, a bounded
  `MaxRuntimeInSeconds`, retention-limited CloudWatch logs and a cost tag. Before deployment, check
  current pricing for the chosen instance and Region. Estimate a ceiling from the configured runtime,
  instance count and hourly price, and add expected storage and logs. No Region or instance was
  selected for this local project. [Stopping condition](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html)
  · [SageMaker pricing](https://aws.amazon.com/sagemaker-ai/pricing/).
- **Inference.** Retain local inference by default. If remote access is approved, prototype a
  Lambda container and API Gateway integration only after measuring dependency size, cold-start
  latency and access to a private PostgreSQL audit store. Add an ASGI adapter, authentication,
  request quotas, a dedicated DB role, encrypted secret delivery and a concurrency cap.
  Validate all five routes using the hypothetical payload and confirm an audit row for each successful
  scoring call. [Lambda container requirements](https://docs.aws.amazon.com/lambda/latest/dg/images-create.html).
- **Glue.** The single UCI workbook is small and has no distributed ETL requirement.

## Costs and teardown

Tag all resources for attribution. Set an AWS Budget alert before publishing infrastructure.
Alerts report spending after it accrues and do not enforce a hard spending cap. After testing, remove
API Gateway stages, functions, Lambda images, test database resources and snapshots, networking
resources created exclusively for the demo, CloudWatch log groups and IAM roles created for the project.
Stop running jobs. Delete the model prefix or bucket only after checking retention needs, including
all object versions and delete markers. Confirm deletion in each Region used. [AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html).
