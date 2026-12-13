"""Check that this AWS account can call a Claude model on Amazon Bedrock.

Usage:
    python3 check_bedrock.py [region]

Default region: eu-west-2 (London). Uses your normal AWS credentials
(environment, ~/.aws profile or SSO). It sends one short test message and
prints the model ID to put in .env as BEDROCK_MODEL_ID. No patient data.
"""

import sys

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

region = sys.argv[1] if len(sys.argv) > 1 else "eu-west-2"
print(f"Region: {region}")

try:
    identity = boto3.client("sts", region_name=region).get_caller_identity()
    print(f"AWS account: {identity['Account']}  ({identity['Arn']})")
except NoCredentialsError:
    sys.exit("No AWS credentials found. Run `aws configure` or `aws sso login` first.")

bedrock = boto3.client("bedrock", region_name=region)
runtime = boto3.client("bedrock-runtime", region_name=region)

# Inference profiles (e.g. eu.anthropic...) are how newer Claude models are
# called from most regions, so try those first, newest first.
candidates = []
try:
    paginator = bedrock.get_paginator("list_inference_profiles")
    for page in paginator.paginate():
        for p in page["inferenceProfileSummaries"]:
            if "anthropic" in p["inferenceProfileId"]:
                candidates.append(p["inferenceProfileId"])
except ClientError as e:
    print(f"Couldn't list inference profiles: {e.response['Error']['Code']}")

try:
    for m in bedrock.list_foundation_models(byProvider="Anthropic")["modelSummaries"]:
        if "ON_DEMAND" in m.get("inferenceTypesSupported", []):
            candidates.append(m["modelId"])
except ClientError as e:
    print(f"Couldn't list foundation models: {e.response['Error']['Code']}")

candidates = sorted(set(candidates), reverse=True)
if not candidates:
    sys.exit("No Anthropic models or inference profiles visible in this region.")

print(f"\nFound {len(candidates)} Claude model IDs or profiles. Trying a test call...")
for model_id in candidates:
    try:
        resp = runtime.converse(
            modelId=model_id,
            messages=[{"role": "user", "content": [{"text": "Reply with the single word: ready"}]}],
            inferenceConfig={"maxTokens": 10, "temperature": 0},
        )
        text = resp["output"]["message"]["content"][0]["text"].strip()
        print(f"  OK   {model_id}  -> {text!r}")
        print(f"\nBedrock works. Put this in .env:\nBEDROCK_MODEL_ID={model_id}\nAWS_REGION={region}")
        break
    except ClientError as e:
        print(f"  --   {model_id}  ({e.response['Error']['Code']})")
else:
    print(
        "\nNo test call succeeded. If every line says AccessDeniedException, open the "
        "Bedrock console > Model access and request access to an Anthropic Claude model "
        "(it asks for a short use-case form), then run this again. You can still run the "
        "prototype in offline mode meanwhile."
    )
