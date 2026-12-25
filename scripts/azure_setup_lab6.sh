#!/usr/bin/env bash
# One-time Azure setup for Lab 6. Run it in Azure Cloud Shell (Bash). Safe to run again.
#
# Creates a resource group, a Container Apps environment, and an identity that GitHub
# Actions uses through OIDC. The app itself is created by .github/workflows/llm-deploy.yml.
#
#   bash scripts/azure_setup_lab6.sh
#   LOCATION=swedencentral bash scripts/azure_setup_lab6.sh
set -euo pipefail

GITHUB_REPO="${GITHUB_REPO:-karajoghly/ai381-churn-api}"
LOCATION="${LOCATION:-italynorth}"
RG="rg-ai381-lab6"
ENV_NAME="cae-ai381-lab6"
IDENTITY="id-github-ai381-lab6"

echo "==> Registering resource providers"
for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.ManagedIdentity; do
  az provider register --namespace "$ns" --wait
done

echo "==> Resource group and Container Apps environment in $LOCATION"
echo "    (policy error? run again with LOCATION=<a region your subscription allows>)"
az group create -n "$RG" -l "$LOCATION" -o none
az containerapp env show -n "$ENV_NAME" -g "$RG" -o none 2>/dev/null ||
  az containerapp env create -n "$ENV_NAME" -g "$RG" -l "$LOCATION" --logs-destination none -o none

echo "==> Identity that trusts the main branch of $GITHUB_REPO"
az identity create -n "$IDENTITY" -g "$RG" -l "$LOCATION" -o none
# Repositories created after 15 July 2026 send a subject that contains numeric IDs:
#   repo:OWNER@OWNER_ID/REPO@REPO_ID:ref:refs/heads/main
# The old form (repo:OWNER/REPO:...) does not match them, and the login fails.
SUBJECT=$(curl -fsS "https://api.github.com/repos/$GITHUB_REPO" | python3 -c '
import json, sys
r = json.load(sys.stdin)
o = r["owner"]
print("repo:%s@%s/%s@%s:ref:refs/heads/main" % (o["login"], o["id"], r["name"], r["id"]))')
echo "    subject: $SUBJECT"
az identity federated-credential create --name github-main --identity-name "$IDENTITY" -g "$RG" \
  --issuer "https://token.actions.githubusercontent.com" --subject "$SUBJECT" \
  --audiences "api://AzureADTokenExchange" -o none

echo "==> The identity may manage $RG only"
PRINCIPAL_ID=$(az identity show -n "$IDENTITY" -g "$RG" --query principalId -o tsv)
az role assignment create --assignee-object-id "$PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal --role Contributor \
  --scope "$(az group show -n "$RG" --query id -o tsv)" -o none

cat <<EOF

Add these in GitHub: Settings -> Secrets and variables -> Actions -> New repository secret

  LAB6_AZURE_CLIENT_ID   $(az identity show -n "$IDENTITY" -g "$RG" --query clientId -o tsv)
  AZURE_TENANT_ID        $(az account show --query tenantId -o tsv)
  AZURE_SUBSCRIPTION_ID  $(az account show --query id -o tsv)
  LLM_API_KEY            a long random value of your own, for example from: openssl rand -hex 24

Delete everything after grading:  az group delete -n $RG
EOF
