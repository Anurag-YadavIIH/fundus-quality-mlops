"""Remove everything that this project made on AWS, then look for anything left.

    python scripts/teardown.py            show what would go, and change nothing
    python scripts/teardown.py --destroy  remove it

The result is evidence for the README. It holds no account number.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable

NAME, REGION = "fundus-quality", "ap-south-1"
ACCOUNT = "<account>"  # filled in when asked, and never printed
TAG = "Key=project,Values=fundus-quality-mlops"
# Each question must come back empty. The tag search misses some kinds, so they are asked for.
LEFT = {
    "anything with our tag": (
        "resourcegroupstaggingapi",
        "get-resources",
        "--tag-filters",
        TAG,
        "--query",
        "ResourceTagMappingList[].ResourceARN",
    ),
    "functions": (
        "lambda",
        "list-functions",
        "--query",
        f"Functions[?FunctionName=='{NAME}'].FunctionName",
    ),
    "image stores": (
        "ecr",
        "describe-repositories",
        "--query",
        f"repositories[?repositoryName=='{NAME}'].repositoryName",
    ),
    "buckets": (
        "s3api",
        "list-buckets",
        "--query",
        f"Buckets[?starts_with(Name, '{NAME}-')].Name",
    ),
    "logs": (
        "logs",
        "describe-log-groups",
        "--log-group-name-prefix",
        f"/aws/lambda/{NAME}",
        "--query",
        "logGroups[].logGroupName",
    ),
    "roles": (
        "iam",
        "list-roles",
        "--query",
        f"Roles[?starts_with(RoleName, '{NAME}-')].RoleName",
    ),
    "sign-in links": (
        "iam",
        "list-open-id-connect-providers",
        "--query",
        "OpenIDConnectProviderList[?contains(Arn, 'token.actions.githubusercontent.com')].Arn",
    ),
    "budgets": (
        "budgets",
        "describe-budgets",
        "--account-id",
        ACCOUNT,
        "--query",
        f"Budgets[?BudgetName=='{NAME}'].BudgetName",
    ),
}


def aws(*args: str) -> str:
    if ACCOUNT in args:
        account = json.loads(aws("sts", "get-caller-identity"))["Account"]
        args = tuple(account if arg == ACCOUNT else arg for arg in args)
    command = ["aws", *args, "--region", REGION, "--output", "json"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def leftovers(ask: Callable[..., str] = aws) -> dict[str, list[str]]:
    """What is still there, by kind. A question that fails is an error, never "nothing"."""
    found = {kind: json.loads(ask(*question) or "[]") or [] for kind, question in LEFT.items()}
    return {
        kind: [re.sub(r"\d{12}", ACCOUNT, name) for name in names]
        for kind, names in found.items()
        if names
    }


def main() -> None:
    destroy = sys.argv[1:] == ["--destroy"]
    if sys.argv[1:] and not destroy:
        sys.exit(__doc__)
    if destroy:
        # Terraform shows its list and asks for "yes" itself.
        subprocess.run(["terraform", "-chdir=infra", "destroy"], check=True)
    found = leftovers()
    for kind, names in found.items():
        print(f"{kind}: {', '.join(names)}")
    if not found:
        print("nothing is left")
    elif destroy:
        sys.exit("NOT CLEAN: see the list above")


if __name__ == "__main__":
    main()
