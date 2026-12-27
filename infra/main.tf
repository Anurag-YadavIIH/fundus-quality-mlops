# Everything that phase 4 creates on AWS. `terraform destroy` removes all of it.
# First apply: leave first_image empty. Second apply: give the image that the first release built.

terraform {
  required_version = ">= 1.9"
  # The state holds account details. Its path is given at init, outside this repository.
  backend "local" {}
  required_providers {
    aws = { source = "hashicorp/aws", version = "6.75.0" }
  }
}

provider "aws" {
  region = "ap-south-1"
  default_tags { tags = { project = "fundus-quality-mlops" } }
}

variable "repository" {
  description = "Who may release: owner@id/name@id. Get it with gh api repos/OWNER/NAME/actions/oidc/customization/sub"
  type        = string
}

variable "alert_email" {
  description = "Gets the budget alerts. Give it on the command line, never in a file here."
  type        = string
  sensitive   = true
}

variable "first_image" {
  type    = string
  default = ""
}

data "aws_caller_identity" "me" {}

locals {
  name     = "fundus-quality"
  account  = data.aws_caller_identity.me.account_id
  aliases  = var.first_image == "" ? [] : ["next", "live"]
  function = "arn:aws:lambda:ap-south-1:${local.account}:function:${local.name}"
}

# A warning, not a stop. The account is on the free plan, so credits pay and nothing is charged.
# Credits are left out of the sum here. Without that, the sum would stay at zero.
resource "aws_budgets_budget" "month" {
  name         = local.name
  budget_type  = "COST"
  limit_amount = "1"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  cost_types {
    include_credit = false
    include_refund = false
  }
  dynamic "notification" {
    for_each = [0.01, 0.5, 1]
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value
      threshold_type             = "ABSOLUTE_VALUE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = [var.alert_email]
    }
  }
}

resource "aws_ecr_repository" "images" {
  name                 = local.name
  image_tag_mutability = "IMMUTABLE"
  force_delete         = true
}

resource "aws_ecr_lifecycle_policy" "images" {
  repository = aws_ecr_repository.images.name
  policy = jsonencode({ rules = [{
    rulePriority = 1
    description  = "Keep the last five releases"
    selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 5 }
    action       = { type = "expire" }
  }] })
}

resource "aws_s3_bucket" "models" {
  bucket        = "${local.name}-models-${local.account}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_iam_role" "service" {
  name = "${local.name}-service"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "service" {
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 7
}

resource "aws_iam_role_policy" "service" {
  name = "write-its-own-log"
  role = aws_iam_role.service.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
      Resource = "${aws_cloudwatch_log_group.service.arn}:*"
    }]
  })
}

resource "aws_lambda_function" "service" {
  count         = var.first_image == "" ? 0 : 1
  function_name = local.name
  role          = aws_iam_role.service.arn
  package_type  = "Image"
  image_uri     = var.first_image
  memory_size   = 2048
  timeout       = 30
  publish       = true
  depends_on    = [aws_iam_role_policy.service]
  lifecycle { ignore_changes = [image_uri] } # releases change it
}

# "next" is tried first. "live" is what people use. A rollback moves "live" back.
resource "aws_lambda_alias" "service" {
  for_each         = toset(local.aliases)
  name             = each.key
  function_name    = aws_lambda_function.service[0].function_name
  function_version = aws_lambda_function.service[0].version
  lifecycle { ignore_changes = [function_version] }
}

resource "aws_lambda_function_url" "service" {
  for_each           = aws_lambda_alias.service
  function_name      = each.value.function_name
  qualifier          = each.value.name
  authorization_type = "AWS_IAM"
}

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

resource "aws_iam_role" "release" {
  name                 = "${local.name}-release"
  max_session_duration = 3600
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRoleWithWebIdentity"
      Principal = { Federated = aws_iam_openid_connect_provider.github.arn }
      Condition = { StringEquals = {
        "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
        "token.actions.githubusercontent.com:sub" = "repo:${var.repository}:ref:refs/heads/main"
      } }
    }]
  })
}

resource "aws_iam_role_policy" "release" {
  name = "release-this-service-only"
  role = aws_iam_role.release.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "ecr:GetAuthorizationToken", Resource = "*" }, # AWS allows no less
      {
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:CompleteLayerUpload",
          "ecr:GetDownloadUrlForLayer", "ecr:InitiateLayerUpload", "ecr:PutImage",
          "ecr:UploadLayerPart",
        ]
        Resource = aws_ecr_repository.images.arn
      },
      { Effect = "Allow", Action = "s3:GetObject", Resource = "${aws_s3_bucket.models.arn}/*" },
      {
        Effect = "Allow"
        Action = [
          "lambda:GetAlias", "lambda:GetFunction", "lambda:GetFunctionConfiguration",
          "lambda:GetFunctionUrlConfig", "lambda:InvokeFunction", "lambda:InvokeFunctionUrl",
          "lambda:PublishVersion", "lambda:UpdateAlias", "lambda:UpdateFunctionCode",
        ]
        Resource = [local.function, "${local.function}:*"]
      },
    ]
  })
}

output "role" { value = aws_iam_role.release.arn }
output "registry" { value = aws_ecr_repository.images.repository_url }
output "bucket" { value = aws_s3_bucket.models.bucket }
output "urls" { value = { for name, one in aws_lambda_function_url.service : name => one.function_url } }
