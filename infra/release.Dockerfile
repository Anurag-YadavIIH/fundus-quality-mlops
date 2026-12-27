# The service image, plus one model, for a private image store. Built by release.yml only.
ARG SERVICE
FROM public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0@sha256:17cfd08eff1dfea3f6a9a1e9c65fdac80aa4919b6085e746615530f43f57d2f1 AS adapter
FROM ${SERVICE}
COPY --from=adapter /lambda-adapter /opt/extensions/lambda-adapter
COPY model /model
ENV AWS_LWA_PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/health \
    AWS_LWA_READINESS_CHECK_HEALTHY_STATUS=200 AWS_LWA_ASYNC_INIT=true
