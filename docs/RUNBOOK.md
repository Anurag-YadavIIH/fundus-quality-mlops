# Runbook

For the person who looks after the service. Research only, not a medical device. The rules behind each step are in `docs/PROTOCOL.md`.

**State:** the AWS copy was removed on 2026-12-28. The AWS steps apply only if it is built again. Steps marked "tested" have been run. The others are not verified.

## First, which copy?

| Copy | Address | Watched by |
|---|---|---|
| Laptop, in Docker | `http://127.0.0.1:8000` | Prometheus on port 9090 and Grafana on port 3000 |
| AWS Lambda, Mumbai | Two private addresses, `next` and `live`. Each call must be signed | The checks in the release job, and the log `/aws/lambda/fundus-quality` |

`GET /health` gives the model version that is really running. Look at it before anything else.

## What each alert asks for

| Alert | Meaning | Do this |
|---|---|---|
| `Down` | No answer for 30 seconds | Roll back |
| `ServerErrors` | Over 1% of requests fail for 5 minutes | Roll back, then look for `"error"` in the log |
| `Slow` | p95 time over the limit for 5 minutes | Look at the processor and memory first. Roll back if a release came just before |
| `Drift` | The last 200 photos do not look like the reference | **Do not roll back.** See below |

A `4xx` answer is not a failure. The service refused a file that is too large, damaged, or not a retina photo.

## Roll back on AWS

A release job that fails its live check rolls back by itself. By hand, move `live` to the last release that worked.

**Do not just subtract one.** Broken releases have numbers too. Release 3 was broken on purpose for the drill, so from release 4 go back to release 2. The last successful release log says it: the number after "live is release".

Point `next` at that release first, and call `/health` on the `next` address. Then move `live`:

```bash
aws lambda get-alias --function-name fundus-quality --name live --query FunctionVersion
aws lambda update-alias --function-name fundus-quality --name next --function-version NUMBER
aws lambda update-alias --function-name fundus-quality --name live --function-version NUMBER
```

After that, call `/health` on the `live` address and check the model version. Nothing is built again, so it takes seconds.

## Roll back on the laptop

Point `FUNDUSQ_SERVED` at the folder of the version before, and start again:

```powershell
$env:FUNDUSQ_SERVED = "D:/fundusq_work/served/2"
docker compose up --detach --wait
```

## A drift alert

1. One alert is weak evidence. In normal traffic PSI raised a false alert in 14.1% of windows and KS in 6.0%, against a limit of 5% (`docs/PHASE_5_PLAN.md`).
2. See which signal is over its limit in Grafana. The visible area alone is often a matter of cropping.
3. Wait for the next judgement, 50 photos later. If both measures stay over the limit, go on.
4. The alert shows that the photos changed. It does not show that the grades are wrong. Get labels for some new photos.
5. `fundusq request` writes a retraining request. Nothing is trained until a person puts a name and a date in it.
6. If Reject sensitivity on the labelled photos is under 0.80, roll back.

The window lives in memory. It is empty after a restart, and each Lambda copy has its own.

## A blocked release

The `quality` job prints every reason after `BLOCKED:`. It runs before anything signs in to AWS, so nothing has changed there.

| Reason | Cause |
|---|---|
| no service check for this model file | `fundusq check` was not run for this version, or the file changed |
| the service does not agree with the original model | Look at `reports/service_vN.json` |
| no gate result approves these weights | This model did not pass the promotion rule |
| the cut-off is not the approved one | The service was checked with another Reject cut-off than the one that passed the gate |
| a file is not the approved file | The bucket holds another `model.onnx`, `model.json` or `drift.json` than the one that was checked. This one stops in the `release` job, before the image is built |
| Reject sensitivity is under 0.85 | The safety floor. There is no way round it |

Do not edit a report to get past this. Fix the model, or release another version.

## Remove everything from AWS

```bash
python scripts/teardown.py            # shows what is there and changes nothing
python scripts/teardown.py --destroy  # removes it, then looks for anything left
```

Tested on 2026-12-27 with the empty setup, and used on 2026-12-28 for the real one: 16 items removed, nothing left. It exits with an error if something remains. The free plan ends in mid January 2027 and then AWS closes the account, so do this before.
