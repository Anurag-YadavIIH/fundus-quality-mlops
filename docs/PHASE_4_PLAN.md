# Phase 4 plan: automated deployment to AWS

Written on 2026-12-27. **Nothing here is running.** No AWS resource is created before Anurag gives a monthly limit in rupees and says yes to the step.

## Where it runs

Prices are for Mumbai (`ap-south-1`), read on 2026-12-27 from the public AWS price list files, which are dated 2026-12-10 to 2026-12-17. Tax is not included.

| Option | Cost when idle | Cost in use | Notes |
|---|---|---|---|
| **Lambda with a container image** | None, only storage | $0.0000166667 for each GB-second, $0.20 for a million requests | A free amount of 400,000 GB-seconds and 1 million requests each month. Slow first answer after a pause. |
| ECS Fargate with a load balancer | About $0.10 an hour, $72 a month | The same | 1 vCPU ($0.04256 an hour), 2 GB ($0.00466 for each GB), a load balancer ($0.0239, plus $0.008 for each capacity unit) and 3 public addresses ($0.005 each) |
| ECS Fargate, no load balancer | About $0.06 an hour, $42 a month | The same | No fixed address, no traffic shift, no simple rollback |
| App Runner | | | Closed to new customers |

**Proposal: Lambda.** The service gets a few hundred test photos, so paying for idle hours makes no sense. Lambda also has numbered versions and an alias that points to the live one, which gives a rollback in seconds.

**Expected cost.** At 2 GB and about 1 second a photo, 1,000 photos cost about $0.034 without the free amount, and nothing with it. Storage for a few images and models is well under $1 a month. The time is an assumption until it is measured on AWS.

## How a release works

```
release.json names a model version, its hash and the report that approved it
        |
1. checks     lint, types, tests, the container test
2. quality    the report must show that this exact model passed the rules in docs/PROTOCOL.md
3. build      the service image, plus the model from a private bucket
4. publish    a new Lambda version. Nobody is sent to it yet.
5. try it     health, version, a drawn retina and a picture that must be refused
6. go live    the alias moves to the new version
7. watch      the same checks again on the live address. If one fails, the alias moves back.
```

- **Blocked release:** a model without a passing report stops at step 2, before anything reaches AWS.
- **Rollback:** a release that passes step 5 and fails step 7 is rolled back by the workflow. Both are recorded with times.

## Safety

- GitHub signs in with OpenID Connect. The role trusts only this repository's `main` branch, and may only push to one image store, read one bucket and update one function.
- The address needs an AWS signature, so it is not open to the public. This also keeps the research-only model from being offered as a public tool.
- The model goes to a private bucket and a private image store in Anurag's own account. The photo terms do not mention weights, so **this needs Anurag's yes**. No real photo is sent to AWS. The checks use drawn photos.
- Logs are deleted after 7 days.
- A budget alert is the first thing created. The teardown script is tested before the first release.

## The limit

A budget alert is a warning, not a stop. What really limits the cost is that nothing runs when nobody calls, the signature on the address, and the teardown on the same day.
