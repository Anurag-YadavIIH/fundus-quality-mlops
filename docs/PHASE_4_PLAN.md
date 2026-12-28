# Phase 4 plan: automated deployment to AWS

Written on 2026-12-27, before anything was created. What happened is at the end.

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

## A limit of Lambda

Lambda takes at most 6 MB for each request, and a photo grows by a third on the way in. So a photo over about 4.5 MB is refused on AWS, while the same service on the laptop takes 20 MB. None of the 12,543 photos of this project is that large. This is good enough to show releases and rollbacks. A real clinic system would send large photos through storage.

## The free plan

Added on 2026-12-27, before anything was created. The billing page says "Your free plan account does not get charged". It showed $139.61 in credits and 17 days left on 2026-12-27.

From the AWS pages on [choosing a plan](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html), read on the same day:

- The free plan makes no charges. Use beyond the monthly free amounts comes out of the credits.
- It ends after six months, or when the credits run out. The account then closes. So everything here has to be finished, recorded and removed before mid January 2027.
- Joining AWS Organizations, among other things, turns it into a paid plan. Nothing here does that.
- Some services are left out. Whether each one that we need is allowed is **not verified** until the first apply.

This makes the choice of Lambda firmer: a load balancer would use up credits every hour, also when nobody calls.

## The limit

Set by Anurag on 2026-12-27: it stays free. No real money is spent. The budget alert writes at the first cent of use, counted before credits. Anything that would need the paid plan stops the work until Anurag says yes.

A budget alert is a warning, not a stop. What really limits the cost is that nothing runs when nobody calls, the signature on the address, and the teardown on the same day.

## What happened, 2026-12-27 to 2026-12-28

Each line is a run of `.github/workflows/release.yml`. The times are UTC and come from the logs of the jobs.

| Run | What it shows | Result |
|---|---|---|
| 52149495560 | GitHub signs in without a stored key and stores the first image | Passed. The function was then made from this image |
| 52161749351 | A normal release of version 2 | Trial passed at 19:54:06, live at 19:54:07, live check passed at 19:54:12 |
| 52161767720 | A model that never went through the gate | **Blocked** in the `quality` job at 19:54:52, with three reasons. The `release` job was skipped, so AWS was never reached |
| 52162897672 | A release broken on purpose, with the trial skipped | Live at 20:14:13. The live check failed at 20:15:47 and `live` was **rolled back** at 20:15:48 |
| 52184413521 | The retrained version 3 | Trial passed at 23:03:52, live at 23:03:53, live check passed at 23:03:57 |

The drill was needed because the trial stops a broken release before anybody uses it. During the drill the service answered with errors for 95 seconds. Most of that time is the job trying 12 times, so that a slow start is not taken for a fault. Fewer tries would roll back sooner.

A call without a signature gets a 403 on both addresses.

**Measured on the live service** (`reports/phase7_aws.json`), with 60 drawn photos, one at a time:

| | Value |
|---|---|
| Time that AWS bills for one photo | 283 ms at the median, 291 ms at p95 |
| Time seen from the laptop, with a new connection each time | 523 ms at the median, 769 ms at p95 |
| Cold starts in the logs of that day | 3.8, 6.9 and 9.8 seconds |
| Memory used | 400 MB of 2,048 MB |
| Cost of 1,000 photos | About $0.01 without the free allowance, and nothing with it |

The drawn photos are smaller and simpler than real ones, so real photos would take longer. No real photo was sent to AWS. Storage is not in the cost.

## The teardown, 2026-12-28

Anurag approved it after the locked test. `scripts/teardown.py --destroy` ran from 03:38:46 to 03:39:22 UTC. It removed 16 items, and its search for leftovers found nothing. A second search a little later found nothing either.

| Removed | Items |
|---|---|
| The service | The function with its 4 releases, 2 aliases and 2 addresses |
| Storage | The image store with 4 images, and the private bucket with models 2 and 3 |
| Access | 2 roles with their rules, and the sign-in link for GitHub |
| Watching | The log and the budget alert |

The first normal release went live at 19:54 UTC on 2026-12-27, so the service was live for about 8 hours. Just before the teardown, AWS counted 0.006 USD of use for this month, before free credits. That figure runs some hours behind, so the final one may be a little higher.

Both models, their hashes and the logs of every run are kept outside this repository. The setup can be made again from `infra` and `docs/PHASE_4_PLAN.md`. The GitHub secrets and the variable `AWS_FUNCTION_READY` still exist, but they point at things that are gone, so a new release stops at the sign-in.
