# Phase 3 plan: registry and service

State: **approved** by Anurag on 2026-12-27, before any phase 3 code was written. Kept as it was approved, with one change at the end.

## The goal

Send a photo to a small service on this laptop and get back a grade, the probabilities, the model version and a request ID. Show that the service gives the same answers as the model that won the gate.

## Flow

```
reports/phase2_results.json says which model ships
        |
1. export      the network becomes one ONNX file, checked against the original
2. register    a numbered version in the MLflow registry, with the alias "production"
3. package     model.onnx and model.json copied to a folder in the work folder
        |
4. service     FastAPI and ONNX Runtime in Docker. The model folder is mounted, read only
5. check       same answers as the original pipeline, on 971 real photos
6. measure     p95 latency and memory
        |
reports/phase3_service.json
```

## The main choices

| Choice | Proposal | Other options | Why |
|---|---|---|---|
| Where the model lives | In a folder mounted into the container | Inside the image | The photo terms do not mention sharing weights. This way the image holds none, and a rollback changes only the folder. |
| Marking the live version | An MLflow alias, `production` | MLflow stages | Stages are deprecated. |
| What the ONNX file does | Takes a 384 px photo as whole numbers and returns probabilities. Colour scaling and softmax are inside. | Scale the colours in the service | One place for that step, so training and service cannot drift apart. |
| Preparation | The service calls the same `prepare` code as training, with the same JPEG step at quality 95 | Skip the JPEG step to save time | The model learned from photos that went through that step. |
| Image contents | Only what the service needs. No PyTorch, MLflow or scikit-learn. | One image for everything | Smaller and faster to start, with less to keep up to date. |
| Processes | One in each container | Several workers | Each worker would load its own copy of the model. |

The small image means splitting the package list in `pyproject.toml` into a small service part and a training part.

## The API

| Address | Answer |
|---|---|
| `POST /grade`, one photo | Grade, three probabilities, model version, request ID |
| `GET /health` | Whether the model is loaded, and its version |

| Problem | Code |
|---|---|
| Over 20 MB, or over 40 megapixels. The size is read before the photo is opened. | 413 |
| Not a JPEG or PNG | 415 |
| Damaged or cut off | 422 |
| Does not look like a fundus photo | 422 |

The largest photo in the open old sets is 2.1 MB and 17.9 megapixels, so the limits leave room.

The log holds the request ID, status, grade, time taken and model version. It never holds the photo or its file name. The service listens on this laptop only, so it has no login. That must change before phase 4.

## Refusing photos that are not of a retina

A simple filter, not a third model. It looks for one large bright area that is roughly round, on a dark background, and more red than blue.

- The limits are set on `old_train` only.
- **Rule, fixed now:** it may refuse at most 0.5% of `old_train`, which is 21 of 4,368 photos. It is then measured on `old_validation`.
- It must refuse a fixed list of other pictures: two sample photos that come with scikit-learn, drawn pages, charts, noise and plain colours.
- A very dark photo of a retina can be refused too. The message says that no clear retina was found and asks for a new photo, which is also what Reject means. All 5,339 photos in the two open sets have a clear field, but 23 of all 12,543 do not.

This does not prove that any other picture is refused. The README will say so.

## Rules fixed before the results

| Check | Rule |
|---|---|
| ONNX against PyTorch, both on the CPU, 971 `old_validation` photos | No probability differs by more than 0.0001 |
| Whole service against the phase 2 pipeline, same photos, starting from the original files | Same limit |
| Grades | The same for every photo, except where the Reject probability is within 0.0001 of the cut-off |
| p95 latency | Target: at most 1 second. One request at a time, 2 CPUs, 500 requests after 20 to warm up |
| Peak memory of the container | Target: at most 1 GB |

The exception for grades is needed because the cut-off is itself the Reject probability of one `old_validation` photo. That photo sits exactly on the line, so a tiny rounding difference can move it.

If a target is missed, we report it and then decide. The first two rules must pass, or the version does not get the `production` alias. No gate or locked photo is used.

## What gets installed

Versions looked up on 2026-12-27. Nothing has been tried yet.

| Package | Version | Used for |
|---|---|---|
| onnx, onnxscript | 1.24.0, 0.7.2 | Export only |
| onnxruntime | 1.32.0 | Running the model |
| fastapi, uvicorn, python-multipart | 0.168.5, 0.58.0, 0.0.37 | The service. These versions are already in our lock file through MLflow |
| httpx | 0.29.0 | Tests only |
| `python:3.12-slim` image | Pinned by its digest | The base image |

Docker is already installed and keeps its files on D. It is not running now. It needs memory, so other programs should be closed while it is on.

## Tests, written with the code

| Area | Example checks |
|---|---|
| Export | A small network gives the same answers in both forms. A changed file is refused. |
| Registry | Only the model that ships can be registered. The version holds the hash, the cut-off and the commit. |
| API | A good photo returns every field. Each kind of bad file returns its code. |
| Privacy | The log holds no file name |
| Same preparation | One drawn photo gives the same pixels in the service and in training |
| Container | CI builds the image with a tiny random model, sends one drawn photo and reads the answer |

## Known risks

- **Speed.** Opening a photo of 10 to 18 megapixels may take longer than the model itself. Not measured.
- **This laptop is not the cloud.** The latency and memory numbers describe this laptop only.
- **Memory.** The laptop has 8 GB. If Docker runs short, the timing is not reliable, and we say so.
- **Dark photos in later phases.** A refused photo gets no grade. Phase 5 must count refusals, or it will miss a change there.

## Where we stop and ask

1. Now: this plan, its rules and the installs.
2. If a rule fails or a target is missed.
3. At the end: the phase review and 3 interview questions.

## Done when

- One command starts the service, and a photo gets an answer.
- The two agreement rules pass on 971 real photos, and the numbers are in `reports/phase3_service.json`.
- p95 latency and memory are measured and reported, whether or not the targets are met.
- The model is in the registry with its alias. No weights or photos are in the repo or in the image.

Not in this phase: any cloud, login, dashboards, drift checks, and the new group.

## Sources

- MLflow registry, aliases and stages: https://mlflow.org/docs/latest/ml/model-registry/workflow/
- ONNX export: https://docs.pytorch.org/docs/2.14/onnx.html
- ONNX Runtime threads: https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- FastAPI in containers: https://fastapi.tiangolo.com/deployment/docker/
- uv in Docker: https://docs.astral.sh/uv/guides/integration/docker/
- Docker memory limits: https://docs.docker.com/engine/containers/resource_constraints/

## Changed on 2026-12-27, before any time or memory was measured

Anurag's laptop has no room for Docker, so nothing in Docker runs there. The checks are split:

- **On the laptop, without Docker:** the running service against PyTorch, on the 971 real photos. The rule is the same. Its speed there is reported too, but it is not the measurement that the target is about.
- **On a GitHub machine, in Docker:** p95 latency and peak memory, with the same targets, the same limit of 2 CPUs and the same number of requests. It uses drawn photos and a random network of the same size, because the real ones may not leave the laptop. The time does not depend on what the weights are. Three of four photos have the median size of the real ones and one has the largest size.
