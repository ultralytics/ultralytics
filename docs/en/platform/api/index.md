---
title: "Ultralytics Platform REST API Reference"
plans: [free, pro, enterprise]
comments: true
description: "Ultralytics Platform REST API reference: authentication, rate limits, Python SDK, and endpoints for datasets, models, training, exports, and deployments."
keywords: Ultralytics Platform, REST API, API reference, OpenAPI, authentication, endpoints, YOLO, programmatic access
integrations_path: ../../integrations
---

# REST API Reference

For programmatic access to [Ultralytics Platform](https://platform.ultralytics.com), start with [authentication](#authentication) and the [base URL](#base-url), then use [resource paths](#resource-paths) to address datasets, models, and deployments. Check [rate limits](#rate-limits) and [pagination](#pagination) before looping over a workspace.

For terminal commands, use the [Platform CLI](../../integrations/agent-skills.md#connect-the-platform-cli). For an AI assistant, [connect the MCP server](../mcp.md#connect) with OAuth.

![Ultralytics Platform Interactive API Documentation](https://cdn.ul.run/i/platform-interactive-api-documentation.avif)

!!! tip "Quick Start"

    === "cURL"

        ```bash
        # List the datasets owned by a workspace
        curl -H "Authorization: Bearer YOUR_API_KEY" \
          https://api.ultralytics.com/v1/datasets/YOUR_USERNAME
        ```

    === "Python SDK"

        ```bash
        pip install "ultralytics-platform>=0.1.45" # Python 3.11+
        ```

        ```python
        from ultralytics_platform import Platform

        client = Platform(api_key="YOUR_API_KEY")
        datasets = client.datasets.list("YOUR_USERNAME")
        ```

    Every endpoint below lists its `client.<resource>.<method>(...)` call from the
    [`ultralytics-platform`](https://pypi.org/project/ultralytics-platform/) SDK, which is generated from the same
    contract as this reference.

!!! tip "Interactive API Reference"

    This page is a guided tour of the API. The generated, always-current reference lives at
    [platform.ultralytics.com/api/docs](https://platform.ultralytics.com/api/docs), and the machine-readable OpenAPI 3.2
    document that powers it is published at
    [platform.ultralytics.com/openapi.json](https://platform.ultralytics.com/openapi.json). Both are generated directly
    from the server-side contract, so they are the authority whenever this page and the schema disagree.

## API Overview

The API is organized around the core Platform resources:

```mermaid
flowchart TD
    A([API key]) --> B[(Datasets)]
    A --> C[Projects]
    B -->|contains| G[Images]
    C -->|contains| D[Models]
    B -->|trains| D
    D -->|deploy| E[Deployments]
    D -->|export| F[Exports]
```

| Resource                                   | Description                     | Key Operations                                                |
| ------------------------------------------ | ------------------------------- | ------------------------------------------------------------- |
| [Datasets](../data/datasets.md)            | Labeled image collections       | CRUD, ingest, versions, classes, splits, clone, copy          |
| [Images](../data/annotation.md)            | Individual images and labels    | Read, annotate, move split, delete, auto-annotate, blur faces |
| [Projects](../train/projects.md)           | Model workspaces                | CRUD, clone                                                   |
| [Models](../train/models.md)               | Trained checkpoints             | CRUD, predict, download, clone, training status               |
| [Training](../train/cloud-training.md)     | Cloud GPU training jobs         | GPU availability, start, progress, cancel                     |
| [Exports](../train/models.md#export-model) | Format conversion jobs          | Create, list, status, cancel, mobile link                     |
| [Deployments](../deploy/endpoints.md)      | Dedicated inference endpoints   | Create, update, start/stop, predict, metrics, logs            |
| [Agents](../agents.md)                     | Saved visual workflows          | List, save, delete                                            |
| [Trash](../account/trash.md)               | Soft-deleted resources          | List, restore, permanently delete                             |
| [Storage](../integrations/index.md)        | Cloud storage integrations      | Connect, discover, browse, disconnect                         |
| [Account](../account/settings.md)          | Plan, credits, storage, profile | Account summary, API keys, storage usage, user lookup         |
| [Billing](../account/billing.md)           | Plan usage and ledger           | Usage summary, transactions                                   |
| [Explore](../explore.md)                   | Public content search           | Search projects, datasets, models, and images                 |

## Authentication

Most endpoints require an API key. Endpoints that expose public content — reading a public dataset, project, or model,
listing public dataset images, running inference on a public model, or searching Explore — also accept anonymous
requests and simply return more when a key is supplied.

### Get an API Key

1. Go to `Settings` > `API Keys`
2. Click `Add Key`, keep `Ultralytics` as the provider, enter a name, and click `Create Key`
3. Copy the generated key

See [API Keys](../account/api-keys.md) for detailed instructions.

### Authorization Header

Include your API key as a bearer token:

```http
Authorization: Bearer YOUR_API_KEY
```

!!! info "API Key Format"

    API keys are the literal prefix `ul_` followed by 40 hexadecimal characters, 43 characters in total (for example
    `ul_a1b2c3d4e5f6789012345678901234567890abcd`). Requests with a missing header, a malformed key, or a revoked key
    return `401`, except that `POST /v1/predict` can [accept a recently used key for a short time after you revoke it](../account/api-keys.md#revoke-key). Keep your key secret — never commit it to version control or share it publicly.

### Example

=== "cURL"

    ```bash
    curl -H "Authorization: Bearer YOUR_API_KEY" \
      https://api.ultralytics.com/v1/account/summary
    ```

=== "Python"

    ```python
    from ultralytics_platform import Platform

    client = Platform(api_key="YOUR_API_KEY")  # or set ULTRALYTICS_API_KEY
    account = client.account.summary()
    print(account["username"], account["plan"], account["creditsCents"])
    ```

=== "JavaScript"

    ```javascript
    const response = await fetch("https://api.ultralytics.com/v1/account/summary", {
        headers: { Authorization: "Bearer YOUR_API_KEY" },
    });
    const account = await response.json();
    ```

## Base URL

All API endpoints use:

```text
https://api.ultralytics.com/v1
```

## Resource Paths

Most resources are addressed by the same human-readable names that appear in Platform URLs, not by database IDs:

| Resource   | Path                                   | Example                                     |
| ---------- | -------------------------------------- | ------------------------------------------- |
| Dataset    | `/v1/datasets/{owner}/{dataset}`       | `/v1/datasets/acme-vision/warehouse`        |
| Project    | `/v1/projects/{owner}/{project}`       | `/v1/projects/acme-vision/inspection`       |
| Model      | `/v1/models/{owner}/{project}/{model}` | `/v1/models/acme-vision/inspection/v3`      |
| Deployment | `/v1/deployments/{owner}/{deployment}` | `/v1/deployments/acme-vision/edge-1`        |
| Image      | `/v1/images/{imageId}`                 | `/v1/images/65f1c0a2b3d4e5f601234567`       |
| Agent      | `/v1/workflows?id={agentId}`           | `/v1/workflows?id=65f1c0a2b3d4e5f601234567` |

- `{owner}` is a personal username or a team workspace handle: 4-32 characters, lowercase alphanumeric with single
  hyphens between segments.
- `{dataset}`, `{project}`, `{model}`, and `{deployment}` follow the same lowercase-hyphenated pattern, up to 128
  characters.
- `{imageId}`, `{exportId}`, and `{agentId}` are 24-character hexadecimal IDs returned by the API.
- Renaming a resource through `PATCH` changes the display `name` and the URL name together, and the response returns
  the current URL name so you can keep following it.

!!! note "Workspace Selection"

    Apart from the [Agents API](#agents-api), there is no `owner` query parameter. Workspace-scoped paths carry the
    owner in the path, and account-scoped endpoints (`/v1/account/summary`, `/v1/api-keys`, `/v1/storage`,
    `/v1/billing/*`, `/v1/trash`, `/v1/integrations/buckets`) operate on the workspace that issued the API key.
    To act on a team workspace, use an API key created in that workspace, or pass `owner` to the Agents API.

## Rate Limits

The API enforces sliding-window limits per account: all of an account's API keys share one budget. Each route falls
into one category, and each category has an independent counter, so 100 predict requests do not consume your default
allowance.

| Category       | Limit            | Applies To                                                                                                                                                      |
| -------------- | ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Default**    | 100 requests/min | Every route not listed below                                                                                                                                    |
| **Training**   | 10 requests/min  | `POST /v1/training/start`                                                                                                                                       |
| **Upload**     | 10 requests/min  | Signed upload URLs, upload completion, and dataset ingest                                                                                                       |
| **Predict**    | 300 requests/min | `POST /v1/predict`, model and deployment inference, and `POST /v1/images/{imageId}/predict`                                                                     |
| **Export**     | 20 requests/min  | Listing and creating model exports, and creating or updating dataset versions; reading a dataset export (`GET`) and a single model export use the default limit |
| **Download**   | 30 requests/min  | Model file downloads                                                                                                                                            |
| **Mutation**   | 10 requests/min  | Listing API keys, listing or connecting cloud storage integrations, discovering storage locations, and deployment updates (`PATCH`)                             |
| **Hydrate**    | 20 requests/min  | `POST /v1/datasets/{owner}/{dataset}/images` (fetching a selected set of images) and `GET /v1/images/{imageId}/similar`                                         |
| **Clustering** | 10 requests/min  | `GET /v1/datasets/{owner}/{dataset}/images/clustering` and `GET /v1/models/{owner}/{project}/{model}/similar-images`                                            |

Anonymous inference on a public model is limited to 100 requests/min per IP address; add an API key to use your
account's predict limit. Browser-only Platform routes, such as billing checkout and team management, have their own
limits that do not apply to API-key traffic.

When throttled, the API returns `429` with both headers and a JSON body:

```http
Retry-After: 12
X-RateLimit-Reset: 2026-02-21T12:34:56.000Z
```

```json
{
    "error": "Rate limit of 100/min exceeded, wait 12s",
    "retryAfter": 12,
    "resetAt": "2026-02-21T12:34:56.000Z"
}
```

### Dedicated Endpoints (Unlimited)

[Dedicated endpoints](../deploy/endpoints.md) are **not subject to Platform API-key rate limits** when you call the
deployment's own `serviceUrl` directly (for example, `https://predict-abc123.run.app/predict`). Throughput then depends
on the deployed service configuration.

!!! tip "Handling Rate Limits"

    When you receive a `429`, wait for `Retry-After` seconds (or until `X-RateLimit-Reset`) before retrying. See the
    [rate limit FAQ](#how-do-i-handle-rate-limits) for an exponential backoff implementation.

## Response Format

### Success Responses

Responses are JSON objects with resource-specific fields. There is no generic envelope: list endpoints return a named
collection, most alongside counts, and mutations return the changed identifiers.

```json
{
    "datasets": [{ "id": "65f1c0a2b3d4e5f601234567", "owner": "acme-vision", "dataset": "warehouse" }],
    "total": 1,
    "region": "us"
}
```

Resource lists, create and clone responses, and a few reads such as deployments, storage, and trash also include
`region` (`us`, `eu`, or `ap`), the storage region for that workspace.

### Error Responses

Every error response is a JSON object with an `error` message:

```json
{
    "error": "Dataset not found"
}
```

| HTTP Status | Meaning                                                                                            |
| ----------- | -------------------------------------------------------------------------------------------------- |
| `200`       | Success                                                                                            |
| `201`       | Created                                                                                            |
| `202`       | Accepted, work continues asynchronously                                                            |
| `400`       | Invalid path, query, or request body                                                               |
| `401`       | Missing or invalid authentication                                                                  |
| `402`       | Insufficient credits (training, deployments, annotation models, or Batch Annotation)               |
| `403`       | Insufficient permissions, plan, or quota                                                           |
| `404`       | Resource not found                                                                                 |
| `409`       | Conflict with current state (duplicate name, job in flight)                                        |
| `413`       | Prediction input too large                                                                         |
| `422`       | Model classes do not match the dataset, or a provider key is missing or rejected (auto-annotation) |
| `429`       | Rate limit exceeded                                                                                |
| `500`       | Server error                                                                                       |
| `502`       | Upstream provider or service call failed                                                           |
| `503`       | Dependent service temporarily unavailable                                                          |

## Pagination

Pagination style depends on the collection:

| Style             | Endpoints                                                                     | Parameters                                                   |
| ----------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Limit only        | Datasets, projects, models, exports, deployments lists                        | `limit`                                                      |
| Offset and limit  | Dataset images, image clustering, Explore search, models trained on a dataset | `offset`, `limit`, plus `hasMore` or `count` in the response |
| Cursor            | Dataset images (large datasets)                                               | `cursor`, `includeTotal`, plus `nextCursor`                  |
| Page number       | Trash                                                                         | `page`, `limit`, plus `totalPages`                           |
| Opaque page token | Deployment logs                                                               | `pageToken`, plus `nextPageToken`                            |

---

## Datasets API

Create, browse, and manage labeled image datasets for training YOLO models. See
[Datasets documentation](../data/datasets.md).

### List Datasets

```http
GET /v1/datasets/{owner}
```

**Python SDK:** `client.datasets.list(owner)`

Returns the owner's public datasets, plus private datasets when your key can view that workspace.

**Query Parameters:**

| Parameter          | Type    | Description                                                     |
| ------------------ | ------- | --------------------------------------------------------------- |
| `limit`            | int     | Maximum datasets to return (default: 20, max: 1000)             |
| `includeSamples`   | boolean | Include sample image previews (default: `false`)                |
| `includeImageUrls` | boolean | Include full-size sample image fallback URLs (default: `false`) |

=== "cURL"

    ```bash
    curl -H "Authorization: Bearer YOUR_API_KEY" \
      "https://api.ultralytics.com/v1/datasets/acme-vision?limit=10&includeSamples=false"
    ```

=== "Python"

    ```python
    from ultralytics_platform import Platform

    client = Platform()  # reads ULTRALYTICS_API_KEY
    for ds in client.datasets.list("acme-vision", limit=10, include_samples="false")["datasets"]:
        print(f"{ds['dataset']}: {ds['imageCount']} images, task={ds['task']}")
    ```

**Response:**

```json
{
    "datasets": [
        {
            "id": "65f1c0a2b3d4e5f601234567",
            "owner": "acme-vision",
            "dataset": "warehouse",
            "name": "Warehouse",
            "task": "detect",
            "visibility": "private",
            "imageCount": 1000,
            "classCount": 2,
            "classNames": ["person", "forklift"],
            "splits": { "train": 800, "val": 200, "test": 0, "labeled": 1000 },
            "annotationCount": 5400,
            "starCount": 3,
            "isStarred": false,
            "status": "ready",
            "createdAt": "2026-01-15T10:00:00Z",
            "updatedAt": "2026-01-16T08:30:00Z"
        }
    ],
    "total": 1,
    "region": "us"
}
```

### Get Dataset

```http
GET /v1/datasets/{owner}/{dataset}
```

**Python SDK:** `client.datasets.retrieve(owner, dataset)`

Returns the full dataset object under a `dataset` key, including `classNames`, `splits`, `versions`, `source`, and the
user-defined `metadata` object. While an import of 10,000 or more images is processing, editors also receive
`processingProgress` with `stage`, `percent`, and, when known, `processed`, `total`, and `objects` (cloud objects
scanned).

A cloned dataset also returns `clonedFrom`, the source dataset's ID, and, when you can view the source,
`cloneSource` with its current `owner` and `dataset` for building the next request.

### Create Dataset

```http
POST /v1/datasets
```

**Python SDK:** `client.datasets.create(dataset=..., name=...)`

**Body:**

```json
{
    "dataset": "warehouse",
    "name": "Warehouse",
    "task": "detect",
    "description": "Forklift and pedestrian safety dataset",
    "classNames": ["person", "forklift"],
    "visibility": "private",
    "metadata": { "location": "factory-1", "reviewed": true },
    "owner": "acme-vision"
}
```

| Field         | Type    | Required | Description                                                                                                      |
| ------------- | ------- | -------- | ---------------------------------------------------------------------------------------------------------------- |
| `dataset`     | string  | Yes      | Dataset name used in Platform URLs (lowercase, hyphenated, max 128 chars)                                        |
| `name`        | string  | Yes      | Display name (max 100 chars)                                                                                     |
| `description` | string  | No       | Description (max 1000 chars)                                                                                     |
| `task`        | string  | No       | Task type (default: `detect`)                                                                                    |
| `classNames`  | array   | No       | Class names in index order (max 25,000); no duplicates, ignoring case beyond 2 characters                        |
| `format`      | string  | No       | Annotation format: `yolo` (default), `coco`, `raw`, `ndjson`                                                     |
| `visibility`  | string  | No       | `public` or `private` (default: the workspace's [default visibility](../account/settings.md#default-visibility)) |
| `blurFaces`   | boolean | No       | Blur faces in images uploaded to the dataset (see [Blur Faces](../data/datasets.md#blur-faces))                  |
| `tags`        | array   | No       | Up to 50 tags of 50 characters each                                                                              |
| `license`     | string  | No       | Dataset license identifier                                                                                       |
| `metadata`    | object  | No       | Custom JSON metadata                                                                                             |
| `owner`       | string  | No       | Team workspace handle; defaults to your personal workspace                                                       |

A `dataset` slug that already exists in the workspace, including one in Trash, returns `409`.

!!! note "Supported Tasks"

    Valid `task` values when creating or updating a dataset: `detect`, `segment`, `semantic`, `depth`, `classify`,
    `pose`, and `obb`. Depth datasets have no classes.

**Response (`201`):**

```json
{
    "id": "65f1c0a2b3d4e5f601234567",
    "owner": "acme-vision",
    "dataset": "warehouse",
    "region": "us"
}
```

### Update Dataset

```http
PATCH /v1/datasets/{owner}/{dataset}
```

**Python SDK:** `client.datasets.update(owner, dataset)`

**Body (partial update):**

```json
{
    "name": "Warehouse Safety",
    "description": "New description",
    "visibility": "public",
    "metadata": { "location": "factory-2", "reviewed": true }
}
```

Accepted fields: `name`, `description`, `visibility`, `metadata`, `tags`, `classNames`, `classColors`, `format`, `task`,
`license`, `iconColor`, `iconLetter`, `starred`, `blurFaces`, `kptSkeletonId` (assign a pose skeleton template to a
pose dataset), and `initializeClassNames` (the update returns `409` unless the dataset has no classes or annotations
yet). Send `starred` alone to star or unstar for yourself: with any other field the update returns `400`. Send an empty `metadata` object (`{}`) to clear custom metadata. Metadata keys are limited to 128 characters and
the serialized object to 500,000 characters.

**Response:**

```json
{
    "success": true,
    "dataset": "warehouse-safety"
}
```

Renaming changes the URL name, so use the returned `dataset` value for subsequent requests.

### Delete Dataset

```http
DELETE /v1/datasets/{owner}/{dataset}
```

**Python SDK:** `client.datasets.delete(owner, dataset)`

Moves the dataset to [trash](../account/trash.md), where it is recoverable for 30 days.

### Clone Dataset

```http
POST /v1/datasets/{owner}/{dataset}/clone
```

**Python SDK:** `client.datasets.clone(owner, dataset)`

Copies an accessible dataset, with its images and labels, into your personal workspace or a team workspace. Optional
`splits` (`train`, `val`, `test`) or `imageIds` (up to 1,000) clone only part of it, `version` clones a saved version
instead of the live images, `annotations: false` copies images without labels, and `into` adds the images unlabeled to
a dataset you own instead of creating a new one. `version` cannot be combined with `splits`, `imageIds`, `into`, or
`annotations: false`.

**Optional body (all fields optional):**

```json
{
    "dataset": "warehouse-copy",
    "name": "Warehouse Copy",
    "description": "Cloned for experimentation",
    "visibility": "private",
    "license": "CC-BY-4.0",
    "owner": "acme-vision"
}
```

**Response (`201`):** `id`, `owner`, `dataset`, `name`, `imageCount`, `classCount`, and `region`. Datasets backed by a
connected storage source, or an `into` dataset that is processing or connected, return `409`. Without `visibility`, the
clone is private when the destination workspace's [default visibility](../account/settings.md#default-visibility) is
Private and otherwise keeps the source's visibility.

### Download a Dataset Export

```http
GET /v1/datasets/{owner}/{dataset}/export
```

**Python SDK:** `client.datasets.export(owner, dataset)`

Returns a signed NDJSON download URL. Omit `v` to export the dataset's current state, reusing the cached export when
nothing changed since it was generated.

**Query Parameters:**

| Parameter | Type    | Description                                                     |
| --------- | ------- | --------------------------------------------------------------- |
| `v`       | integer | Saved version number (1-indexed). Omit for the current dataset. |

**Response:**

```json
{
    "downloadUrl": "https://...amazonaws.com/...&X-Amz-Signature=...",
    "cached": true
}
```

Requesting a specific version returns `downloadUrl` and `version` instead of `cached`.

### Create Dataset Version

```http
POST /v1/datasets/{owner}/{dataset}/export
```

**Python SDK:** `client.datasets.create_export(owner, dataset)`

Creates an immutable numbered version of the dataset. Requires editor access. Set `download` to `false` to save the
version without preparing an NDJSON download; `downloadUrl` is then omitted. The SDK accepts `download` from
`ultralytics-platform>=0.1.73`.

**Body (optional):**

```json
{
    "description": "Added 500 training images",
    "download": true
}
```

**Response:**

```json
{
    "version": 3,
    "downloadUrl": "https://...amazonaws.com/...&X-Amz-Signature=...",
    "reused": false
}
```

`reused` is `true` when the dataset matches an existing version, for example right after restoring it, and that version
was returned instead, with its description updated when you send one.

### Update Version Description

```http
PATCH /v1/datasets/{owner}/{dataset}/export
```

**Python SDK:** `client.datasets.update_export(owner, dataset, version=..., description=...)`

**Body:**

```json
{
    "version": 2,
    "description": "Fixed mislabeled classes"
}
```

**Response:** `{"ok": true}`

### Restore Dataset Version

```http
POST /v1/datasets/{owner}/{dataset}/restore
```

**Python SDK:** `client.datasets.restore(owner, dataset, version=...)`

Rebuilds images, annotations, and classes from a saved version without copying image bytes.

**Body:**

```json
{
    "version": 2
}
```

**Response:** `{"version": 2, "imageCount": 1000}`

### Compare Dataset Versions

```http
GET /v1/datasets/{owner}/{dataset}/versions/compare?base={from}&head={to}
```

**Python SDK:** `client.datasets.compare(owner, dataset, base=1, head=2)` (`ultralytics-platform>=0.1.73`)

| Parameter | Type   | Description                                                                    |
| --------- | ------ | ------------------------------------------------------------------------------ |
| `base`    | int    | Version compared from                                                          |
| `head`    | int    | Version compared to                                                            |
| `cursor`  | string | `nextCursor` from the previous page                                            |
| `hash`    | string | An item's `hash`: return that image as each version stores it, not the changes |

**Response (abridged):**

```json
{
    "summary": { "added": 0, "removed": 1, "modified": 1, "moved": 1, "labelsAdded": 1, "labelsRemoved": 2 },
    "items": [
        {
            "hash": "b5c605c133f84c3024af7e652b135501",
            "name": "000000000042",
            "change": "moved",
            "base": { "split": "val", "labelCount": 1 },
            "head": { "split": "test", "labelCount": 1 }
        }
    ]
}
```

`summary` appears on the first page only and holds exact totals plus a `header` that lists classes added, removed, or
renamed and other dataset fields that differ. Each item's `change` is `added`, `removed`, `modified` (with the changed
`fields`), or `moved` (split changed), and `labelsRemoved` includes the labels of removed images. Pass `nextCursor`,
when present, as `cursor` for the next page. With `hash`, the response is `versions`: the image as each version stores
it, with its labels and a signed `imageUrl`. Either order works; swapping `base` and `head` reports a removed image as
added. Comparisons use the default rate limit, and requests without `hash` are also limited to 10 per minute per user
and dataset, whichever API key sends them.

### Get Dataset Statistics

```http
GET /v1/datasets/{owner}/{dataset}/class-stats
```

**Python SDK:** `client.datasets.class_stats(owner, dataset)`

Returns per-class annotation counts, image and annotation histograms, and heatmaps. Large datasets are sampled, in
which case `sampleSize` reports how many images contributed.

**Response (abbreviated):**

```json
{
    "classes": [{ "classId": 0, "count": 1500, "imageCount": 450 }],
    "imageStats": {
        "widthHistogram": [{ "bin": 640, "count": 120, "size": 1 }],
        "heightHistogram": [{ "bin": 480, "count": 95, "size": 1 }],
        "pointsHistogram": [{ "bin": 4, "count": 200, "size": 1 }],
        "formatDistribution": { "jpg": 900, "png": 100 },
        "fileSizeHistogram": [{ "bin": 250000, "count": 300, "size": 50000 }],
        "objectsPerImageHistogram": [{ "bin": 5, "count": 210, "size": 1 }],
        "bboxWidthHistogram": [{ "bin": 120, "count": 340, "size": 20 }],
        "bboxHeightHistogram": [{ "bin": 90, "count": 300, "size": 20 }]
    },
    "locationHeatmap": {
        "bins": [
            [5, 10],
            [8, 3]
        ],
        "maxCount": 50
    },
    "dimensionHeatmap": {
        "bins": [
            [2, 5],
            [3, 1]
        ],
        "maxCount": 12,
        "minWidth": 10,
        "maxWidth": 1920,
        "minHeight": 10,
        "maxHeight": 1080
    },
    "classNames": ["person", "forklift"],
    "cached": true,
    "sampleSize": null
}
```

### Manage Classes

Merge classes (reassign annotations to a target class, then remove the sources):

```http
POST /v1/datasets/{owner}/{dataset}/classes/merge
```

**Python SDK:** `client.datasets.merge_classes(owner, dataset, source_class_ids=..., target_class_id=...)`

```json
{
    "sourceClassIds": [2, 4],
    "targetClassId": 1
}
```

Delete classes (their annotations are deleted and the remaining class IDs shift down):

```http
POST /v1/datasets/{owner}/{dataset}/classes/delete
```

**Python SDK:** `client.datasets.delete_classes(owner, dataset, class_ids=...)`

```json
{
    "classIds": [2, 4]
}
```

Both operations return `success`, the updated `classNames` and `classColors`, and a summary of what changed
(`mergedClassIds` and `targetClassId`, or `deletedClassIds` and `deletedAnnotations`).

!!! warning "Class IDs Are Positional"

    Because remaining IDs shift after a merge or delete, these operations are not idempotent. Re-fetch the dataset to
    get current class indices before issuing another class operation.

### Redistribute Splits

```http
POST /v1/datasets/{owner}/{dataset}/splits/redistribute
```

**Python SDK:** `client.datasets.redistribute_splits(owner, dataset, train=..., val=..., test=...)`

Randomly reassigns images across splits. The three percentages must total 100.

```json
{
    "train": 80,
    "val": 20,
    "test": 0
}
```

**Response:** `success`, the resulting `splits` counts, and `modified` (number of images moved).

### Dataset Embeddings

```http
GET /v1/datasets/{owner}/{dataset}/embeddings
POST /v1/datasets/{owner}/{dataset}/embeddings
DELETE /v1/datasets/{owner}/{dataset}/embeddings
```

**Python SDK:** `client.datasets.embeddings(owner, dataset)`, `client.datasets.create_embeddings(owner, dataset)`,
`client.datasets.delete_embeddings(owner, dataset)`

`GET` returns the analysis summary (`analyzedAt`, `embeddingsCount`, `latestImageAt`, `activeJob`). `POST` queues an
[embedding](https://www.ultralytics.com/glossary/embeddings) analysis and returns `202` with a `jobId`, or `409` when the dataset's storage has AI features off or is On Premise. `DELETE` cancels the active job and returns the cancelled job ID
or `null`.

### Image Clustering

```http
GET /v1/datasets/{owner}/{dataset}/images/clustering
```

**Python SDK:** `client.datasets.clustering(owner, dataset)`

Returns the UMAP 2D layout from a completed analysis, paginated with `offset` and `limit` (default 100, max 50,000).
Each entry has `id`, `umapX`, `umapY`, `cluster`, `split`, `classIds`, `width`, `height`, `bytes`, `labelCount`,
`labeled`, and `missing`. `cluster` is the point's visual island ranked by size (`0` = largest, `-1` = scattered), or
`null` for layouts analyzed before clustering was added.

### List Models Trained on a Dataset

```http
GET /v1/datasets/{owner}/{dataset}/models
```

**Python SDK:** `client.datasets.models(owner, dataset)`

Returns the newest models first, paginated with `offset` and `limit` (default 20, max 10,000). `count` is the total
number of models, not the number returned.

**Response:**

```json
{
    "models": [
        {
            "id": "65f1c0a2b3d4e5f601234599",
            "owner": "acme-vision",
            "project": "inspection",
            "model": "v3",
            "name": "v3",
            "status": "completed",
            "task": "detect",
            "epochs": 100,
            "bestEpoch": 87,
            "metrics": { "mAP50": 0.85, "mAP50-95": 0.72, "precision": 0.88, "recall": 0.81 },
            "startedAt": "2026-01-14T22:00:00Z",
            "completedAt": "2026-01-15T10:00:00Z",
            "createdAt": "2026-01-14T21:55:00Z"
        }
    ],
    "count": 1
}
```

### List Dataset Images

```http
GET /v1/datasets/{owner}/{dataset}/images
```

**Python SDK:** `client.datasets.images(owner, dataset)`

**Query Parameters:**

| Parameter           | Type    | Description                                                                                                                                                                                                                    |
| ------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `limit`             | int     | Maximum images to return (default: 50, max: 5000)                                                                                                                                                                              |
| `offset`            | int     | Images to skip (default: 0)                                                                                                                                                                                                    |
| `cursor`            | string  | Last image ID from the previous page, for cursor pagination                                                                                                                                                                    |
| `includeTotal`      | boolean | Include the total matching count (default: `true`)                                                                                                                                                                             |
| `split`             | string  | Filter by split: `train`, `val`, `test`                                                                                                                                                                                        |
| `hasLabel`          | boolean | Filter by annotation state                                                                                                                                                                                                     |
| `hasError`          | boolean | Filter by processing error state                                                                                                                                                                                               |
| `classIds`          | string  | Comma-separated class IDs; returns images containing any of them                                                                                                                                                               |
| `search`            | string  | Substring match on filename, class name, and custom metadata (max 200 chars); a term ending in an image file extension, such as `img_0042.jpg`, matches filenames only                                                         |
| `q`                 | string  | Ranks by relevance instead of `sort`: text matches, then up to 1,000 look-alikes; an ID, hash, or file name acts as `search` (max 200 chars)                                                                                   |
| `sort`              | string  | `newest` (default), `oldest`, `name-asc`, `name-desc`, `height-asc`, `height-desc`, `width-asc`, `width-desc`, `size-asc`, `size-desc`, `labels-asc`, `labels-desc`, or `random` (a stable shuffle, the same on every request) |
| `includeThumbnails` | boolean | Include signed thumbnail URLs (default: `true`)                                                                                                                                                                                |
| `includeImageUrls`  | boolean | Include signed full-size image URLs (default: `false`)                                                                                                                                                                         |
| `includeLabels`     | boolean | Include capped preview annotations (default: `false`)                                                                                                                                                                          |

**Response:**

```json
{
    "images": [
        {
            "id": "65f1c0a2b3d4e5f601234567",
            "hash": "9f2c1d4b6a8e0f3c5d7b9a1e2f4c6d8b",
            "ext": "jpg",
            "name": "aisle-04",
            "thumbnailUrl": "https://cdn.ul.run/...&Signature=...",
            "width": 1920,
            "height": 1080,
            "split": "train",
            "labelCount": 6,
            "bytes": 284213,
            "error": null
        }
    ],
    "total": 1000,
    "hasMore": true,
    "classes": ["person", "forklift"],
    "errorCount": 0,
    "nextCursor": "65f1c0a2b3d4e5f601234567"
}
```

### Get Selected Images

```http
POST /v1/datasets/{owner}/{dataset}/images
```

**Python SDK:** `client.datasets.selected_images(owner, dataset, image_ids=...)`

Returns the same image shape for up to 1,000 supplied image IDs, and accepts the same filter and URL query parameters
as the list operation.

```json
{
    "imageIds": ["65f1c0a2b3d4e5f601234567", "65f1c0a2b3d4e5f601234568"]
}
```

### Copy or Move Images

```http
POST /v1/datasets/{owner}/{dataset}/images/adopt
```

**Python SDK:** `client.datasets.adopt_images(owner, dataset, image_ids=..., release=...)`
(`ultralytics-platform>=0.1.50`; `where=...` needs `ultralytics-platform>=0.2.5`)

Copies up to 1,000 images from other datasets into this one, as the app's
[copy and paste](../data/datasets.md#copy-and-move-images) does, and returns the number `adopted`.

```json
{
    "imageIds": ["65f1c0a2b3d4e5f601234567"],
    "release": false,
    "classMapping": { "person": 0, "vase": null }
}
```

Setting `release` or `classMapping` preserves labels and splits from datasets you can edit: `release: false` copies
images and `release: true` moves them out of their source dataset. Omitting both fields imports unlabeled `train`
images, as does copying from a read-only source; moving from a read-only source returns `403`. Existing images are
skipped; when preserving labels and splits, duplicates are checked within the destination split. Classes are matched
by name, ignoring case for names longer than two characters; `422` returns the source classes with no match in
`unmatchedClasses`, and `classMapping` maps each to a class index, a new class name, or `null` to drop its labels. `409`
means the destination is a connected dataset or a source or destination is busy. When preserving labels and splits,
incompatible tasks, image channels, pose settings, or depth scales also return `409`, even for images without labels.

Instead of `imageIds`, send `where` to let Platform pick the images from one source dataset you can edit. It needs
`owner`, `dataset`, and `labels` (`all`, `labeled`, or `unlabeled`), and optionally takes `split`, `classId` (images
with at least one label of that class), and `limit` (1–1,000, default 1,000). Images with processing errors never
match.

```json
{
    "where": { "owner": "acme-vision", "dataset": "warehouse", "labels": "labeled", "split": "train" },
    "release": false
}
```

Each call handles up to `limit` matches in ascending image ID order and returns `nextCursor` while more remain. Repeat
the same request with `where.cursor` set to that value until the response has no `nextCursor`, even when a batch adds
no images.

### Ingest Dataset Data

```http
POST /v1/datasets/{owner}/{dataset}/ingest
```

**Python SDK:** `client.datasets.ingest(owner, dataset, body=...)`

Processes a completed upload, a remote archive, or a connected storage source into an existing dataset. Supply exactly
one source:

| Field            | Type   | Description                                                                                                                                                 |
| ---------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sessionId`      | string | Upload session from `POST /v1/upload/signed-url`; ingest completes a single-`PUT` upload if `POST /v1/upload/complete` was not called                       |
| `sourceUrl`      | string | Public HTTP or HTTPS URL of a ZIP, TAR, TAR.GZ, TGZ, or NDJSON file (max 4096 chars)                                                                        |
| `reference`      | object | A connected source: cloud storage (`provider: "cloud"`, `integrationId`, `target`, `prefix`) or On Premise (`provider: "local"`, `keyId`, `root`, `prefix`) |
| `targetSplit`    | string | `train`, `val`, or `test`; overrides the archive's split structure                                                                                          |
| `conflictPolicy` | string | For uploads and URL imports: `skip` (default), `keep_both`, or `replace`; `keep_both` renames filename conflicts and skips same-split identical content     |
| `classMapping`   | object | Maps incoming class names to a class index, an existing or new class name, or `null` to skip                                                                |
| `imageMetadata`  | object | Custom metadata keyed by each image's archive-relative path or NDJSON `file` value                                                                          |

Upload sessions are bound to a dataset by the `assetId` passed to `POST /v1/upload/signed-url`, and ingest rejects a
session that belongs to a different dataset.

**Body (uploaded archive):**

```json
{
    "sessionId": "session_abc123",
    "targetSplit": "train"
}
```

**Body (remote archive or NDJSON):**

```json
{
    "sourceUrl": "https://example.com/my-dataset.zip"
}
```

**Body (importing labels on a later ingest):**

```json
{
    "sessionId": "session_abc123",
    "classMapping": { "person": 0, "automobile": "forklift", "background": null }
}
```

**Body (attaching per-image metadata):**

```json
{
    "sessionId": "session_abc123",
    "imageMetadata": {
        "airbus-wing.jpg": { "aircraft": { "family": "A350" }, "inspectionStatus": "reviewed" },
        "images/tail.jpg": { "aircraft": { "family": "A320" }, "inspectionSeverity": 2 }
    }
}
```

Metadata keys must match the normalized path inside the archive, including folders. For NDJSON imports, each record can
carry its own `metadata` object, which takes precedence over a matching `imageMetadata` entry. Archive paths are limited
to 1,024 characters, top-level metadata keys to 128 characters, and each metadata object — as well as the whole
`imageMetadata` map — to 500,000 serialized characters.

!!! note "Class Mapping"

    The first ingest creates classes from the archive automatically. On later ingests, archive classes omitted from
    `classMapping` fall back to a name match against existing dataset classes, ignoring case for names longer than two
    characters; classes without a match are added as new classes. Labels are skipped only for classes explicitly
    mapped to `null`.

**Response (`201`):**

```json
{
    "jobId": "65f1c0a2b3d4e5f6012345aa",
    "status": "queued"
}
```

```mermaid
flowchart TD
    A(["POST /v1/datasets"]) --> B["POST /v1/upload/signed-url"]
    B --> C[PUT archive to signed URL]
    C -.->|optional up to 5 GiB| D["POST /v1/upload/complete"]
    C --> E["POST .../{dataset}/ingest"]
    D -.-> E
    E --> F[Process archive]
    F --> G([Dataset ready])
```

??? example "Upload one image with metadata using Python"

    The same code handles a group of images: add more files to the ZIP and matching entries to `imageMetadata`.

    ```python
    import io
    import zipfile
    from pathlib import Path

    import requests

    api = "https://api.ultralytics.com/v1"
    headers = {"Authorization": "Bearer YOUR_API_KEY"}
    owner, dataset = "acme-vision", "warehouse"
    dataset_id = "65f1c0a2b3d4e5f601234567"  # id returned by POST /v1/datasets
    image_path = Path("airbus-wing.jpg")

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(image_path, image_path.name)
    data = archive.getvalue()

    signed = requests.post(
        f"{api}/upload/signed-url",
        headers=headers,
        json={
            "assetType": "datasets",
            "assetId": dataset_id,
            "filename": "images.zip",
            "contentType": "application/zip",
            "totalBytes": len(data),
        },
    )
    signed.raise_for_status()
    upload = signed.json()

    headers_put = {"Content-Type": "application/zip", **upload.get("headers", {})}
    requests.put(upload["uploadUrl"], headers=headers_put, data=data).raise_for_status()
    requests.post(
        f"{api}/upload/complete",
        headers=headers,
        json={"sessionId": upload["sessionId"]},
    ).raise_for_status()

    ingest = requests.post(
        f"{api}/datasets/{owner}/{dataset}/ingest",
        headers=headers,
        json={
            "sessionId": upload["sessionId"],
            "imageMetadata": {
                "airbus-wing.jpg": {
                    "aircraft": {"family": "A350", "section": "wing"},
                    "inspectionStatus": "reviewed",
                }
            },
        },
    )
    ingest.raise_for_status()
    print(ingest.json())
    ```

---

## Images API

Inspect, annotate, move, and delete dataset images by their 24-character image ID. See
[Annotation documentation](../data/annotation.md).

### Get Image

```http
GET /v1/images/{imageId}
```

**Python SDK:** `client.images.retrieve(image_id)`

Returns `metadata` (custom, user-defined), `properties` (filename, hash, dimensions, split, counts, timestamps),
`labels`, and the dataset's `classNames`. For an image added from another dataset or by Generate Similar,
`properties.source` records its latest import: `method` (`similar`, `copy`, `move`, `clone`, or `generated`), the source
`dataset` as `owner` and `slug` (omitted when it is deleted or not visible to you), the source `license` at import, the
generating `model`, and `importedBy` (returned only to members of the dataset's workspace).

### Update Image

```http
PATCH /v1/images/{imageId}
```

**Python SDK:** `client.images.update(image_id, body=...)`

Replaces **either** the annotations **or** the custom metadata — send one of the two shapes, not both.

**Body (annotations):**

```json
{
    "labels": [
        { "classId": 0, "bbox": [0.5, 0.5, 0.2, 0.3] },
        { "classId": 1, "segments": [0.1, 0.2, 0.3, 0.2, 0.2, 0.4] }
    ]
}
```

**Body (metadata):**

```json
{
    "metadata": { "location": "strasbourg", "reviewed": true }
}
```

!!! info "Coordinate Format"

    Label coordinates use YOLO normalized values between 0 and 1. Bounding boxes use
    `[x_center, y_center, width, height]`. Segmentation labels use `segments`, a flattened list of polygon vertices
    `[x1, y1, x2, y2, ...]`. Pose labels use `keypoints` in one consistent flat shape: pairs `[x1, y1, x2, y2, ...]` or
    triples `[x1, y1, v1, x2, y2, v2, ...]`, where visibility conventionally uses 0, 1, or 2. Oriented boxes use `obb`
    corners. Saved coordinates are rounded to 5 decimal places, and an image accepts at most 10,000 annotations.

### Delete Image

```http
DELETE /v1/images/{imageId}
```

**Python SDK:** `client.images.delete(image_id)`

Permanently deletes one image and its annotations.

### Auto-Annotate Image

```http
POST /v1/images/{imageId}/predict
```

**Python SDK:** `client.images.predict(image_id, model_id=...)`

Runs the model on the image and returns predicted annotations. It does not save them — write the results back with
`PATCH /v1/images/{imageId}` when you are happy with them.

With an API key, a class-prompted model is billed as on [`POST /v1/predict`](#run-an-annotation-model): each successful
image is charged to the credit balance of the workspace that owns the dataset, including when a team member calls it
with a personal key, except with `vlm-2b` and `vlm-4b`, which are free for a limited time. Without credits a billed
model returns `402`. YOLO models and [Smart annotation](../data/annotation.md#smart-annotation) in the editor are not
billed.

| Field              | Type   | Required | Description                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------ | ------ | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `modelId`          | string | Yes      | Fully qualified model URI (`ul://{owner}/{project}/{model}`) or a [class-prompted model](../data/annotation.md#class-prompted-smart-annotation) ID from the `modelId` enum in [`openapi.json`](https://platform.ultralytics.com/openapi.json) for a detection dataset with 1–200 classes. `vlm-2b` and `vlm-4b` also accept segment and OBB datasets and return polygons or rotated boxes, as does `yoloe26x` with `visualPrompts`. |
| `confidence`       | float  | No       | Confidence threshold, 0.01 – 1.0 (default: 0.25); ignored by class-prompted models without `visualPrompts`, which use model-specific thresholds                                                                                                                                                                                                                                                                                     |
| `iou`              | float  | No       | IoU threshold for non-maximum suppression, 0.0 – 0.95 (default: 0.5); ignored by class-prompted models without `visualPrompts`                                                                                                                                                                                                                                                                                                      |
| `visualPrompts`    | array  | No       | With `modelId` `yoloe26x` on a detect, segment, or OBB dataset, 1–200 annotation objects (`classId` plus `bbox`, `segments`, or `obb`) from this image, or from the `referenceImageId` image, whose classes the model finds again in the image                                                                                                                                                                                      |
| `referenceImageId` | string | No       | With `visualPrompts`, the ID of the image in the same dataset that the prompts are drawn on, when it is not the image being predicted                                                                                                                                                                                                                                                                                               |
| `classMapping`     | array  | No       | For a YOLO model, the dataset class index for each model class in order, or `null` to drop that class; a wrong length or an index outside the dataset classes returns `400`. Ignored by class-prompted models and not allowed with `visualPrompts`                                                                                                                                                                                  |

**Response:** `success`, `predictions` (annotation objects), `confidences` (index-aligned scores, empty for class-prompted models without `visualPrompts`), `modelUsed`, `inferenceTime`, `usage` (`[input tokens, output tokens]`, when a language model reports them), for class-prompted models `partial` (`true` when an output or time limit cut the reply short, or one is suspected, so returned annotations may omit objects), and, for provider models, an optional `cost` (the estimated provider cost in USD, omitted when no estimate is available). A YOLO model whose classes do not match the dataset returns `422`, as does a class-prompted model on a dataset of a task it doesn't annotate or one outside 1–200 classes (unless it uses `visualPrompts`), `visualPrompts` with another model or task, an unknown `classId`, a prompt too small or outside the image, or `classMapping`, and a provider model without a provider key saved in the dataset workspace's **Settings > API Keys** (`code`: `missing_provider_api_key`). A `referenceImageId` that is not an image in this dataset returns `404`. A provider error carries the provider's message: `422` when the provider answers `400`, `401`, `402`, `403`, or `404` (a rejected key, model, or request, or an unpaid provider balance; `code`: `provider_refused` for rejected credentials, including Google's `API_KEY_INVALID`, and provider responses `401`–`404`), `429` for its rate limit, and `503` for any other provider error. Depth datasets return `400`. On Premise datasets, cloud storage datasets whose AI features are off or whose credential is disconnected, and datasets with more than 3 image channels return `409`.

### Find Similar Images

```http
GET /v1/images/{imageId}/similar
```

**Python SDK:** `client.images.find_similar_images(image_id)`

Returns up to 24 visually similar `images` from public datasets and from your own and team datasets, each with `score`
(0-1), a signed `thumbnailUrl`, and the source `dataset` (`owner`, `dataset`, `license`). The source dataset and
datasets holding a copy of the query image are excluded; `includeSourceDataset=true` keeps them and drops only the
copies. `license` (comma-separated identifiers from [Available Licenses](../data/datasets.md#available-licenses), with
`None` for datasets without one) and `publicOnly=true` (public datasets alone) narrow the search, which still returns up
to 24 images. Requires an API key with view access to the image; an image that has not been embedded yet is embedded
first, and `503` means that preparation failed, so retry. A cloud storage image's own dataset is included only for its
workspace, and `409` means the image's storage has AI features off or is an On Premise dataset.

### Auto-Annotate a Dataset

```http
POST /v1/datasets/{owner}/{dataset}/predict/batch
```

**Python SDK:** `client.datasets.create_batch(owner, dataset, body={...})` (`ultralytics-platform>=0.1.57`)

Queues a run that labels the dataset's unlabeled images with the model and returns `202`. No dataset version is saved unless you set `captureDatasetVersion: true`, which saves one first (Platform-hosted datasets only; a cloud storage dataset returns `409`).
The body takes the same `modelId`, `confidence`, `iou`, and `classMapping` fields as the single-image endpoint, plus
`includeAnnotated` (default `false`) to also annotate images that already have labels, and `maxImages` to annotate at most that many target images, oldest first. With `modelId` `yoloe26x`,
`visualPrompts` and `referenceImageId` (required with them; `422` without it, `404` when that image is no longer in the
dataset) find objects like the examples in the run's images (unlabeled only, unless `includeAnnotated`), on detect, segment, and
OBB datasets; the examples are encoded
once when the run starts. A [class-prompted model](https://platform.ultralytics.com/models) detects
the dataset classes without confidence scores, and a provider model needs a provider key saved in the dataset
workspace's **Settings > API Keys** (`422`, `code`: `missing_provider_api_key`, before the run is admitted). Existing labels are never changed, predictions that overlap an existing label of the
same class by more than `iou` are skipped, and the run is billed for the images it actually
processes (nothing with `vlm-2b` or `vlm-4b` while they are free). `402` means the balance cannot cover the estimate; its body gives the run's `images`, `costCents`, `balanceCents`, and `affordableImages`, the `maxImages` value the balance covers. `409` means the dataset is not ready, its storage has AI features off or is On Premise, has no images left to
annotate, or already has a run in progress, and `422` that the dataset has no classes, or that a class-prompted model
was given a dataset of a task it doesn't annotate (only `vlm-2b` and `vlm-4b` take segment and OBB datasets) or one outside 1–200 classes: create the classes with the
[classes endpoint](#manage-classes) before calling this endpoint, which is what the app's Map classes step does before it
starts a run.

`GET` on the same path (`client.datasets.batch(owner, dataset)`) returns the in-flight run and its progress, or the last
finished run until it is dismissed, whose `results` include `partialImages` when a generative model's run kept only the
complete boxes of truncated output; `DELETE` (`client.datasets.delete_batch(owner, dataset)`) cancels an in-flight run or
settles billing and dismisses the finished summary. It returns `action` (`cancelled`, `dismissed`, or `none` when
there was nothing to cancel or dismiss) and `jobId` (null without a run).

The same endpoint [blurs faces](../data/datasets.md#blur-faces) with `"operation": "blur"`, `confidence` (default
`0.25`), and `boxScale` (`0.5`–`1.5`, default `1`); `imageId` limits the run to one image. It creates no version and
never changes labels. Send `"preview": true` to process up to six images without changing them, then send the returned
`jobId` as `previewJobId` with the same settings to apply; an applied preview cannot be reused and returns `409`.
While a preview is pending, pass its ID as `previewJobId` to `DELETE` to discard it.

```json
{ "operation": "blur", "confidence": 0.25, "boxScale": 1, "preview": true }
```

### Bulk Move Images

```http
PATCH /v1/images/bulk
```

**Python SDK:** `client.images.update_bulk(image_ids=..., split=...)` (`where=...` and `sample=...` need
`ultralytics-platform>=0.2.25`)

Moves up to 1,000 images from one dataset into a different split, or up to 5,000 with `sample`.

```json
{
    "imageIds": ["65f1c0a2b3d4e5f601234567"],
    "split": "val",
    "conflictPolicy": "skip"
}
```

To move by filter or at random instead, send `where`, alone or with `sample`, as for
[Bulk Delete Images](#bulk-delete-images). This moves 200 random images of the 1,000 in `train` to `val`:

```json
{
    "where": { "owner": "acme-vision", "dataset": "warehouse", "labels": "all", "split": "train" },
    "sample": { "size": 200, "total": 1000 },
    "split": "val"
}
```

Filename or content conflicts return `409` until you choose a basket-wide `conflictPolicy` of `skip`, `keep_both`, or
`replace`. The response reports `modifiedCount`, `skippedCount`, `targetSplit`, and, while more matches remain,
`nextCursor`.

### Bulk Delete Images

```http
DELETE /v1/images/bulk
```

**Python SDK:** `client.images.delete_bulk(image_ids=...)` (`where=...` needs `ultralytics-platform>=0.2.5`; `sample=...`
needs `ultralytics-platform>=0.2.10`)

```json
{
    "imageIds": ["65f1c0a2b3d4e5f601234567", "65f1c0a2b3d4e5f601234568"]
}
```

Deletes up to 1,000 images from a single dataset and returns `deletedCount` and `deletedImageIds`. To delete by
filter instead, send the same [`where` selection](#copy-or-move-images) as Copy or Move Images and continue with
`nextCursor`. Each call commits on its own, so retrying a filtered delete after a timeout can delete the next matching
batch. Without `sample`, a filtered delete takes matches in ascending ID order, never at random.

To delete a random subset in one call, send `where` without `limit` or `cursor` plus `sample`: `size` is the number of
images to delete (up to 5,000) and `total` is the matching count from [List Dataset Images](#list-dataset-images) with
the same filters and `hasError=false`. Platform deletes exactly `size` images in the same stable shuffle as
`sort=random`; if the matching count has changed, it returns `409` and deletes nothing.

### Get Signed Image URLs

```http
POST /v1/images/urls
```

**Python SDK:** `client.images.urls(image_ids=...)`

Returns temporary signed URLs for up to 100 image IDs from one dataset.

```json
{
    "imageIds": ["65f1c0a2b3d4e5f601234567"]
}
```

**Response:** `urls`, `thumbnails`, and `depths` (depth target previews for paired depth images), all keyed by image ID.

---

## Projects API

Organize your models into projects. Each model belongs to one project. See
[Projects documentation](../train/projects.md).

### List Projects

```http
GET /v1/projects/{owner}
```

**Python SDK:** `client.projects.list(owner)`

**Query Parameters:**

| Parameter | Type | Description                                        |
| --------- | ---- | -------------------------------------------------- |
| `limit`   | int  | Maximum projects to return (default: 20, max: 500) |

### Get Project

```http
GET /v1/projects/{owner}/{project}
```

**Python SDK:** `client.projects.retrieve(owner, project)`

Returns the `project` object, a `models` array of per-model summaries (status, metrics, epochs, weights, train args),
and `isOwner`. Pass `search` (max 200 chars) to filter `models` by model name or metadata.

### Create Project

```http
POST /v1/projects
```

**Python SDK:** `client.projects.create(project=..., name=...)`

| Field         | Type   | Required | Description                                                                                                      |
| ------------- | ------ | -------- | ---------------------------------------------------------------------------------------------------------------- |
| `project`     | string | Yes      | Project name used in Platform URLs                                                                               |
| `name`        | string | Yes      | Display name (max 100 chars)                                                                                     |
| `description` | string | No       | Description (max 1000 chars)                                                                                     |
| `visibility`  | string | No       | `public` or `private` (default: the workspace's [default visibility](../account/settings.md#default-visibility)) |
| `tags`        | array  | No       | Up to 50 tags                                                                                                    |
| `license`     | string | No       | Project license identifier                                                                                       |
| `metadata`    | object | No       | Custom JSON metadata                                                                                             |
| `owner`       | string | No       | Team workspace handle; defaults to your personal workspace                                                       |

=== "cURL"

    ```bash
    curl -X POST \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -H "Content-Type: application/json" \
      -d '{
        "project": "inspection",
        "name": "Inspection",
        "description": "Detection experiments",
        "metadata": {"department": "manufacturing", "cost_center": "cv-01"}
      }' \
      https://api.ultralytics.com/v1/projects
    ```

=== "Python"

    ```python
    created = client.projects.create(
        project="inspection",
        name="Inspection",
        description="Detection experiments",
        metadata={"department": "manufacturing", "cost_center": "cv-01"},
    )
    owner, project = created["owner"], created["project"]
    ```

**Response (`201`):** `id`, `owner`, `project`, `region`.

A `project` slug that already exists in the workspace, including one in Trash, returns `409`.

### Update Project

```http
PATCH /v1/projects/{owner}/{project}
```

**Python SDK:** `client.projects.update(owner, project)`

Accepted fields: `name`, `description`, `visibility`, `metadata`, `tags`, `license`, `archived`, `iconColor`,
`iconLetter`, `viewPreferences`, and `starred`. Send `starred` alone to star or unstar for yourself: with any other field the update returns `400`.

```json
{
    "metadata": { "department": "research", "program": "inspection" }
}
```

Send an empty `metadata` object (`{}`) to clear it. Project metadata uses the same 128-character key and
500,000-character serialized-object limits as dataset metadata. A `name` change that changes the slug returns `409`
while any model in the project is starting training.

### Delete Project

```http
DELETE /v1/projects/{owner}/{project}
```

**Python SDK:** `client.projects.delete(owner, project)`

Moves the project and its models to [trash](../account/trash.md), returning `cascadedModels`, and permanently deletes
their deployments. Restoring the project does not restore deployments. `502` means deployment cleanup did not finish;
the models stay in Trash until it succeeds.

### Clone Project

```http
POST /v1/projects/{owner}/{project}/clone
```

**Python SDK:** `client.projects.clone(owner, project)`

Clones an accessible project and its completed models. The optional body accepts `project`, `name`, `description`,
`visibility`, `license`, a destination `owner`, and `models`, a list of model names to clone instead of every completed
model. Without `visibility`, the clone is private when the destination workspace's
[default visibility](../account/settings.md#default-visibility) is Private and otherwise keeps the source's visibility.
A clone whose models would exceed the destination workspace's model limit returns `403` and copies nothing.

---

## Models API

Manage trained YOLO models — view metrics, download weights, run inference, and monitor training. See
[Models documentation](../train/models.md).

### List Models in a Project

```http
GET /v1/models/{owner}/{project}
```

**Python SDK:** `client.models.list(owner, project)`

Listed models omit their validation `plots` and `trainResults`; [Get Model](#get-model) returns them.

**Query Parameters:**

| Parameter | Type | Description                                      |
| --------- | ---- | ------------------------------------------------ |
| `limit`   | int  | Maximum models to return (default: 20, max: 100) |

### Get Model

```http
GET /v1/models/{owner}/{project}/{model}
```

**Python SDK:** `client.models.retrieve(owner, project, model)`

**Query Parameters:**

| Parameter  | Type | Description                                                             |
| ---------- | ---- | ----------------------------------------------------------------------- |
| `analysis` | int  | Set to `1` to return per-image validation analysis instead of the model |

The default response contains the `model` object — status, task, metrics, `trainArgs`, `trainResults`, `classNames`,
`computeCost`, `metadata`, and more — plus `isOwner`.

### Create Model

```http
POST /v1/models
```

**Python SDK:** `client.models.create(body=...)`

Creates an untrained model record you can attach weights to or train.

| Field         | Type   | Required | Description                                                                   |
| ------------- | ------ | -------- | ----------------------------------------------------------------------------- |
| `project`     | string | Yes      | Destination project name                                                      |
| `owner`       | string | No       | Workspace handle; defaults to your personal workspace                         |
| `model`       | string | No       | Model name used in Platform URLs; generated when omitted                      |
| `name`        | string | No       | Display name (only accepted alongside `model`)                                |
| `description` | string | No       | Description (max 1000 chars)                                                  |
| `task`        | string | No       | `detect`, `segment`, `semantic`, `depth`, `classify`, `pose`, `obb`, or `ocr` |
| `metadata`    | object | No       | Custom JSON metadata                                                          |
| `trainArgs`   | object | No       | Training arguments to record                                                  |
| `metrics`     | object | No       | Metrics such as `mAP50`, `mAP50-95`, `precision`, `recall`                    |
| `epochs`      | number | No       | Epoch count for an already-trained model                                      |
| `version`     | string | No       | Version label (max 50 chars)                                                  |

**Response (`201`):** `id`, `owner`, `project`, `model`, `name`, `region`. If the project already has that `model` slug, including on a model in Trash, the new model gets a numeric suffix such as `-2`. The response returns the slug and display name used.

!!! note "Model File Upload"

    To attach `.pt` weights, request a signed upload URL with `assetType: "models"` and this model's `id` as `assetId`,
    `PUT` the file to the returned URL, then call `POST /v1/upload/complete` with the returned `sessionId`. The
    filename must end in `.pt` (see [Get Signed Upload URL](#get-signed-upload-url)).

### Update Model

```http
PATCH /v1/models/{owner}/{project}/{model}
```

**Python SDK:** `client.models.update(owner, project, model)`

Accepted fields include `name`, `description`, `color`, `metadata`, `status`, `license`, `datasetSlug`, `trainArgs`,
`trainResults`, `epochs`, `bestEpoch`, `bestFitness`, `version`, `trainingError`, and `starred`. Send `starred` alone to star or unstar for yourself: with any other field the update returns `400`. Passing `projectId` on its
own moves the model into another project of the same owner; the response returns the model's `slug` in the destination,
`renamed: true` when that slug was already taken there, and `409` while the model is still training. A `name` change
that changes the slug returns `409` while training is starting, and a `status` change returns `409` while a cloud
training job is starting or active.

```json
{
    "metadata": { "release": "candidate-3", "reviewed": true }
}
```

Custom `metadata` is separate from training-owned fields such as `trainArgs`, `environment`, and `trainResults`, and
uses the same size limits as dataset metadata.

### Delete Model

```http
DELETE /v1/models/{owner}/{project}/{model}
```

**Python SDK:** `client.models.delete(owner, project, model)`

Moves the model to [trash](../account/trash.md) for 30 days and permanently deletes every deployment using it, including
pending replacements. Restoring the model does not restore deployments.

### Download Model Files

```http
GET /v1/models/{owner}/{project}/{model}/files
```

**Python SDK:** `client.models.files(owner, project, model)`

Returns short-lived signed URLs for the model's weights, named after the model (`{model}.pt`).

```json
{
    "files": [
        {
            "name": "my-model.pt",
            "size": 6534127,
            "downloadUrl": "https://...amazonaws.com/...&X-Amz-Signature=..."
        }
    ]
}
```

### Find Images Similar to Worst Validation Images

```http
GET /v1/models/{owner}/{project}/{model}/similar-images
```

**Python SDK:** `client.models.find_similar_training_images(owner, project, model)`

Returns up to 100 `images`, in the same shape as [Find Similar Images](#find-similar-images), that look like the
validation images this training run scored worst on, excluding images its training dataset already holds. Pass `hashes`
(comma-separated, up to 100) to search from a subset of those worst images, and `license` or `publicOnly` to narrow the
search as in [Find Similar Images](#find-similar-images). Requires an API key with access to the model's workspace. The
list is empty when the run recorded no per-image results, and `404` also means the worst images are not embedded yet:
run [dataset embeddings](#dataset-embeddings) on the training dataset first.

### Clone Model

```http
POST /v1/models/{owner}/{project}/{model}/clone
```

**Python SDK:** `client.models.clone(owner, project, model, project_body=...)`

Copies an accessible model into an existing project.

```json
{
    "owner": "acme-vision",
    "project": "inspection",
    "model": "v3-copy",
    "name": "V3 Copy",
    "description": "Cloned from a public model"
}
```

| Field         | Type   | Required | Description                                          |
| ------------- | ------ | -------- | ---------------------------------------------------- |
| `project`     | string | Yes      | Destination project name                             |
| `owner`       | string | No       | Destination workspace; defaults to your personal one |
| `model`       | string | No       | Destination model name                               |
| `name`        | string | No       | Destination display name                             |
| `description` | string | No       | Description for the clone                            |

### Run Inference

```http
POST /v1/models/{owner}/{project}/{model}/predict
```

**Python SDK:** `client.models.predict(owner, project, model, body=...)`

Public models can be predicted without authentication. Private and shared models require an API key with access to the
parent project.

**Multipart Form:**

{% include "macros/platform-inference-parameters.md" %}

Provide either `file` or `source`. Depth models also accept `bits` (`8`, `12`, or `16`) to select the depth map's PNG
quantization. Requests that exceed the service's input limits return `413`.

=== "cURL"

    ```bash
    curl -X POST \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -F "file=@image.jpg" \
      -F "conf=0.5" \
      https://api.ultralytics.com/v1/models/acme-vision/inspection/v3/predict
    ```

=== "Python"

    ```python
    with open("image.jpg", "rb") as f:
        resp = client.models.predict("acme-vision", "inspection", "v3", body={"file": f, "conf": 0.5})
    results = resp["images"][0]["results"]
    ```

**Response:**

Each entry in `images` carries `shape`, `speed`, `results` (up to 1,000 per image, 300 for RT-DETR models), and, for
dense-prediction tasks, a `semantic_mask` or `depth` PNG payload (depth values are `pixel × max / divisor`, with divisor
255 for the default 8-bit map and 65535 when `bits` is 12 or 16). The `metadata` object reports image count, function
timings, task, and service versions. Internal model paths are never returned.

```json
{
    "images": [
        {
            "shape": [1080, 1920],
            "speed": { "preprocess": 2.1, "inference": 12.4, "postprocess": 1.3 },
            "results": [
                {
                    "class": 0,
                    "name": "person",
                    "confidence": 0.92,
                    "box": { "x1": 100, "y1": 50, "x2": 300, "y2": 400 }
                }
            ]
        }
    ],
    "metadata": {
        "imageCount": 1,
        "functionTimeAlive": 184.2,
        "functionTimeCall": 0.31,
        "task": "detect",
        "version": { "ultralytics": "8.4.120" }
    }
}
```

### Run an Annotation Model

```http
POST /v1/predict
```

**Python SDK:** `client.inference.predict(model=..., file=..., classes=[...])` (`ultralytics-platform>=0.1.125`), or `source=...` in place of `file=...` (`ultralytics-platform>=0.1.139`)

Runs one of Platform's [class-prompted annotation models](../data/annotation.md#class-prompted-smart-annotation) on
an image you send, with no project or deployment of your own, and finds the classes you name. An API key is
required, and each successful image is billed to the workspace's credit balance, except with `vlm-2b` and `vlm-4b`,
which are free for a limited time and need no credits. Provider models such as `gemma`, `gpt-6.2-sol` and
`gemini-helium` also require a provider key in the workspace's
[**Settings > API Keys**](../account/api-keys.md#provider-keys-for-agents-and-annotation).
For `gemma`, save a **Google Gemini** API key. The Platform processing fee applies even when [Google's free tier](https://aistudio.google.com/docs/pricing#gemma-4) covers the tokens.

**Multipart Form:**

| Field       | Type    | Description                                                                                                                                                 |
| ----------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`     | string  | Model ID, such as `vlm-4b`, `gemma`, `lens`, or `gpt-6.2-sol`                                                                                               |
| `file`      | file    | Image to run the model on, one per request; send this or `source`                                                                                           |
| `source`    | string  | A public image URL, or a base64-encoded image, plain or as a `data:` URL, in place of `file`                                                                |
| `classes`   | string  | Class name to detect; repeat the field for each of 1–200 names, or send one field holding a list (`person, bus` or `["person", "bus"]`)                     |
| `task`      | string  | `detect` (default), or with `vlm-2b` and `vlm-4b` also `segment` for polygons or `obb` for rotated boxes; other models return `400` for `segment` and `obb` |
| `normalize` | boolean | Return box coordinates from 0 to 1 instead of pixels                                                                                                        |

The `model` enum in [`openapi.json`](https://platform.ultralytics.com/openapi.json) lists every accepted ID. Other
fields, including `conf`, `iou` and `imgsz`, are rejected with `400`, as is a request with neither `file` nor `source`.
Keep the request under 4.5 MB, one image and its fields: a larger request returns `413`, and an image that can't be read,
or a `source` that can't be fetched or decoded, returns `422`. Without credits a billed model
returns `402`, and a provider model without a saved provider key, or with one the provider refuses, returns `422`.
`503` means the prediction service or the model's provider is unavailable, or the model did not finish within about two
minutes, so retry in a minute.

=== "cURL"

    ```bash
    curl -X POST \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -F "model=vlm-4b" \
      -F "file=@image.jpg" \
      -F "classes=person" \
      -F "classes=bus" \
      https://api.ultralytics.com/v1/predict
    ```

=== "Python"

    ```python
    import requests

    # Endpoint URL and API key
    url = "https://api.ultralytics.com/v1/predict"
    api_key = "YOUR_API_KEY"

    # Model and classes to detect (1-200 names)
    args = {"model": "vlm-4b", "classes": ["person", "bus"]}

    with open("image.jpg", "rb") as f:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            data=args,
            files={"file": f},
        )

    print(response.json())
    ```

=== "Python SDK"

    ```python
    with open("image.jpg", "rb") as f:
        resp = client.inference.predict(model="vlm-4b", file=f, classes=["person", "bus"])
    results = resp["images"][0]["results"]
    ```

**Response:**

The same shape as [Run Inference](#run-inference). Each result carries the class `name`, its index in the `classes` you
sent, and a `box` in the pixels of the image you sent. With `task=segment` the `box` encloses the object and `segments`
holds its polygon as `x` and `y` vertex arrays; with `task=obb` the `box` holds the four corners `x1`, `y1` to `x4`, `y4`.
Results have no `confidence`, and a class that is not in the image returns no result.

### Check Training Progress

```http
GET /v1/models/{owner}/{project}/{model}/training
```

**Python SDK:** `client.models.training(owner, project, model)`

Returns `job`, containing status, epoch progress, timing, compute details, train args, epoch metrics, and safe error
details, or `null` when the model has never been trained. Models in public projects are readable without
authentication. The project owner and workspace members also get `job.console`, the run's last 50 console lines, in
every state except `starting`, and the real error message of a failed run; anyone else gets the generic message
`Training failed. Please try again.`

### Cancel Training

```http
DELETE /v1/models/{owner}/{project}/{model}/training
```

**Python SDK:** `client.models.delete_training(owner, project, model)`

Terminates the running compute instance and marks the job cancelled. Returns `409` when training is no longer active.

---

## Training API

Launch YOLO training on cloud GPUs and monitor progress in real time. See
[Cloud Training documentation](../train/cloud-training.md).

```mermaid
stateDiagram-v2
    [*] --> Training: POST start
    Training --> Training: GET progress
    Training --> Cancelled: DELETE
    Training --> Ready: complete
    Ready --> [*]: deploy or export
```

### Get GPU Availability

```http
GET /v1/training/gpu-availability
```

**Python SDK:** `client.training.gpu_availability()`

Returns current stock status keyed by GPU ID. Public and unauthenticated; pass `managed=true` to include managed
training capacity, which does require an API key.

### Start Training

```http
POST /v1/training/start
```

**Python SDK:** `client.training.start(model_id=..., train_args=...)`

| Field                   | Type    | Required | Description                                                                                                                                                                                                                                                                                                                 |
| ----------------------- | ------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `modelId`               | string  | Yes      | ID of the model to train                                                                                                                                                                                                                                                                                                    |
| `trainArgs`             | object  | Yes      | YOLO training arguments; `model`, `data`, and `epochs` are required. `model` is an official weights file such as `yolo26n.pt` or `rtdetr-x.pt`, or a `ul://username/project/model` URI. `data` is a `ul://username/datasets/slug` dataset URI or a built-in dataset YAML such as `coco8.yaml`. An unknown key returns `400` |
| `gpuType`               | string  | No       | Cloud GPU to use (default: `rtx-4090`)                                                                                                                                                                                                                                                                                      |
| `captureDatasetVersion` | boolean | No       | Save an immutable dataset version for this run (default: `false`)                                                                                                                                                                                                                                                           |

=== "cURL"

    ```bash
    curl -X POST \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -H "Content-Type: application/json" \
      -d '{
        "modelId": "65f1c0a2b3d4e5f601234599",
        "gpuType": "rtx-4090",
        "trainArgs": {
          "model": "yolo26n.pt",
          "data": "ul://acme-vision/datasets/warehouse",
          "epochs": 100,
          "imgsz": 640,
          "batch": 16
        }
      }' \
      https://api.ultralytics.com/v1/training/start
    ```

=== "Python"

    ```python
    resp = client.training.start(
        model_id="65f1c0a2b3d4e5f601234599",
        gpu_type="rtx-4090",
        train_args={
            "model": "yolo26n.pt",
            "data": "ul://acme-vision/datasets/warehouse",
            "epochs": 100,
            "imgsz": 640,
            "batch": 16,
        },
    )
    print(resp["billing"]["estimatedCostDisplay"])
    ```

**Response:**

```json
{
    "modelId": "65f1c0a2b3d4e5f601234599",
    "status": "starting",
    "gpuType": "rtx-4090",
    "estimatedCost": { "pricePerHour": 0.89, "gpuMemoryGb": 24 },
    "billing": {
        "estimatedCostCents": 178,
        "estimatedCostDisplay": "$1.78",
        "balanceCents": 2500
    }
}
```

Training returns `400` when `data` is a dataset ID or a Platform dataset path without `ul://`, or when the model task
cannot train the dataset task, `402` when your credit balance is too low, `409` when the dataset's cloud storage has AI
features off or is disconnected, and `503` when no capacity is available for the requested GPU.

!!! note "GPU Types"

    26 GPU types are available, from `rtx-2000-ada` through `b300`, including `rtx-4090`, `l40s`, `a100-80gb-pcie`,
    `a100-80gb-sxm`, `rtx-pro-6000`, `h100-sxm`, `h200-sxm`, and `b200`. See
    [Cloud Training](../train/cloud-training.md) for the full list.

### Estimate Training Cost

```http
POST /v1/training/start/estimate
```

**Python SDK:** `client.training.estimate(model_id=..., train_args=...)` (`ultralytics-platform>=0.1.138`)

Takes the same body as [Start Training](#start-training) and runs the same checks, then returns what starting would cost
without starting the run or spending credits. It returns `400`, `402`, `403`, `404`, `409`, or `429` where a start
would, including `402` when the balance can't cover the estimate and `409` when the model is already training. Some
checks run only when a run starts, so an estimate can succeed where the start returns, for example, `503` because no GPU
is free, or `429` with `code` `FREE_CREDIT_GPUS_IN_USE` because accounts that have never paid are using all the cloud
GPUs they share. Neither charges you: try again in a few minutes, or for the `429` add credit to start now.

```json
{
    "payer": "acme-vision",
    "gpuType": "rtx-4090",
    "gpuDisplayName": "RTX 4090",
    "estimatedCost": { "pricePerHour": 0.89, "gpuMemoryGb": 24 },
    "billing": {
        "estimatedCostCents": 178,
        "estimatedCostDisplay": "$1.78",
        "balanceCents": 2500
    },
    "replacesResults": false
}
```

`payer` is the workspace whose credits pay for the run, and `replacesResults` is `true` when starting clears the
model's earlier training results. The estimate is based on `epochs` and ignores `trainArgs.time`. Usage is billed by
duration, so a run can cost more than its estimate.

---

## Exports API

[Convert models](https://www.ultralytics.com/blog/how-to-export-ultralytics-yolo-models-using-ultralytics-platform) to optimized formats like ONNX, TensorRT, CoreML, and LiteRT for
[edge deployment](https://www.ultralytics.com/glossary/edge-ai).

### List Exports

```http
GET /v1/models/{owner}/{project}/{model}/exports
```

**Python SDK:** `client.exports.list(owner, project, model)`

**Query Parameters:**

| Parameter | Type   | Description                                                                      |
| --------- | ------ | -------------------------------------------------------------------------------- |
| `status`  | string | Filter by `queued`, `starting`, `running`, `completed`, `failed`, or `cancelled` |
| `limit`   | int    | Maximum exports to return (default: 20, max: 100)                                |

**Response:** `exports` (newest first, up to `limit`), `statusCounts`, and `region`. `statusCounts` maps each status to the number of the model's exports that match the `status` filter, counted before `limit` applies, for example `{"completed": 12, "failed": 1}`. Statuses with no matching exports are omitted.

### Create Export

```http
POST /v1/models/{owner}/{project}/{model}/exports
```

**Python SDK:** `client.exports.create(owner, project, model, format=...)`

| Field     | Type   | Required    | Description                                                                                                                                                                                                      |
| --------- | ------ | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `format`  | string | Yes         | Target export format (see table below)                                                                                                                                                                           |
| `gpuType` | string | Conditional | Required when `format` is `engine`; use a supported [GPU or Jetson target](../train/models.md#nvidia-jetson-tensorrt-targets)                                                                                    |
| `args`    | object | No          | Export options: `imgsz`, `quantize`, `dynamic`, `simplify`, `opset`, `conf`, `iou`, `batch`, `workspace`, `nms`, `optimize`, and `name` (device target for RKNN, QNN, Hailo, Ascend, Xilinx, AXERA, and Axelera) |

=== "cURL"

    ```bash
    curl -X POST \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -H "Content-Type: application/json" \
      -d '{"format": "onnx", "args": {"imgsz": 640, "quantize": 16}}' \
      https://api.ultralytics.com/v1/models/acme-vision/inspection/v3/exports
    ```

=== "Python"

    ```python
    export = client.exports.create("acme-vision", "inspection", "v3", format="onnx", args={"imgsz": 640, "quantize": 16})
    status = client.exports.retrieve("acme-vision", "inspection", "v3", export["id"])
    print(status["export"]["status"])
    ```

Each format honors only the options in its **Export arguments** column of the export table below: a non-default `batch`,
`dynamic`, `opset`, `simplify`, `workspace`, or `optimize` value for a format that does not support it returns `400`.
`imx` exports are INT8 only and available for detect, segment, classify, and pose models; a model whose name identifies
a YOLO model other than YOLOv8n or YOLO11n returns `400`.

**Response (`201`):** `id`, `format`, `status` (`queued` or `running`), `region`, and `gpuType` for TensorRT exports.
While an export of the same format is in flight for the model, a new request returns `409` whatever its `args`.
An account can run two TensorRT exports on cloud GPUs at a time; another one returns `429` with `code` `EXPORT_LIMIT`, so
retry when a running export finishes. Accounts that have never paid also share a limited pool of cloud GPUs and can get
this `429` with fewer exports running. Jetson targets don't count toward these limits.

**Supported Formats:**

Use the `format` argument from any row of the shared export table below except PyTorch, which is the source
format, and PyTorch ExportedProgram (`pt2`), which is not available through the API.

{% include "macros/export-table.md" %}

### Get Export Status

```http
GET /v1/models/{owner}/{project}/{model}/exports/{exportId}
```

**Python SDK:** `client.exports.retrieve(owner, project, model, export_id)`

Returns the `export` object with `status`, `format`, `args`, `gpuType` (TensorRT only), timestamps, and — once complete —
a `file` object containing `size`, `downloadUrl`, and `downloadFilename`. A failed export has an `error` object with
`message` and `timestamp`. The project owner and workspace members get the real cause in `message`; anyone else who
[lists the exports](#list-exports) of a public model gets `Export failed. Please try again.`

### Create Mobile Import Link

```http
POST /v1/models/{owner}/{project}/{model}/exports/{exportId}/mobile
```

**Python SDK:** none yet; send the HTTP request directly.

Returns `importUrl` and `expiresAt` for opening a completed CoreML, Core AI, or LiteRT export in the
[Ultralytics YOLO app](../train/models.md#open-on-iphone-or-android). The link expires after 24 hours,
and anyone with it can download the export until then. An incomplete or incompatible export returns `409`.

### Cancel or Delete Export

```http
DELETE /v1/models/{owner}/{project}/{model}/exports/{exportId}
```

**Python SDK:** `client.exports.delete(owner, project, model, export_id)`

Cancels an active export or deletes a finished one and its file. The response reports which happened:

```json
{
    "success": true,
    "action": "cancelled"
}
```

---

## Deployments API

Deploy models to dedicated inference endpoints with health checks and monitoring. See
[Endpoints documentation](../deploy/endpoints.md).

```mermaid
stateDiagram-v2
    [*] --> Deploying: create
    Deploying --> Ready
    Ready --> Stopped: stop
    Stopped --> Deploying: start
    Ready --> Deploying: replace
    Ready --> Ready: predict
    Ready --> [*]: delete
    Stopped --> [*]: delete
```

### List Deployments

```http
GET /v1/deployments/{owner}
```

**Python SDK:** `client.deployments.list(owner)`

**Query Parameters:**

| Parameter | Type   | Description                                                          |
| --------- | ------ | -------------------------------------------------------------------- |
| `status`  | string | `creating`, `deploying`, `ready`, `stopping`, `stopped`, or `failed` |
| `model`   | string | Filter by `{project}/{model}`, for example `inspection/v3`           |
| `limit`   | int    | Maximum deployments to return (default: 20, max: 100)                |

Anonymous callers must filter by one public model; listing a whole workspace requires authentication.

**Response:** `deployments` (newest first, up to `limit`), `total`, `statusCounts`, and `region`. `total` is the number of deployments that match the `status` and `model` filters, counted before `limit` applies, and `statusCounts` splits that number by status, for example `{"ready": 3, "stopped": 2}`. Statuses with no matching deployments are omitted.

### Create Deployment

```http
POST /v1/deployments/{owner}
```

**Python SDK:** `client.deployments.create(owner, project=..., model=..., deployment=..., name=..., region=...)`

**Body:**

```json
{
    "project": "inspection",
    "model": "v3",
    "deployment": "edge-1",
    "name": "Edge 1",
    "region": "us-central1"
}
```

| Field        | Type   | Required | Description                                     |
| ------------ | ------ | -------- | ----------------------------------------------- |
| `project`    | string | Yes      | Project containing the model                    |
| `model`      | string | Yes      | Model to deploy                                 |
| `deployment` | string | Yes      | Deployment name used in Platform URLs           |
| `name`       | string | Yes      | Display name                                    |
| `region`     | string | Yes      | One of 42 supported deployment regions          |
| `cpu`        | number | No       | vCPU cores: 1 (default), 2, 4, 6, or 8          |
| `memoryGi`   | number | No       | Memory in GiB: 2 (default), 4, 8, 16, 24, or 32 |

**Response (`201`):** `id`, `deployment`, `status` (`creating`), `message`, and `region`.

!!! note "Resource Sizing"

    The default 1 vCPU / 2 GiB size scales to zero when idle and can use a free deployment allowance; other sizes use
    [metered pricing](../deploy/endpoints.md). The current values are returned in the `resources` object on every
    deployment read.

!!! tip "Region Selection"

    Choose a region close to your users for lowest latency. The Platform UI shows latency estimates for all 42
    available regions.

### Get Deployment

```http
GET /v1/deployments/{owner}/{deployment}
```

**Python SDK:** `client.deployments.retrieve(owner, deployment)`

Returns the `deployment` object with `status`, `statusMessage`, `region`, `serviceUrl`, `resources`, and custom
`metadata`, plus `camera` and `cameraApplying` for the owner.

### Update a Deployment

```http
PATCH /v1/deployments/{owner}/{deployment}
```

**Python SDK:** `client.deployments.update(owner, deployment, body=...)`

Send one of these bodies:

=== "Rename"

    ```json
    { "name": "Edge 1 (primary)" }
    ```

=== "Metadata"

    ```json
    { "metadata": { "site": "factory-1" } }
    ```

=== "Start"

    ```json
    { "action": "start" }
    ```

=== "Stop"

    ```json
    { "action": "stop" }
    ```

=== "Replace model"

    ```json
    {
        "action": "replace",
        "project": "inspection",
        "model": "v4",
        "name": "Edge 1 (v4)"
    }
    ```

=== "Resize"

    ```json
    { "action": "resize", "cpu": 2, "memoryGi": 4 }
    ```

=== "Camera"

    ```json
    { "action": "camera", "url": "rtsp://user:password@camera.example.com:554/stream" }
    ```

Renaming sets the `deployment` value in the URL to a slug of the new name, returned as `deployment`; the old path
returns `404` and the `serviceUrl` stays the same. An empty `metadata` object
clears custom metadata. Replacing rolls out a new revision while preserving the deployment ID, region, and endpoint
URL; the existing revision stays live if the rollout fails. The replacement model must be a completed model with weights
that your key can access. The camera action saves an RTSP or RTSPS camera that a ready endpoint with custom resources
keeps running inference on (see [Background Camera](../deploy/inference.md#background-camera)); `"url": null` removes
it, as does resizing back to the default size, and saving a camera on a default-size endpoint returns `403`. A camera
change returns `202` with `status` `ready` while it applies: poll the deployment until `cameraApplying` is no longer
`true`, then check `camera`; a failed change keeps the previous camera and sets `statusMessage`. Completed operations
return `200` with `status` `ready` or `stopped`; other operations still rolling out return `202` with `deploying` or
`stopping`.

### Delete Deployment

```http
DELETE /v1/deployments/{owner}/{deployment}
```

**Python SDK:** `client.deployments.delete(owner, deployment)`

Permanently removes the inference endpoint.

### Health Check

```http
GET /v1/deployments/{owner}/{deployment}/health
```

**Python SDK:** `client.deployments.health(owner, deployment)`

Pings and warms the endpoint, returning `healthy`, `latencyMs`, and the upstream `status` code.

### Run Inference on a Deployment

```http
POST /v1/deployments/{owner}/{deployment}/predict
```

**Python SDK:** `client.deployments.predict(owner, deployment, body=...)`

Routes an image or video through the dedicated endpoint. The request and response contracts match
[model inference](#run-inference). Camera streams are not proxied; send them to the endpoint URL as described in
[Live Camera Inference](../deploy/inference.md#stream-results-from-the-api).

**Multipart Form:**

{% include "macros/platform-inference-parameters.md" %}

### Get Metrics

```http
GET /v1/deployments/{owner}/{deployment}/metrics
```

**Python SDK:** `client.deployments.metrics(owner, deployment)`

**Query Parameters:**

| Parameter   | Type    | Description                                                                    |
| ----------- | ------- | ------------------------------------------------------------------------------ |
| `range`     | string  | `1h`, `6h`, `24h` (default), `7d`, or `30d`                                    |
| `sparkline` | boolean | Return the compact dashboard summary instead of full series (default: `false`) |
| `view`      | string  | `overview` returns only request, error, and P95 latency metrics                |

The full response contains `summary` (request totals, error rate, average and p50/p95/p99 latency) and `timeSeries`
(requests, errors, latency, CPU, memory, instance count). The sparkline response returns `requests24h`
(hourly request counts; hours without requests are omitted), `totalRequests`, `errorRate`, and `avgLatencyMs` (the
average of the hourly P95 latencies). With `view=overview`, `summary` holds `totalRequests`, `errorRate`,
and `p95LatencyMs`, and `timeSeries` holds `requests`, `errors`, and `latencyP95`.

### Get Logs

```http
GET /v1/deployments/{owner}/{deployment}/logs
```

**Python SDK:** `client.deployments.logs(owner, deployment)`

**Query Parameters:**

| Parameter   | Type   | Description                                                                                      |
| ----------- | ------ | ------------------------------------------------------------------------------------------------ |
| `severity`  | string | Comma-separated: `DEBUG`, `INFO`, `NOTICE`, `WARNING`, `ERROR`, `CRITICAL`, `ALERT`, `EMERGENCY` |
| `limit`     | int    | Entries to return (default: 50, max: 200)                                                        |
| `pageToken` | string | Pagination token from a previous response                                                        |

---

## Agents API

Save and manage [Agents](../agents.md) workflows. The API stores agent definitions; runs start from the Agents canvas,
where `https://platform.ultralytics.com/agents?workflow={id}` opens a saved agent. The Python SDK methods need
`ultralytics-platform>=0.1.74`.

Every operation accepts an optional `owner` query parameter with the username of a workspace you belong to (default:
your own). Listing needs viewer access; saving and deleting need editor access.

### List Agents

```http
GET /v1/workflows
```

**Python SDK:** `client.agents.list()`

| Parameter | Type   | Description                         |
| --------- | ------ | ----------------------------------- |
| `owner`   | string | Workspace username (default: yours) |
| `id`      | string | Return one agent with its `graph`   |
| `search`  | string | Filter by agent name                |

The response lists up to 100 agents in `workflows`, most recently updated first, each with `id`, `username`, `name`,
`version`, `createdAt`, and `updatedAt`. Requesting an `id` also returns the agent's `graph`.

### Save an Agent

```http
PUT /v1/workflows
```

**Python SDK:** `client.agents.save(name=..., graph=..., version=...)`

Send `version: 0` to create an agent. To update one, send its `id` and the `version` returned by your last list or save;
a stale `version` returns `409`, so list the agent again and retry. A graph whose connections form a cycle or give a
block more than one input returns `400`.

An edge from a **Gate** follows **True** by default. Set `"sourceHandle": "false"` on the edge to follow **False**.

A source **Dataset** block filters images before applying `maxInputs`. Set `config.labels` to `"all"`, `"labeled"`,
or `"unlabeled"`. For a class filter, supply the numeric ID and exact name, such as `{"labels": 0, "className": "person"}`.
On the destination, set `config.copy` to `"images"` (default), `"all"`, or `"selected"` to
[choose which annotations to keep](../agents.md#collect-images-for-review).

```python
from ultralytics_platform import Platform


def block(node_id, kind, x, config):
    return {
        "id": node_id,
        "type": "agent",
        "position": {"x": x, "y": 0},
        "data": {"label": kind, "type": kind, "config": config},
    }


graph = {
    "nodes": [
        block("images", "Dataset", 0, {"dataset": "official:coco8", "split": "val", "maxInputs": 2}),
        block("yolo", "YOLO", 220, {"model": "ul://ultralytics/yolo26/yolo26n", "task": "detect"}),
        block("output", "Output", 440, {}),
    ],
    "edges": [{"id": "e1", "source": "images", "target": "yolo"}, {"id": "e2", "source": "yolo", "target": "output"}],
    "templateId": "",
}

with Platform() as client:
    saved = client.agents.save(name="Detect COCO8", graph=graph, version=0)
    print(saved["id"], saved["version"], saved["errors"])
```

The response returns the agent `id`, its new `version`, and `errors`: blocks the canvas would flag, such as a
**Dataset** block with no dataset selected. The agent is saved either way. See
[`openapi.json`](https://platform.ultralytics.com/openapi.json) for every block type and its configuration.

### Delete an Agent

```http
DELETE /v1/workflows?id={id}
```

**Python SDK:** `client.agents.delete(id=...)`

Deletes the agent and cancels its active runs. Deleted agents do not appear in [Trash](#trash-api) and cannot be
restored.

---

## Trash API

View, restore, and permanently delete soft-deleted projects, datasets, and models. Items are purged automatically after
30 days. See [Trash documentation](../account/trash.md).

### List Trash

```http
GET /v1/trash
```

**Python SDK:** `client.lifecycle.trash()`

**Query Parameters:**

| Parameter | Type   | Description                                                                                   |
| --------- | ------ | --------------------------------------------------------------------------------------------- |
| `type`    | string | `all` (default), `project`, `dataset`, or `model`                                             |
| `page`    | int    | Page number (default: 1)                                                                      |
| `limit`   | int    | Items per page (default: 50, max: 200); `0` returns every item on one page                    |
| `id`      | string | With `type` `project` or `model`, preview the models and deployments that deleting it affects |

The response includes `items` (each with `daysRemaining`), `total`, `page`, `limit`, `totalPages`, and a `summary`
with totals by type. With `id`, it instead returns `resources`: the affected models and the deployments that would be
permanently deleted.

### Restore Item

```http
POST /v1/trash
```

**Python SDK:** `client.lifecycle.restore(id=..., type=...)`

```json
{
    "id": "65f1c0a2b3d4e5f601234567",
    "type": "dataset"
}
```

Restoring a project also restores the models that were trashed with it, reported as `restoredModels`.

### Permanently Delete

```http
DELETE /v1/trash
```

**Python SDK:** `client.lifecycle.delete_trash(body=...)`

Delete one item:

```json
{
    "id": "65f1c0a2b3d4e5f601234567",
    "type": "dataset"
}
```

Or empty the whole trash:

```json
{
    "all": true
}
```

The response reports `deletedCount`, plus `cascadedModels` and `survivingDeployments` where relevant.

!!! warning "Irreversible"

    Permanent deletion cannot be undone. The resource and all associated data are removed.

---

## Upload API

Upload files directly to cloud storage using signed URLs. Completing a model upload attaches its weights; completing a
dataset archive upload verifies it, and you then pass the session to [dataset ingest](#ingest-dataset-data), which also
completes a single-`PUT` upload itself if you skip that step. See [Data documentation](../data/index.md).

### Get Signed Upload URL

```http
POST /v1/upload/signed-url
```

**Python SDK:** `client.upload.signed_url(body=...)`

**Body:**

```json
{
    "assetType": "datasets",
    "assetId": "65f1c0a2b3d4e5f601234567",
    "filename": "warehouse.zip",
    "contentType": "application/zip",
    "totalBytes": 52428800
}
```

| Field         | Type   | Required | Description                       |
| ------------- | ------ | -------- | --------------------------------- |
| `assetType`   | string | Yes      | `datasets` or `models`            |
| `assetId`     | string | Yes      | ID of the target dataset or model |
| `filename`    | string | Yes      | Original filename (max 256 chars) |
| `contentType` | string | Yes      | MIME type                         |
| `totalBytes`  | number | Yes      | File size in bytes                |

!!! note "Upload Filenames"

    When `assetType` is `datasets`, `filename` must end in `.zip`, `.tar`, `.tar.gz`, `.tgz`, or `.ndjson`. Package
    loose images into an archive before uploading. When `assetType` is `models`, `filename` must end in `.pt`; ONNX,
    TorchScript, and other files return `400`.

**Response (files up to 5 GiB):**

```json
{
    "sessionId": "session_abc123",
    "uploadUrl": "https://...amazonaws.com/...&X-Amz-Signature=...",
    "expiresAt": "2026-02-22T12:00:00Z",
    "headers": { "Content-Type": "application/zip", "If-None-Match": "*" }
}
```

Upload the file with a `PUT` request to `uploadUrl` with every header returned in `headers`, which include the
`Content-Type` you declared. The headers are part of the signature, so send them unchanged. Dataset upload URLs are valid
for 12 hours and create-only: once the file is stored, a second `PUT` to the same URL is rejected.

**Response (files over 5 GiB):** `multipart` replaces `uploadUrl` and `headers`. This example is for a 6 GiB file, with
the list shortened to 2 of its 12 parts:

```json
{
    "sessionId": "session_abc123",
    "expiresAt": "2026-02-22T12:00:00Z",
    "multipart": {
        "uploadId": "<upload id>",
        "partSize": 536870912,
        "parts": [
            { "partNumber": 1, "url": "https://...amazonaws.com/...&X-Amz-Signature=..." },
            { "partNumber": 2, "url": "https://...amazonaws.com/...&X-Amz-Signature=..." }
        ]
    }
}
```

Split the file into consecutive chunks of `partSize` bytes, with the remainder in the last part, and `PUT` each chunk to
the `url` with its `partNumber`. Save the `ETag` response header of every part, then call
[Complete Upload](#complete-upload) with all of them; ingest can't complete a multipart upload for you.

### Complete Upload

```http
POST /v1/upload/complete
```

**Python SDK:** `client.upload.complete(session_id=...)`

```json
{
    "sessionId": "session_abc123",
    "md5": "<optional md5 hex>"
}
```

For a multipart upload, send every part's number and `ETag` in `parts`, and omit `md5`. The SDK accepts `parts` from
`ultralytics-platform>=0.2.23`.

```json
{
    "sessionId": "session_abc123",
    "parts": [
        { "partNumber": 1, "etag": "<ETag of part 1>" },
        { "partNumber": 2, "etag": "<ETag of part 2>" }
    ]
}
```

An incomplete or invalid `parts` list returns `400`, as does `md5` on a multipart upload. Leaving out `parts` returns
`404`, because the file isn't assembled yet.

**Response:** `success` and a `file` object with `size` and `contentType`. For models this attaches the weights; for
dataset archives, call [ingest](#ingest-dataset-data) next to start processing.

When `md5` is supplied it is checked against the stored object. A mismatch returns `400`; on a session that is not yet
complete it also deletes the uploaded file and leaves the session incomplete, so request a new signed URL and upload
again. A completed dataset session can be completed again while its archive exists, but competing completions with
different digests return `409`; model sessions are removed on completion. `checksum` is stored as model file metadata
and is not verified.

---

## Storage Integrations API

Connect Google Cloud Storage, Amazon S3, or Azure Blob Storage accounts, browse them as dataset sources, and turn their
AI features on or off.
See [Integrations documentation](../integrations/index.md).

Discovering and connecting storage require workspace admin access and a Pro or Enterprise plan (`403` otherwise);
listing integrations and browsing objects require editor access.

### List Integrations

```http
GET /v1/integrations/buckets
```

**Python SDK:** `client.storage_integrations.list()`

Returns `integrations`, each with `id`, `provider`, `credentialIdentity`, `targets`, `processing` (whether AI features are
on), and `createdAt`. Credentials are never returned.

### Discover Locations

```http
POST /v1/integrations/buckets/discover
```

**Python SDK:** `client.storage_integrations.discover(body=...)`

Lists the buckets or containers readable with the supplied credentials, without saving them.

=== "Google Cloud Storage"

    ```json
    {
        "provider": "gcs",
        "credentials": {
            "client_email": "svc@project.iam.gserviceaccount.com",
            "private_key": "-----BEGIN PRIVATE KEY-----\n...",
            "project_id": "my-project"
        }
    }
    ```

=== "Amazon S3"

    ```json
    {
        "provider": "s3",
        "credentials": {
            "access_key_id": "AKIA...",
            "secret_access_key": "...",
            "region": "us-east-1"
        }
    }
    ```

=== "Azure Blob Storage"

    ```json
    {
        "provider": "azure",
        "credentials": {
            "connection_string": "DefaultEndpointsProtocol=https;AccountName=..."
        }
    }
    ```

**Response:** `{"targets": ["my-bucket", "another-bucket"]}`

### Connect Storage

```http
POST /v1/integrations/buckets
```

**Python SDK:** `client.storage_integrations.create(body=...)`

Same credential shapes as discovery, plus a required `targets` array of 1-50 bucket or container names. Returns `201`
with the stored integration. Connecting checks each target's write access without writing anything. Temporary S3
credentials (`ASIA` access keys) are rejected. Google Cloud Storage credentials also take an optional
`hmac_access_key` and `hmac_secret` from an HMAC key of the same service account, which signs training image links
faster ([recommended above 100,000 images](../integrations/google-cloud-storage.md#create-a-service-account)); connecting
checks that the key can read each bucket's first object.

### Browse Objects

```http
GET /v1/integrations/buckets/{id}/objects
```

**Python SDK:** `client.storage_integrations.objects(id, target=...)`

**Query Parameters:**

| Parameter | Type   | Required | Description                                  |
| --------- | ------ | -------- | -------------------------------------------- |
| `target`  | string | Yes      | Bucket or container name                     |
| `prefix`  | string | No       | Folder prefix (max 1024 chars)               |
| `cursor`  | string | No       | Provider pagination cursor from a prior page |

Returns `entries` (each `kind` is `folder` or `file`) and an optional `cursor` for the next page.

### Set AI Features

```http
PATCH /v1/integrations/buckets/{id}
```

**Python SDK:** `client.storage_integrations.update(id, processing=False)`

Turns [AI features](../integrations/index.md#ai-features) on (`{"processing": true}`) or off for every target of the
integration and returns the updated integration. Turning them off stops new work. Requires workspace admin access.

### Disconnect Storage

```http
DELETE /v1/integrations/buckets/{id}
```

**Python SDK:** `client.storage_integrations.delete(id)`

Removes the saved credentials without deleting provider data. Connected datasets remain visible, but their files stay
unavailable until the same storage account is reconnected. Requires workspace admin access.

---

## Dataset Import API

Import datasets from third-party services. See the [Roboflow](../integrations/roboflow.md), [Label Studio](../integrations/label-studio.md), and [CVAT](../integrations/cvat.md) integrations.

### Preview a Roboflow Import

```http
POST /v1/integrations/roboflow/preview
```

**Python SDK:** `client.datasets.preview_roboflow(api_key=...)`

Resolves a Roboflow API key into an import plan: workspace details, `newDatasets` that would be imported, `importedDatasets` whose latest version is already imported, counts of
already-imported (`skippedCount`), version-less, unsupported, and unresolved projects, `bytesTotal`, and your `storage`
headroom. New datasets include their export `sizeBytes`; already-imported datasets include it when the export can still be sized. `apiKey` is optional: without it the workspace's saved Roboflow key is used, and without either the request returns `400`. A key the workspace owner sends is saved for the workspace once it resolves a Roboflow workspace.

```json
{
    "apiKey": "ROBOFLOW_API_KEY"
}
```

### Import from Roboflow

```http
POST /v1/integrations/roboflow/import
```

**Python SDK:** `client.datasets.import_roboflow(api_key=..., items=...)`

Queues ingest jobs for up to 500 selected Roboflow project versions, using the items returned by the preview. `apiKey` is optional and falls back to the saved key like the preview, but is never saved.

```json
{
    "apiKey": "ROBOFLOW_API_KEY",
    "items": [
        {
            "workspace": "my-workspace",
            "projectId": "warehouse-safety",
            "projectName": "Warehouse Safety",
            "projectType": "object-detection",
            "latestVersion": 4
        }
    ]
}
```

**Response (`201`):** `imported`, `failed`, and `skipped` arrays. Imports require storage headroom, and each dataset
must fit your plan's per-import size limit.

### Preview a Label Studio Import

```http
POST /v1/integrations/label-studio/preview
```

**Python SDK:** `client.datasets.preview_label_studio(api_key=...)`

Lists the projects in the connected hosted Label Studio account as an import plan: `newDatasets` and `importedDatasets`
(each with `projectId`, `projectName`, the forecast `task`, and `imageCount`), `unsupportedCount` for projects whose
labeling setup can't be imported, and your `storage`. `apiKey` is an optional Label Studio personal access token or
legacy token: without it the workspace's saved token is used, and without either the request returns `409`. Only the
workspace owner can send a token, which is saved for the workspace once it lists projects; anyone else who sends one
gets `403`.

```json
{
    "apiKey": "LABEL_STUDIO_ACCESS_TOKEN"
}
```

### Import from Label Studio

```http
POST /v1/integrations/label-studio/import
```

**Python SDK:** `client.datasets.import_label_studio(project_ids=...)`

Queues one dataset import for each of up to 500 Label Studio project IDs, using the workspace's saved token. The task
is read again from each project's labeling config, so it can't be chosen in the request.

```json
{
    "projectIds": [101, 102]
}
```

**Response (`201`):** `imported`, `failed`, and `skipped` arrays. Imports require storage headroom; each project gets
an equal share of it, capped by your plan's per-import size limit.

### Preview a CVAT Import

```http
POST /v1/integrations/cvat/preview
```

**Python SDK:** `client.datasets.preview_cvat(api_key=...)`

Lists the projects and standalone tasks in the connected CVAT Online account as an import plan: `newDatasets` and
`importedDatasets` (each with `projectId`, `projectName`, the forecast `task`, and `imageCount`), `unsupportedCount` for
projects and tasks whose labels can't be imported, and your `storage`. Each `projectId` is `project:<id>` or
`task:<id>`, because CVAT numbers projects and tasks separately. `apiKey` is an optional CVAT access token: without it
the workspace's saved token is used, and without either the request returns `409`. Only the workspace owner can send a
token, which is saved for the workspace once it lists projects; anyone else who sends one gets `403`.

```json
{
    "apiKey": "CVAT_ACCESS_TOKEN"
}
```

### Import from CVAT

```http
POST /v1/integrations/cvat/import
```

**Python SDK:** `client.datasets.import_cvat(project_ids=...)`

Queues one dataset import for each of up to 500 CVAT projects or standalone tasks, using the workspace's saved token.
The task is read again from each one's labels, so it can't be chosen in the request.

```json
{
    "projectIds": ["project:12", "task:5"]
}
```

**Response (`201`):** `imported`, `failed`, and `skipped` arrays. Imports require storage headroom; each project or task
gets an equal share of it, capped by your plan's per-import size limit.

---

## Account API

Inspect your Platform account, keys, storage, and public profiles. See [Settings documentation](../account/settings.md).

### Account Summary

```http
GET /v1/account/summary
```

**Python SDK:** `client.account.summary()`

Returns the plan, credit balance, and resource counts for the workspace that issued the key.

```json
{
    "username": "acme-vision",
    "name": "Acme Vision",
    "accountType": "team",
    "plan": "pro",
    "creditsCents": 2500,
    "counts": { "projects": 4, "datasets": 7, "models": 21 },
    "teams": []
}
```

!!! note "Team List"

    For a personal account, `teams` lists the team workspaces you belong to, each with your `role` and a `deniedReason`
    when the workspace is currently inaccessible, such as after its plan lapses. Team workspaces return an empty list.

### List API Keys

```http
GET /v1/api-keys
```

**Python SDK:** `client.account.api_keys()`

Returns `keys` with `keyId`, `name`, `keyPrefix`, and `createdAt` for the key's workspace. API-key-authenticated
requests receive metadata only; full key values are shown to the workspace owner in
[Settings > API Keys](../account/api-keys.md) in the Platform UI, which is also where keys are created and revoked.

### Check Storage Usage

```http
GET /v1/storage
```

**Python SDK:** `client.account.storage()`

**Query Parameters:**

| Parameter | Type    | Description                                                  |
| --------- | ------- | ------------------------------------------------------------ |
| `details` | boolean | Include the ten largest storage consumers (default: `false`) |

**Response:**

```json
{
    "tier": "pro",
    "usage": {
        "storage": { "current": 1073741824, "limit": 536870912000, "percent": 0 },
        "datasets": { "current": 2, "limit": -1, "percent": 0 },
        "models": { "current": 4, "limit": 500, "percent": 1 }
    },
    "breakdown": {
        "byCategory": {
            "datasets": { "bytes": 536870912, "count": 2 },
            "models": { "bytes": 268435456, "count": 4 },
            "exports": { "bytes": 268435456, "count": 3 }
        },
        "topItems": [
            {
                "_id": "65f1c0a2b3d4e5f601234567",
                "name": "Warehouse",
                "slug": "warehouse",
                "sizeBytes": 536870912,
                "type": "dataset"
            }
        ]
    },
    "region": "us",
    "username": "acme-vision",
    "updatedAt": "2026-01-15T10:00:00Z"
}
```

`usage` reports counts for `projects`, `datasets`, `models`, `images`, `annotations`, and `deployments`, and bytes for
`storage`. A `limit` of `-1` means unlimited, and `percent` is a whole-number percentage of the limit.

### Get a Public User Profile

```http
GET /v1/users
```

**Python SDK:** `client.account.profile(username=...)`

**Query Parameters:**

| Parameter  | Type   | Required | Description         |
| ---------- | ------ | -------- | ------------------- |
| `username` | string | Yes      | Username to look up |

Returns the public `user` profile with `followerCount` and, for authenticated callers, `isFollowed`.

### Follow or Unfollow a User

```http
PATCH /v1/users
```

**Python SDK:** `client.account.follow(username=..., followed=...)`

```json
{
    "username": "target-user",
    "followed": true
}
```

**Response:** `followed` and the updated `followerCount`.

---

## Billing API

Check plan usage and your credit ledger. See [Billing documentation](../account/billing.md).

!!! note "Currency Units"

    Billing amounts are integers in US cents, where `100 = $1.00`.

### View Plan and Usage

```http
GET /v1/billing/usage-summary
```

**Python SDK:** `client.billing.usage_summary()`

Returns `plan` (ID, status, billing cycle, period end), `metrics` (storage limit and usage), `trainingCredit`,
`features`, `creditsCents`, and seat counts.

### View Transactions

```http
GET /v1/billing/transactions
```

**Python SDK:** `client.billing.transactions()`

**Query Parameters:**

| Parameter | Type   | Description                               |
| --------- | ------ | ----------------------------------------- |
| `from`    | string | Earliest transaction timestamp (ISO 8601) |
| `to`      | string | Latest transaction timestamp (ISO 8601)   |

Each transaction includes `id`, `type` (such as `purchase`, `training`, `monthly_grant`, or `refund`), `amountCents`,
`balanceAfter`, `createdAt`, an optional `receiptUrl`, and model context for training charges. Internal billing details are never returned.

---

## Explore API

Search public projects, datasets, and models shared by the community, or search images by what they show or by a photo.
See [Explore documentation](../explore.md).

### Search Public Content

```http
GET /v1/explore/search
```

**Python SDK:** `client.explore.search()`

**Query Parameters:**

| Parameter    | Type    | Description                                                                                                                                                                         |
| ------------ | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `q`          | string  | Search term (max 200 chars); for datasets and models, text matches first, then datasets whose images match (or models trained on them)                                              |
| `type`       | string  | `all` (default; projects and datasets), `projects`, `datasets`, `models`, or `images` (ignores `sort`)                                                                              |
| `sort`       | string  | `relevance` (default), `newest`, `oldest`, `stars`, `name-asc`, `name-desc`, `count-desc`, `count-asc`; `relevance` ranks dataset and model matches for `q`, otherwise newest first |
| `offset`     | int     | Results to skip (default: 0, max: 1,000); each list ends after its first 1,000 results                                                                                              |
| `limit`      | int     | Maximum results per resource type (default: 20, max: 100)                                                                                                                           |
| `task`       | string  | Comma-separated task filters: `detect`, `segment`, `semantic`, `depth`, `classify`, `pose`, `obb`, `ocr` (projects and models only)                                                 |
| `license`    | string  | Comma-separated license identifiers such as `CC-BY-4.0,MIT`; images match their dataset's license                                                                                   |
| `author`     | string  | Owner username filter; the owner and members of their workspace also get its private content                                                                                        |
| `visibility` | string  | `public` or `private`; private content needs `author` and access to that account, otherwise nothing is returned                                                                     |
| `starred`    | boolean | Return only content starred by the authenticated caller; requires an API key                                                                                                        |
| `minImages`  | int     | Return only datasets with at least this many images; with `type=images`, only images from such datasets                                                                             |
| `maxImages`  | int     | Return only datasets with at most this many images; with `type=images`, only images from such datasets                                                                              |

**Response:** `projects`, `datasets`, and `hasMore`. A dataset found by what its images show, rather than by its text
fields, has `matchedByImages: true`, and the matching images lead its `sampleImages`. `type=images` returns its matches
in `images` instead, best match first, each with its source `dataset` and a 0–1 similarity `score`. With `q`, it
searches public datasets, and the private ones that `author` gives you access to. Without `q`, it lists one image from
each of the newest datasets in the same scope, unranked with `score` `1`, honoring the filters.

`type=models` returns public models in `models`, one per training dataset (or per project without one) except official
`@ultralytics` models, which each keep their own entry; clones and models that haven't finished training are left out.
With `q`, matching official models come first, then models whose name or project matches, then models trained on the
public datasets whose images best match. Without `q`, it lists models trained on public datasets, newest first. It
honors `task` and `author`, and sorts by `relevance`, `newest`, or `oldest`; other sorts list the newest first. With
`author`, it lists each of that account's trained models instead of one per dataset, including models without a public
training dataset. The owner and members of the workspace also get its private models.

```bash
curl "https://api.ultralytics.com/v1/explore/search?type=datasets&task=detect&sort=stars&limit=20"
```

### Search by Image

```http
POST /v1/explore/search
```

**Python SDK:** `client.explore.search_by_image()` (`ultralytics-platform>=0.1.107`)

Send a photo as base64 `image` (at most 3 MiB, never stored) in a JSON body with `type` `images` (default), `datasets`,
or `models` and any of `sort`, `offset`, `limit`, `task`, `license`, `author`, `visibility`, `starred`, `minImages`, and
`maxImages` from [Search Public Content](#search-public-content). The response has the same shape, and a request that
sends `image` also returns a `vector`: send it in place of `image` for more pages, other filters, or another `type`, so
the photo is read only once. `type=images` returns scored images as a text search does; `type=datasets` returns public
datasets with matching images, best matches first under the default `sort=relevance` (other sorts order them as usual),
and those images lead each dataset's `sampleImages`; `type=models` returns public models trained on those datasets, best
first. With `author`, the owner and members of the workspace also get matches from its private content. Each request
that sends `image` also counts against a separate limit of 20 per minute per user (per IP address without an API key).
`400` means invalid parameters or a photo that cannot be read, and `503` that search is busy, so retry shortly.

---

## Python SDK

[`ultralytics-platform`](https://pypi.org/project/ultralytics-platform/) is a typed Python client generated from the
OpenAPI contract, with one method per endpoint (`client.datasets.list`, `client.models.predict`,
`client.exports.create`, ...). Every method accepts the path parameters positionally, other inputs as keyword arguments,
and optional per-request `timeout` and `extra_headers`.

```bash
pip install "ultralytics-platform>=0.1.45" # Python 3.11+
```

```python
from ultralytics_platform import Platform

with Platform() as client:  # reads ULTRALYTICS_API_KEY or the key saved by yolo login
    dataset = client.datasets.retrieve("acme-vision", "warehouse")
    images = client.datasets.images("acme-vision", "warehouse", limit=10)
    export = client.exports.create("acme-vision", "inspection", "v3", format="onnx")
```

`AsyncPlatform` exposes the same resource tree for `async`/`await` code, unsuccessful responses raise `APIError` with
`status_code`, `body`, and parsed `json`, and connection failures raise `APIConnectionError`. See the
[SDK repository](https://github.com/ultralytics/sdk) for the full README.

!!! note "httpx2 from 0.2.0"

    From `ultralytics-platform` 0.2.0, the SDK's only dependency is `httpx2` instead of `httpx`. A custom `http_client`
    must be an `httpx2.Client` (`httpx2.AsyncClient` for `AsyncPlatform`) and a `timeout` object an `httpx2.Timeout`;
    passing `httpx` objects raises `TypeError`. `ultralytics` 8.4.143 to 8.4.232 pass `httpx` objects, and pip pairs
    them with SDK 0.2.0 or later in a new environment, so `ul://` loading (and from 8.4.154, Platform training sync)
    fails with `No module named 'httpx'`, or with `TypeError` when `httpx` is installed. Upgrade to
    `ultralytics>=8.4.233`.

## Python Integration

For training and inference workflows, use the Ultralytics Python package, which handles authentication, uploads, and
real-time metric streaming automatically. On Python 3.11+, `pip install ultralytics` also installs the
`ultralytics-platform` SDK. When `model.train(project=...)` targets Platform, the training callbacks stream events
through the SDK's `client.training.metrics()` and request checkpoint upload URLs through
`client.models.upload_checkpoint()`, the `POST /v1/webhooks/training/metrics` and `POST /v1/webhooks/models/upload`
operations in the OpenAPI document, so there is nothing to call yourself.

### Installation & Setup

Platform integration requires **Python>=3.11** and **ultralytics>=8.4.233**, which requires
`ultralytics-platform>=0.2.0`:

```bash
pip install "ultralytics>=8.4.233"
```

Verify installation:

```bash
yolo checks
```

### Authentication

=== "CLI (Recommended)"

    ```bash
    yolo login YOUR_API_KEY
    ```

=== "Environment Variable"

    ```bash
    export ULTRALYTICS_API_KEY=YOUR_API_KEY
    ```

=== "In Code"

    ```python
    from ultralytics import settings

    settings.update({"api_key": "YOUR_API_KEY"})
    ```

### Using Platform Datasets

Reference datasets with `ul://` URIs:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Train on your Platform dataset
model.train(
    data="ul://your-username/datasets/your-dataset",
    epochs=100,
    imgsz=640,
)
```

**URI Format:**

| Pattern                            | Description    |
| ---------------------------------- | -------------- |
| `ul://username/datasets/slug`      | Dataset        |
| `ul://username/project/model-name` | Specific model |
| `ul://ultralytics/yolo26/yolo26n`  | Official model |

### Pushing to Platform

Send results to a Platform project:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# Results automatically sync to Platform
model.train(
    data="coco8.yaml",
    epochs=100,
    project="your-username/my-project",
    name="experiment-1",
)
```

**What syncs:**

- Training metrics (real-time)
- Final model weights
- Validation plots
- Console output
- System metrics
- Training arguments and host environment (hostname, OS, Python, hardware, git commit, command line)

### API Examples

**Load a model from Platform:**

```python
# Your own model
model = YOLO("ul://username/project/model-name")

# Official model
model = YOLO("ul://ultralytics/yolo26/yolo26n")
```

**Run inference:**

```python
results = model("image.jpg")

# Access results
for r in results:
    boxes = r.boxes  # Detection boxes
    masks = r.masks  # Segmentation masks
    probs = r.probs  # Classification probabilities
    keypoints = r.keypoints  # Pose keypoints
```

**Export model:**

```python
# Export to ONNX
model.export(format="onnx", imgsz=640, quantize=16)

# Export to TensorRT
model.export(format="engine", imgsz=640, quantize=16)

# Export to CoreML
model.export(format="coreml", imgsz=640)  # use imgsz=224 for classification
```

**Validation:**

```python
metrics = model.val(data="ul://username/datasets/my-dataset")

print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
```

---

## FAQ

### How do I address a dataset or model in the API?

Use the same owner and name segments that appear in the Platform URL. A model at
`https://platform.ultralytics.com/acme-vision/inspection/v3` is `GET /v1/models/acme-vision/inspection/v3`. Database
IDs are still returned in responses (as `id`), and a few routes take them directly — image routes take an `imageId`,
uploads take an `assetId`, and `POST /v1/training/start` takes a `modelId`.

### How do I paginate large results?

It depends on the collection. Most list endpoints accept `limit`:

```bash
curl -H "Authorization: Bearer YOUR_API_KEY" \
  "https://api.ultralytics.com/v1/datasets/acme-vision?limit=50"
```

Dataset images, clustering, and Explore search use `offset` with `limit` and report `hasMore`:

```bash
curl "https://api.ultralytics.com/v1/explore/search?type=datasets&offset=20&limit=20&sort=stars"
```

Very large image sets are best walked with the cursor returned as `nextCursor`:

```bash
curl -H "Authorization: Bearer YOUR_API_KEY" \
  "https://api.ultralytics.com/v1/datasets/acme-vision/warehouse/images?limit=1000&includeTotal=false&cursor=NEXT_CURSOR"
```

Trash uses `page`, and deployment logs use the opaque `pageToken` returned as `nextPageToken`.

### Can I use the API without an SDK?

Yes. Every operation on this page is a plain HTTPS request, and the complete contract is published as OpenAPI 3.2 at
[platform.ultralytics.com/openapi.json](https://platform.ultralytics.com/openapi.json), which you can feed to a client
generator in any language. The [`ultralytics-platform`](#python-sdk) package is exactly that: a typed client generated
from the contract, while the `ultralytics` package adds real-time metric streaming and automatic model uploads on top of
training and inference. Browser-session-only account flows, such as billing checkout and team management, remain in the
Platform UI.

### How do I handle rate limits?

Use the `Retry-After` header from the `429` response to wait the right amount of time:

```python
import time

import requests


def api_request_with_retry(url, headers, max_retries=3):
    for attempt in range(max_retries):
        response = requests.get(url, headers=headers)
        if response.status_code != 429:
            return response
        wait = int(response.headers.get("Retry-After", 2**attempt))
        time.sleep(wait)
    raise RuntimeError("Rate limit exceeded")
```

### Why did my request return 403 instead of 404?

`404` means the resource does not exist or is not visible to your key at all. `403` means the resource was found but the
action needs more access than your key has — editor access to modify a dataset, owner access to delete a deployment,
admin access to disconnect storage, or a higher plan or quota for exports and deployments.

### Which endpoints work without an API key?

Reading public datasets, projects, and models, including their images, signed image URLs, class statistics, embedding
status, clustering layout, models trained on a dataset, and export list; checking training progress on a public model;
downloading a public model's files; creating a mobile import link for a public model's export; running inference on a
public model; looking up a public user profile; listing deployments filtered to one public model; and searching Explore.
`GET /v1/training/gpu-availability` is fully public unless you request managed capacity. Everything else requires a
key, and supplying one on a public endpoint also reveals your private resources.
