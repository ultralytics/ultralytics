---
plans: [free, pro, enterprise]
comments: true
description: Deploy Ultralytics YOLO models to dedicated, single-tenant endpoints in 42 global regions with configurable CPU and memory, scale-to-zero, and monitoring.
keywords: Ultralytics Platform, deployment, endpoints, YOLO, production, scaling, global regions
---

# Dedicated Endpoints

[Ultralytics Platform](https://platform.ultralytics.com) deploys YOLO models to [dedicated endpoints](https://www.ultralytics.com/blog/dedicated-inference-endpoints-vs-shared-inference-for-deployment) in 42 global regions. Each endpoint is a single-tenant service with a unique endpoint URL and independent monitoring. The default resource size scales to zero when idle; custom sizes keep a warm instance and are billed for uptime.

![Ultralytics Platform Model Deploy Tab With Region Map And Table](https://cdn.ul.run/i/10b367836b087d68241e529da20a1257.avif)<!-- screenshot -->

## Create Endpoint

### From the Deploy Tab

[Deploy a model](https://academy.ultralytics.com/courses/build-with-ultralytics-platform/deploy-a-model) from its `Deploy` tab:

1. Navigate to your model
2. Click the **Deploy** tab
3. Review the world map and the region table, which is sorted by measured latency from your location
4. Click **Deploy** in the region row you want to use
5. In the dialog, review the CPU, memory, pricing, and deployment name, then click **Create Deployment**

The suggested name combines the model name and region city (for example `yolo26n-iowa`) and can be edited before deployment. The model must have weights, or the tab shows an empty state instead of the region table. [OCR models](inference.md#ocr-models) have no `Deploy` tab.

### From the Deployments Tab

Create a deployment from the **Deployments** tab on your profile or from the sidebar:

1. Click **New Deployment** on the Deployments tab, or the `+` next to **Deployments** in the sidebar
2. Select a model from the model selector, which lists your completed models
3. Select a region from the mini map or the latency table
4. Choose CPU and memory, review the pricing, and edit the suggested deployment name if needed
5. Click **Create Deployment**

![Ultralytics Platform New Deployment Dialog With Model Selector And Region Map](https://cdn.ul.run/i/23e5ff097f801f0312437d3be3c6499e.avif)<!-- screenshot -->

### Deployment Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Creating: deploy
    Stopped --> Deploying: start
    Stopped --> [*]: delete
    Ready --> Stopping: stop
    Ready --> Deploying: replace or resize
    Deploying --> Stopped: start failed
    Stopping --> Stopped
    Creating --> Stopped: start failed
    Creating --> Deploying
    Deploying --> Ready
    Ready --> [*]: delete
```

Connect [Slack alerts](../integrations/slack.md) to receive a message when a deployment becomes ready or fails to start.

### Region Selection

Choose from 42 regions worldwide. The interactive region map and table show:

- **Region pins**: Color-coded by latency on a green-to-red gradient (faster regions are greener, slower regions are redder)
- **Deployed regions**: Highlighted with a "Deployed" badge in the table
- **Deploying regions**: Animated pulse indicator on the pin and the table row
- **Bidirectional highlighting**: Hover on the map highlights the table row, and vice versa

![Ultralytics Platform Deploy Tab Region Latency Table Sorted By Latency](https://cdn.ul.run/i/d7ec7f213efe99c8ea46653de6d3619b.avif)<!-- screenshot -->

The region table on the model `Deploy` tab includes:

| Column       | Description                                   |
| ------------ | --------------------------------------------- |
| **Location** | City and country with flag icon               |
| **Zone**     | Region identifier                             |
| **Latency**  | Measured ping time from your browser          |
| **Distance** | Distance from your approximate location in km |
| **Actions**  | Deploy button or "Deployed" status badge      |

The table is searchable by city, country, and zone, and is sorted by latency by default.

!!! note "New Deployment Dialog"

    The `New Deployment` dialog (from the Deployments tab or the sidebar) shows a simpler region table with only Location, Latency, and Select columns, listing the 20 fastest regions with a note about the remaining ones. Use the mini map to pick any other region.

!!! tip "How Latency Is Measured"

    Your browser measures latency to each of the 42 regions, and results are cached for 30 minutes and shared across the `Deploy` tab and the `New Deployment` dialog. Use the **Rescan** button on the model `Deploy` tab to re-measure from your current network. Distance is computed from the approximate location of your request, so it is a rough guide rather than a precise value.

## Available Regions

=== "Americas (14)"

    | Zone                    | Location               |
    | ----------------------- | ---------------------- |
    | us-central1             | Iowa, USA              |
    | us-east1                | South Carolina, USA    |
    | us-east4                | Northern Virginia, USA |
    | us-east5                | Columbus, USA          |
    | us-south1               | Dallas, USA            |
    | us-west1                | Oregon, USA            |
    | us-west2                | Los Angeles, USA       |
    | us-west3                | Salt Lake City, USA    |
    | us-west4                | Las Vegas, USA         |
    | northamerica-northeast1 | Montreal, Canada       |
    | northamerica-northeast2 | Toronto, Canada        |
    | northamerica-south1     | Queretaro, Mexico      |
    | southamerica-east1      | Sao Paulo, Brazil      |
    | southamerica-west1      | Santiago, Chile        |

=== "Europe (13)"

    | Zone              | Location               |
    | ----------------- | ---------------------- |
    | europe-west1      | St. Ghislain, Belgium  |
    | europe-west2      | London, UK             |
    | europe-west3      | Frankfurt, Germany     |
    | europe-west4      | Eemshaven, Netherlands |
    | europe-west6      | Zurich, Switzerland    |
    | europe-west8      | Milan, Italy           |
    | europe-west9      | Paris, France          |
    | europe-west10     | Berlin, Germany        |
    | europe-west12     | Turin, Italy           |
    | europe-north1     | Hamina, Finland        |
    | europe-north2     | Stockholm, Sweden      |
    | europe-central2   | Warsaw, Poland         |
    | europe-southwest1 | Madrid, Spain          |

=== "Asia-Pacific (12)"

    | Zone                 | Location               |
    | -------------------- | ---------------------- |
    | asia-east1           | Changhua, Taiwan       |
    | asia-east2           | Kowloon, Hong Kong     |
    | asia-northeast1      | Tokyo, Japan           |
    | asia-northeast2      | Osaka, Japan           |
    | asia-northeast3      | Seoul, South Korea     |
    | asia-south1          | Mumbai, India          |
    | asia-south2          | Delhi, India           |
    | asia-southeast1      | Jurong West, Singapore |
    | asia-southeast2      | Jakarta, Indonesia     |
    | asia-southeast3      | Bangkok, Thailand      |
    | australia-southeast1 | Sydney, Australia      |
    | australia-southeast2 | Melbourne, Australia   |

=== "Middle East & Africa (3)"

    | Zone          | Location                   |
    | ------------- | -------------------------- |
    | africa-south1 | Johannesburg, South Africa |
    | me-central1   | Doha, Qatar                |
    | me-west1      | Tel Aviv, Israel           |

## Endpoint Configuration

### New Deployment Dialog

The `New Deployment` dialog lets you select a model, region, resources, and deployment name:

| Field               | Description                                                       |
| ------------------- | ----------------------------------------------------------------- |
| **Model**           | Any completed model in the workspace, chosen with the selector    |
| **Region**          | Deployment region, chosen on the mini map or in the latency table |
| **CPU and Memory**  | Select the resource size and review its displayed pricing         |
| **Deployment Name** | Auto-generated once model and region are set, and editable        |

![Ultralytics Platform New Deployment Dialog Fixed Resource Defaults](https://cdn.ul.run/i/d54c42dd60d8d6b725a3b4368a489c44.avif)<!-- screenshot -->

Dedicated hosted endpoints run on CPU only (GPU inference is not selectable on hosted endpoints). Choose the CPU and memory size in the resources controls and review the displayed pricing before creating the deployment. CPU options are 1, 2, 4, 6, or 8 vCPU and memory options are 2 to 32 GiB; larger memory sizes need more vCPU (for example, 16 GiB requires at least 4 vCPU), and the dialog explains any invalid combination. The default size (1 vCPU, 2 GiB) is free and scales to zero when idle. Custom sizes keep one warm instance and are charged at the displayed regional hourly rate from readiness until you stop the endpoint, including idle time. Creating, starting, or resizing to a custom size requires available credits, and custom-size endpoints are stopped automatically when the workspace runs out of credits. [Agents](../agents.md#choose-where-to-run) reuses this dialog when you select **New deployment…**.

![Ultralytics Platform New Deployment Dialog Custom CPU Memory Pricing](https://cdn.ul.run/i/94fc9e76f51eb307d2ba62037131919b.avif)<!-- screenshot -->

!!! note "Auto-Generated Names"

    The deployment name combines the model name with the region city, for example `yolo26n-iowa`. Names must be unique within a workspace: when the name is already taken, the dialog shows an inline error and disables **Create Deployment** until you choose another name.

### Deploy Tab (Quick Deploy)

Deploying from the model's `Deploy` tab opens the same dialog with the model and region preselected. Review the resource size, pricing, and auto-generated name before creating the endpoint. The deployment appears in the list of the model's deployments below the region table while it is created.

## Manage Endpoints

### View Modes

The deployments list supports three view modes:

| Mode        | Description                                                   |
| ----------- | ------------------------------------------------------------- |
| **Cards**   | Cards with status, size, metrics, distance, and deployed date |
| **Compact** | Grid of smaller cards with key metrics                        |
| **Table**   | DataTable with sortable columns                               |

![Ultralytics Platform Deploy Tab Active Deployments Cards View](https://cdn.ul.run/i/5b23370f41305cd58052cb00f1841c40.avif)<!-- screenshot -->

!!! note "Compact and Table Views"

    Compact cards show the flag, name, city, status, and the three metrics. The table view is sortable on Name, Region, Status, CPU, Memory, HTTP Requests, HTTP Error Rate, HTTP P95 Latency, Distance, and Deployed. Every card and row links to the deployment page; lifecycle actions live on that page, and the trash icon next to a deployment in the sidebar deletes it.

### Deployment Page

Each deployment has its own page at `/{username}/deploy/{deployment}`, which shows:

- **Header**: Region flag, display name (click it to rename; the page URL and API path change to a slug of the new name, the endpoint URL does not), status badge, location, and CPU and memory size
- **Actions**: **Update configuration**, **Replace model**, and **Stop deployment** when **Ready**, **Start deployment** when **Stopped**, and a **More actions** (…) menu with **Information**, **Refresh**, and **Delete Deployment**
- **Metrics**: HTTP Requests, HTTP Error Rate, and HTTP P95 Latency over 24 hours with sparklines, plus a card linking to the deployed model
- **Tabs**: `Overview`, `Monitoring`, `Predict`, and `Logs`
- **Status message**: The failure reason, when a deployment failed

The `Overview` tab shows the location map, the **Endpoint** card with the copyable endpoint URL, an **API
documentation** link, and a health check, and a **Deployment Information** card with pricing, region, CPU, and memory.
The `Logs` tab shows recent log entries with severity filtering (All / Errors). The `Predict` tab provides an inline
predict panel for testing directly on the deployment; its **Code** view has ready-to-use code examples in Python,
JavaScript, and cURL filled in with the endpoint URL and, for workspace owners, the bound API key (see
[Monitoring](monitoring.md#code-examples)). The **Information** dialog lists the deployment's properties and lets you
edit custom metadata.

### Update CPU and Memory

1. Open the deployment page of a **Ready** endpoint.
2. Click **Update configuration**.
3. Choose **CPU** and **Memory**, and review the displayed hourly cost.
4. Click **Update Configuration**. The current configuration keeps serving until the new one is ready.

![Ultralytics Platform Deployment Update CPU Memory Configuration](https://cdn.ul.run/i/ae535e3dae4adb3d69c5750272926a40.avif)<!-- screenshot -->

Custom resources use uptime billing and keep an instance warm, which can also keep an IP camera running at no extra charge (see [Background Camera](inference.md#background-camera)). Returning to default resources restores scale-to-zero behavior and removes the background camera.

!!! warning "Temporary Monitoring Data"

    Monitoring charts and example images are lightweight, in-memory data. Stopping, restarting, redeploying, resizing, or replacing a model can clear them. Starting the endpoint again does not restore the history. Save useful examples to a dataset and wait for ingestion to finish before changing the endpoint. [Operational metrics and logs](monitoring.md) have separate history windows.

### Replace a Model

Replace the model behind a ready endpoint without changing its URL:

1. Open the deployment page
2. Click **Replace model**
3. Select another completed model from the same workspace
4. Optionally edit the deployment name
5. Click **Replace Model**

The current model continues serving while the replacement starts up. Once the replacement is ready, traffic moves to the new model. The deployment ID, URL, region, and API key remain unchanged; its display name changes only when you enter a new one. If replacement fails, the previous model and name remain active.

Replacement requires all of the following, and is rejected otherwise:

- The deployment is **Ready** and has no other lifecycle operation in flight
- The replacement model has weights and belongs to the same workspace as the deployment
- The replacement model is not the one already deployed

!!! note "One Model per Endpoint"

    Replacement removes the previous model from the deployment. Each endpoint serves one model; create another deployment when you need both models available at the same time.

### Deployment Statuses

| Status        | Description                             |
| ------------- | --------------------------------------- |
| **Creating**  | Deployment is being set up              |
| **Deploying** | Container is starting                   |
| **Ready**     | Endpoint is live and accepting requests |
| **Stopping**  | Endpoint is shutting down               |
| **Stopped**   | Paused or failed to start; click Start  |

On a **Ready** deployment, the page's badge reads **Starting** until the endpoint answers its first
[health check](monitoring.md#health-check), and **Not responding** if the check fails.

### Endpoint URL

Each endpoint has a unique URL, for example:

```text
https://predict-<deployment-id>-<hash>-<region>.a.run.app
```

![Ultralytics Platform Deployment Card Endpoint Url With Copy Button](https://cdn.ul.run/i/53f8cdbd30769b524ba234a1c7efd1f4.avif)<!-- screenshot -->

Click the copy button to copy the URL. Click **API documentation** to open the endpoint's own API reference. The endpoint
serves these paths:

| Path       | Method | Description                                                                |
| ---------- | ------ | -------------------------------------------------------------------------- |
| `/predict` | POST   | Run inference; requires the deployment API key                             |
| `/health`  | GET    | Liveness check reporting service status and the number of cached models    |
| `/`        | GET    | Status summary for the deployed service                                    |
| `/docs`    | GET    | Interactive API reference generated for this deployment, model, and region |

## Lifecycle Management

Control your endpoint state:

```mermaid
stateDiagram-v2
    Ready --> Stopped: stop
    Stopped --> Deploying: start
    Deploying --> Ready
    Ready --> [*]: delete
    Stopped --> [*]: delete
```

| Action     | Description                 |
| ---------- | --------------------------- |
| **Start**  | Resume a stopped endpoint   |
| **Stop**   | Pause the endpoint          |
| **Delete** | Permanently remove endpoint |

### Stop Endpoint

Stop an endpoint when you do not want it to accept requests:

1. Click **Stop deployment** on the deployment page
2. Endpoint status changes to "Stopping" then "Stopped"

Stopped endpoints:

- Don't accept requests, and report no live metrics or health status
- Stop accruing uptime charges
- Lose temporary monitoring statistics and example images when the serving instance shuts down
- Keep their URL, region, and bound API key, and can be restarted anytime
- Still count against your plan's deployment quota — delete an endpoint to free its slot

### Delete Endpoint

Permanently remove an endpoint:

1. Open **More actions** (…) on the deployment page and click **Delete Deployment**, or click the trash icon next to the deployment in the sidebar
2. Confirm with **Delete**

!!! warning "Permanent Action"

    Deletion is immediate and permanent — deployments do not go to [Trash](../account/trash.md). Deleting the endpoint removes its service and frees a slot in your deployment quota. You can always create a new endpoint, but it receives a new URL.

Deployments are also removed when their model or project is permanently deleted, or when a trashed model or project
reaches the end of its retention window.

## Using Endpoints

### Authentication

Each deployment is bound to a single API key from the workspace that owns the model. Include it in requests:

```http
Authorization: Bearer YOUR_API_KEY
```

The endpoint accepts only the key bound at creation, so **no other key opens it** — not even another active key in
the same workspace. To control which key gets bound, deploy via the API authenticated with a key created in that
workspace: that exact key is bound, and you already hold it. Deployments created any other way (the Platform UI, or an
API call authenticated with a team member's personal key) bind one of the owning workspace's active keys automatically —
ask a workspace owner for its value, since only owners can view key values (see [API Keys](../account/api-keys.md)). Team members without the bound key can still run inference
through the Platform predict proxy in the browser.

!!! warning "Deleting the Bound Key Does Not Lock the Endpoint"

    Deleting or deactivating the bound API key does **not** revoke direct access to the endpoint — anyone holding the key string can still call the endpoint URL. What does break is the Platform predict proxy and the Monitoring tab, which check the key live and report it as unavailable. To fully revoke access, delete the deployment; a stopped one accepts the key again once restarted. For a routine [key rotation](../account/api-keys.md#key-rotation), create the endpoint again through the API with the new key so it binds that key, before you revoke the old one. If the key is compromised, [revoke it first](../account/api-keys.md#regenerate-key).

### Direct Endpoint Requests

Send production requests directly to the URL shown on the deployment page. These requests do not pass through the
Platform API rate limiter, so the 300 requests/minute predict limit does not apply. The endpoint still has its own
capacity ceiling:

- A single instance serves each endpoint, processing a limited number of requests at once
- Requests that cannot be served promptly return `429` with a `Retry-After` header
- A single request may run for up to 1 hour, which allows video inference to complete
- Request bodies are limited to 32 MB; larger uploads are rejected with `413`
- Responses larger than 1 KB are gzip-compressed, and cross-origin browser requests are allowed

### Request Example

=== "Python"

    ```python
    import requests

    # Deployment endpoint
    url = "https://YOUR_DEPLOYMENT_URL.run.app/predict"

    # Headers with your deployment API key
    headers = {"Authorization": "Bearer YOUR_API_KEY"}

    # Inference parameters
    data = {"conf": 0.25, "iou": 0.5, "imgsz": 640}

    # Send image for inference
    with open("image.jpg", "rb") as f:
        response = requests.post(url, headers=headers, data=data, files={"file": f})

    print(response.json())
    ```

=== "JavaScript"

    ```javascript
    // Build form data with image and parameters
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("conf", "0.25");
    formData.append("iou", "0.5");
    formData.append("imgsz", "640");

    // Send image for inference
    const response = await fetch("https://YOUR_DEPLOYMENT_URL.run.app/predict", {
        method: "POST",
        headers: { Authorization: "Bearer YOUR_API_KEY" },
        body: formData,
    });

    const result = await response.json();
    console.log(result);
    ```

=== "cURL"

    ```bash
    curl -X POST \
      "https://YOUR_DEPLOYMENT_URL.run.app/predict" \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -F "file=@image.jpg" \
      -F "conf=0.25" \
      -F "iou=0.5" \
      -F "imgsz=640"
    ```

### Request Parameters

{% include "macros/platform-inference-parameters.md" %}

An endpoint keeps the inference runtime from its last rollout, so newer behavior such as the training-size `imgsz`
default, `vid_stride`, or a `data:` URL or larger base64 `source` above reaches it when a new revision rolls out, for example after you
[replace its model](#replace-a-model) or [change its CPU or memory](#update-cpu-and-memory). Pass `imgsz` explicitly
for a fixed input size.

See [Depth responses](inference.md#task-specific-responses) for how `bits` changes the returned depth map and how to
decode it.

!!! tip "Video Inference"

    Dedicated endpoints accept both images and videos via the `file` parameter.

    - **Image formats** (up to 32 MB per request): AVIF, BMP, DNG, HEIC, HEIF, JP2, JPEG, JPG, MPO, PNG, TIF, TIFF, WEBP
    - **Video formats** (up to 32 MB per request): ASF, AVI, GIF, M4V, MKV, MOV, MP4, MPEG, MPG, TS, WEBM, WMV

    Results are returned per processed video frame; depth models accept images only. You can also pass a public image URL or a base64-encoded image via the `source` parameter instead of `file`. Oversized uploads are rejected with `413`.

### Response Format

Same as [shared inference](inference.md#response) with task-specific fields.

## FAQ

### How many endpoints can I create?

Endpoint limits depend on plan:

- **Free**: Up to 3 deployments
- **Pro**: Up to 10 deployments
- **Enterprise**: Unlimited deployments

Each model can still be deployed to multiple regions within your plan quota. The quota is counted against the workspace
that owns the model, so team members deploying a shared model consume the owner's allowance. Reaching the limit returns
an error asking you to delete an existing deployment first.

### Can I change the region after deployment?

No, regions are fixed. To change regions:

1. Delete the existing endpoint
2. Create a new endpoint in the desired region

The new endpoint receives a new URL. To change only the model behind an endpoint, use
[model replacement](#replace-a-model), which keeps the URL.

### How do I handle multi-region deployment?

For global coverage:

1. Deploy to multiple regions
2. Use a load balancer or DNS routing
3. Route users to the nearest endpoint

### What's the cold start time?

Cold start time depends on the model and whether the endpoint has scaled to zero; starting from idle can take up to
about a minute, and Platform allows an idle endpoint extra time to start before reporting it unhealthy. Opening the
deployment page or re-running its health check warms an idle endpoint, so do either before a burst of traffic arrives.

### Can I use a custom domain?

No. Each deployment serves traffic on the generated endpoint URL shown on its deployment page, which stays stable for
the life of the deployment — including across model replacements.
