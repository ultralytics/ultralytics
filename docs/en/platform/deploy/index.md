---
plans: [free, pro, enterprise]
title: "YOLO Inference and Deployment on Ultralytics Platform"
comments: true
description: "Compare model deployment options in Ultralytics Platform: browser testing, shared inference, dedicated endpoints in 42 regions, monitoring, and model export."
keywords: Ultralytics Platform, deployment, inference, endpoints, monitoring, YOLO, production, cloud deployment
---

# Deployment

Test predictions with [shared inference](inference.md) in [Ultralytics Platform](https://platform.ultralytics.com). For a service with its own compute, [create a dedicated endpoint](endpoints.md) and [monitor its usage](monitoring.md). Compare [other deployment options](../../guides/model-deployment-options.md) for local and edge devices.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/JjgQYPetX8w"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Get Started with Ultralytics Platform - Deploy
</p>

## Overview

The Deployment section helps you:

- **Test** models directly in the browser with the `Predict` tab
- **Deploy** to dedicated endpoints in 42 global regions
- **Monitor** request metrics, logs, health checks, and temporary predictions on every dedicated endpoint
- **Choose resources**: default endpoints scale to zero; custom sizes keep a warm instance with uptime billing

![Ultralytics Platform Deployments Tab World Map With Overview Cards](https://cdn.ul.run/i/platform-deployments-tab-world-map-with-overview-cards.avif)

## Deployment Options

The [Platform deployment walkthrough](https://www.ultralytics.com/blog/how-ultralytics-platform-simplifies-computer-vision-model-deployment) covers the steps from a trained model to an endpoint. Choose a deployment path based on where you need to run inference.

| Option                                        | Description                                              | Best For                |
| --------------------------------------------- | -------------------------------------------------------- | ----------------------- |
| **[Predict Tab](inference.md)**               | Image, webcam, examples; IP camera on own endpoints      | Development, validation |
| **Shared Inference**                          | Multi-tenant service across 3 data regions               | Light usage, testing    |
| **[Dedicated Endpoints](endpoints.md)**       | Single-tenant services across 42 regions                 | Production, low latency |
| **[Export](../train/models.md#export-model)** | Download weights in 26 formats for local or edge runtime | Offline, on-device      |

## Workflow

```mermaid
flowchart TD
    A([Test]) --> B[Configure]
    B --> C[Deploy]
    C --> D([Monitor])
```

| Stage         | Description                                                                       |
| ------------- | --------------------------------------------------------------------------------- |
| **Test**      | Validate model with the [`Predict` tab](inference.md)                             |
| **Configure** | Select a model, region, CPU, and memory; review pricing and the deployment name   |
| **Deploy**    | Create a dedicated endpoint from the [`Deploy` tab](endpoints.md)                 |
| **Monitor**   | Inspect endpoint metrics and temporary predictions in [Monitoring](monitoring.md) |

## Architecture

### Shared Inference

The shared inference service runs in 3 key regions. Requests to a model are routed to the service in that model's
[data region](../account/settings.md), so results stay inside the region where the model is stored:

```mermaid
flowchart TD
    A([User request]) --> B[Platform API]
    B --> C{Model data region?}
    C -->|US| D[Virginia]
    C -->|EU| E[Frankfurt]
    C -->|AP| F[Singapore]
```

{% include "macros/platform-data-regions.md" %}

### Dedicated Endpoints

Deploy to 42 regions worldwide on Ultralytics Cloud:

- **Americas**: 14 regions
- **Europe**: 13 regions
- **Asia-Pacific**: 12 regions
- **Middle East & Africa**: 3 regions

Each endpoint is a single-tenant service with:

- Configurable CPU and memory with pricing shown before deployment
- Scale-to-zero for default resources; a warm, uptime-billed instance for custom resources
- Unique endpoint URL with its own interactive API reference at `/docs`
- Its own API key binding, so only that key can call the endpoint
- Independent monitoring, logs, and health checks

## Deployments Tab

All your deployments are listed on the **Deployments** tab of your profile (`/{username}?tab=deployments`), next to
Datasets and Projects. The sidebar's **Deployments** section lists your deployments, each linking to its deployment
page, with a `+` button to create one and a link to the full tab. The tab shows:

- **World map** with deployed region pins; click a region to open the `New Deployment` dialog
- **Overview cards**: Active Deployments, HTTP Requests (24h), HTTP Error Rate (24h), HTTP P95 Latency (24h)
- **Deployments list** with search, sorting, and three view modes: cards, compact, and table; each deployment links to
  its own page with `Overview`, `Monitoring`, `Predict`, and `Logs` tabs
- **New Deployment** button to create endpoints from any completed model

![Ultralytics Platform Deployments Tab Overview Cards And Deployments List](https://cdn.ul.run/i/platform-deployments-tab-overview-cards-and-deployments-list.avif)

!!! info "Automatic Polling"

    The tab refreshes automatically, and faster while a deployment is changing state (`creating`, `deploying`, or `stopping`). See [Monitoring](monitoring.md) for details.

!!! warning "Lightweight, Temporary Monitoring"

    Every ready dedicated endpoint provides charts and example images held only in the serving instance's memory. Stopping, restarting, redeploying, resizing, or replacing the model can clear this data. Save examples to a dataset and wait for ingestion to finish to keep them. See [Monitoring](monitoring.md#monitoring-tab).

## Key Features

### Global Coverage

Deploy close to your users with 42 regions covering:

- North America, South America
- Europe, Middle East, Africa
- Asia Pacific, Oceania

### Scaling Behavior

Endpoints currently behave as follows:

- **Default resources**: idle endpoints scale down to zero and cold-start on the next request
- **Custom resources**: one instance stays warm and accrues uptime charges until stopped
- **Single active instance**: each endpoint currently serves from one instance on all plans
- **Load shedding**: requests receive `429` responses when the endpoint is temporarily at capacity — see [Direct Endpoint Requests](endpoints.md#direct-endpoint-requests)
- **Request timeout**: direct endpoint requests have a maximum duration of 1 hour; see [Inference](inference.md) for supported inputs

### Regional Deployment

Use the measured region latency to place an endpoint near its callers. Actual [inference latency](https://www.ultralytics.com/glossary/inference-latency) depends on the model,
input size, endpoint state, and network path.

### Health Checks

Each running deployment includes an automatic health check with:

- Live status indicator (healthy/unhealthy)
- Response latency display
- Auto-retry when unhealthy, stopping once healthy
- Manual re-ping button

## Quick Start

Create a deployment:

1. Train or upload a model to a project
2. Go to the model's **Deploy** tab
3. Click **Deploy** for a region in the latency table
4. Review CPU, memory, pricing, and name in the deployment dialog
5. Click **Create Deployment** and wait for the deployment status to become **Ready**

!!! example "Quick Deploy"

    ```text
    Model → Deploy tab → Deploy in a region → Review configuration → Create Deployment
    ```

    The deployment name is generated from the model name and region city and can be edited before deployment. Once deployed, use the endpoint URL with your API key to send inference requests from any application.

## Quick Links

- [**Inference**](inference.md): Test models in browser
- [**Endpoints**](endpoints.md): Deploy dedicated endpoints
- [**Monitoring**](monitoring.md): Track deployment performance

## FAQ

### What's the difference between shared and dedicated inference?

| Feature         | Shared                       | Dedicated                                   |
| --------------- | ---------------------------- | ------------------------------------------- |
| **Service**     | Shared across Platform users | Dedicated to one deployment                 |
| **Scale**       | Managed by Platform          | Default: scales to zero; custom: stays warm |
| **Regions**     | 3 data regions               | Choose from 42 deployment regions           |
| **URL**         | Platform model API           | Generated deployment endpoint URL           |
| **Testing**     | Model `Predict` tab          | Deployment page `Predict` tab or API        |
| **Rate limits** | 300 requests/minute          | No Platform rate limit on direct calls      |
| **Auth**        | Any workspace API key        | Only the API key bound to the deployment    |

### How do I let someone else test my model?

Share the model page, not a deployment. When the model's project is [public](../train/projects.md#visibility-settings),
anyone with the link can run the model from its `Predict` tab in their browser, without an account or API key: open the
`Predict` tab, then click **Share** > **Copy link**. Anonymous predictions are [rate limited](inference.md#rate-limits)
per IP address. Deployment pages are visible only to your workspace, and a dedicated endpoint accepts only its bound API
key.

### How long does deployment take?

The deployment remains in a creating or deploying state while its service starts. It becomes usable when the status
changes to **Ready**; timing varies by model and region, and typically takes a few minutes.

### Can I deploy multiple models?

Yes, each model can have multiple endpoints in different regions. Deployment counts are limited by plan: Free `3`, Pro
`10`, Enterprise `unlimited`. The quota is charged to the workspace that owns the model, and an endpoint serves exactly
one model at a time — use [model replacement](endpoints.md#replace-a-model) to swap it without changing the URL.

### What happens when an endpoint is idle?

Default-resource endpoints scale to zero when idle:

- Endpoint scales down after inactivity
- First request triggers cold start
- Subsequent requests are fast

First requests after an idle period trigger a cold start. Opening the deployment page runs a health check that warms
the endpoint, so a test prediction right after it responds quickly.

Custom-resource endpoints stay warm and are charged for uptime, including idle time. Stop an endpoint to stop its uptime charge.

### Do I need an Enterprise License to serve YOLO from a dedicated Ultralytics Platform endpoint?

If your dedicated endpoint serves an Ultralytics YOLO model for a closed-source product or a private internal tool, you need an Ultralytics Enterprise License. This applies unless you hold rights to use Ultralytics YOLO under a separate agreement with Ultralytics or one of its authorized licensees. The [Ultralytics Platform Enterprise plan](../account/billing.md#enterprise) includes that license, while the Free and Pro plans use AGPL-3.0. You can also [request an Enterprise License](https://www.ultralytics.com/license#license-form) directly.
