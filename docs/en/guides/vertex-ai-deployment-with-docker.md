---
title: YOLO26 on Vertex AI with Docker & FastAPI
comments: true
description: Deploy pretrained Ultralytics YOLO26 models on Google Cloud Vertex AI with a Docker container and a FastAPI server, keeping full control over inference logic.
keywords: YOLO26, Vertex AI, Docker, FastAPI, deployment, container, GCP, Artifact Registry, Ultralytics, cloud deployment
---

# Deploy a pretrained YOLO model with Ultralytics on Vertex AI for inference

This guide shows you how to [containerize](https://www.ultralytics.com/glossary/containerization) a [pretrained YOLO26 model](https://platform.ultralytics.com/ultralytics/yolo26) with Ultralytics, build a FastAPI inference server for it, and deploy the model and its inference server on Google Cloud Vertex AI. The example implementation covers the [object detection](https://www.ultralytics.com/glossary/object-detection) use case for YOLO26, but the same principles apply to [other YOLO tasks](../tasks/index.md).

Before we start, you will need to create a Google Cloud Platform (GCP) project. You get $300 in GCP credits to use for free as a new user, and this amount is enough to test a running setup that you can later extend for any other YOLO26 use case, including training, or batch and streaming inference.

## What you will learn

1. Create an inference backend for an Ultralytics YOLO26 model using FastAPI.
2. Create a GCP Artifact Registry repository to store your Docker image.
3. Build and push the Docker image with the model to Artifact Registry.
4. Import your model in Vertex AI.
5. Create a Vertex AI endpoint and deploy the model.

!!! tip "Why deploy a containerized model?"

    - **Full model control with Ultralytics**: You can use custom inference logic with complete control over preprocessing, postprocessing, and response formatting.
    - **Vertex AI handles the rest**: It auto-scales, yet gives flexibility in configuring compute resources, memory, and GPU configurations.
    - **Native GCP integrations and security**: Built-in integration with Cloud Storage, BigQuery, Cloud Functions, VPC controls, IAM policies, and audit logs.

## Prerequisites

1. Install [Docker](https://docs.docker.com/engine/install/) on your machine.
2. Install the [Google Cloud SDK](https://docs.cloud.google.com/sdk/docs/install-sdk) and [authenticate for using the gcloud CLI](https://docs.cloud.google.com/sdk/docs/authenticate).
3. It is highly recommended that you go through the [Docker Quickstart Guide for Ultralytics](docker-quickstart.md), because you will need to extend one of the official Ultralytics Docker images while following this guide.

## 1. Create an inference backend with FastAPI

First, you need to create a FastAPI application that will serve the YOLO26 model inference requests. This application will handle the model loading, image preprocessing, and inference (prediction) logic.

### Vertex AI Compliance Fundamentals

Vertex AI expects your container to implement two specific endpoints:

1. **Health** endpoint (`/health`): Must return HTTP status `200 OK` when the service is ready.
2. **Predict** endpoint (`/predict`): Accepts structured prediction requests with **base64-encoded** images and optional parameters. [Payload size limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/choose-endpoint-type) apply depending on the endpoint type.

    Request payloads for the `/predict` endpoint should follow this JSON structure:

    ```json
    {
        "instances": [{ "image": "base64_encoded_image" }],
        "parameters": { "confidence": 0.5 }
    }
    ```

### Project folder structure

The bulk of our build will be happening inside the Docker container, and Ultralytics will also load a pretrained YOLO26 model, so you can keep the local folder structure simple:

```txt
YOUR_PROJECT/
├── src/
│   ├── __init__.py
│   ├── app.py              # Core YOLO26 inference logic
│   └── main.py             # FastAPI inference server
├── tests/
├── .env                    # Environment variables for local development
├── Dockerfile              # Container configuration
├── LICENSE                 # AGPL-3.0 License
└── pyproject.toml          # Python dependencies and project config
```

!!! note "Important license note"

    Ultralytics YOLO26 models and framework are licensed under AGPL-3.0, which has important compliance requirements. Make sure to read the Ultralytics docs on [how to comply with the license terms](../help/contributing.md#how-to-comply-with-agpl-30).

### Create pyproject.toml with dependencies

To conveniently manage your project, create a `pyproject.toml` file with the following dependencies:

```toml
[project]
name = "YOUR_PROJECT_NAME"
version = "0.0.1"
description = "YOUR_PROJECT_DESCRIPTION"
requires-python = ">=3.10"
dependencies = [
   "ultralytics>=8.4.0",
   "fastapi[all]>=0.89.1",
   "uvicorn[standard]>=0.20.0",
   "pillow>=9.0.0",
   "loguru",
]

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"
```

- `uvicorn` will be used to run the FastAPI server.
- `loguru` will be used for logging in the FastAPI server.
- `pillow` will be used for image processing, but you are not limited to PIL images only — Ultralytics supports [many other formats](../modes/predict.md#inference-sources).

### Create inference logic with Ultralytics YOLO26

Create `src/app.py`. Load [YOLO26 Nano](../models/yolo26.md) once and use the [Ultralytics Python API](../usage/python.md) to return one prediction per image. Keep the model call [thread-safe](yolo-thread-safe-inference.md) because FastAPI can run several requests at once.

```python
# src/app.py
import base64
import io

from PIL import Image

from ultralytics import YOLO
from ultralytics.utils import ThreadingLocked

model = YOLO("yolo26n.pt")


@ThreadingLocked()
def run_inference(image: Image.Image, confidence: float, annotate: bool) -> dict:
    """Return detections and an optional annotated JPEG for one image."""
    result = model(image, conf=confidence, verbose=False)[0]

    # Convert the detector's pixel coordinates to the response format
    detections = [
        {
            "class": result.names[int(cls)],
            "confidence": score,
            "bbox": {"xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2},
        }
        for x1, y1, x2, y2, score, cls in result.boxes.data.tolist()
    ]
    prediction = {"detections": detections, "detection_count": len(detections)}

    # Draw the same detections without running the model again
    if annotate and detections:
        buffer = io.BytesIO()
        result.plot(pil=True).save(buffer, format="JPEG", quality=85)
        prediction["annotated_image"] = base64.b64encode(buffer.getvalue()).decode("ascii")
    return prediction
```

### Create HTTP inference server with FastAPI

Create `src/main.py`. Importing `app.py` loads the weights before the server starts accepting requests, so the health check only succeeds once the model has loaded. Vertex AI sets the port and endpoint paths through environment variables. The defaults below let you test locally.

```python
# src/main.py
from __future__ import annotations

import base64
import io
import os
import sys

import uvicorn
from app import run_inference
from fastapi import FastAPI, HTTPException
from loguru import logger
from PIL import Image
from pydantic import BaseModel

app = FastAPI()
logger.remove()
logger.add(sys.stdout)


class PredictionRequest(BaseModel):
    instances: list
    parameters: dict | None = None


@app.get(os.getenv("AIP_HEALTH_ROUTE", "/health"))
def health_check():
    """Report readiness after the model has loaded."""
    return {"status": "healthy"}


@app.post(os.getenv("AIP_PREDICT_ROUTE", "/predict"))
def predict(request: PredictionRequest):
    """Return predictions in the same order as the input images."""
    params = request.parameters or {}
    confidence = params.get("confidence", 0.5)
    annotate = params.get("return_annotated_image", False)
    predictions = []
    for instance in request.instances:
        if not isinstance(instance, dict) or not isinstance(instance.get("image"), str):
            raise HTTPException(status_code=400, detail="Each instance needs a base64 image")

        # Decode each image before passing it to YOLO
        try:
            data = base64.b64decode(instance["image"], validate=True)
            image = Image.open(io.BytesIO(data)).convert("RGB")
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid image") from exc

        predictions.append(run_inference(image, confidence, annotate))

    logger.info("Processed {} images", len(predictions))
    return {"predictions": predictions}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("AIP_HTTP_PORT", "8080")))
```

Set `return_annotated_image` to `true` in `parameters` to include a JPEG with boxes when objects are detected. Base64 encoding increases the payload size by about 33%, so keep requests within the [limit for your endpoint type](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/choose-endpoint-type).

From the project directory, install the dependencies and start the server with [uv](https://docs.astral.sh/uv/).

```bash
uv run src/main.py
```

Save a test image as `tests/test_image.jpg`. In another terminal, run these commands from the same directory.

```bash
# Check that the model is ready
curl http://localhost:8080/health

# Stream the JSON body so large images fit within the shell argument limit
{
  printf '{"instances":[{"image":"'
  base64 < tests/test_image.jpg | tr -d '\n'
  printf '"}]}'
} | curl -H "Content-Type: application/json" --data-binary @- http://localhost:8080/predict
```

The health check returns `{"status":"healthy"}`. The prediction response contains a `predictions` array with the detections and count for each image. Stop the local server with **Ctrl+C** before running the container on the same port.

## 2. Extend the Ultralytics Docker image with your application

Ultralytics provides several Docker images that you can use as a base for your application image. They include Ultralytics and the necessary CUDA libraries, so you only need to add your application on top.

To use the full capabilities of Ultralytics YOLO models, you should select the CUDA-optimized image for GPU inference. However, if CPU inference is enough for your task, you can save computing resources by selecting the CPU-only image as well:

- [Dockerfile](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile): CUDA-optimized image for YOLO26 single/multi-GPU training and inference.
- [Dockerfile-cpu](https://github.com/ultralytics/ultralytics/blob/main/docker/Dockerfile-cpu): CPU-only image for YOLO26 inference.

### Create a Docker image for your application

Create a `Dockerfile` in the root of your project with the following content:

```dockerfile
# Extends official Ultralytics Docker image for YOLO26
FROM ultralytics/ultralytics:latest

ENV PYTHONUNBUFFERED=1

WORKDIR /app
COPY src/ ./src/
COPY pyproject.toml ./

# Install the same dependencies as the local server
RUN uv pip install --system .

# Port for Vertex AI
EXPOSE 8080

# Start the inference server
ENTRYPOINT ["python", "src/main.py"]
```

In the example, the official Ultralytics Docker image `ultralytics:latest` is used as a base. It already contains all necessary dependencies. The server's entrypoint is the same as we used to test the FastAPI application locally.

### Build and test the Docker image

Now you can build the Docker image with the following command:

```bash
docker build --platform linux/amd64 -t IMAGE_NAME:IMAGE_VERSION .
```

Replace `IMAGE_NAME` and `IMAGE_VERSION` with your desired values, for example, `yolo26-fastapi:0.1`. Note that you must build the image for the `linux/amd64` architecture if you are deploying on Vertex AI. The `--platform` parameter needs to be explicitly set if you are building the image on an Apple Silicon Mac or any other non-x86 architecture.

Once the image build is completed, you can test the Docker image locally:

```bash
docker run --platform linux/amd64 -p 8080:8080 IMAGE_NAME:IMAGE_VERSION
```

Run the same [health and prediction requests](#create-http-inference-server-with-fastapi) against the container on port `8080`.

## 3. Upload the Docker image to GCP Artifact Registry

To import your containerized model in Vertex AI, you need to upload the Docker image to Google Cloud Artifact Registry. If you don't have an Artifact Registry repository yet, you will need to create one first.

### Create a repository in Google Cloud Artifact Registry

Open the [Artifact Registry page](https://console.cloud.google.com/artifacts) in the Google Cloud Console. If you are using the Artifact Registry for the first time, you may be prompted to enable the Artifact Registry API first.

<p align="center">
  <img width="70%" src="https://github.com/lussebullar/temp-image-storage/releases/download/docs/create-artifact-registry-repo.png" alt="Google Cloud Artifact Registry repository creation">
</p>

1. Select Create Repository.
2. Enter the name of your repository. Select the desired region and use default settings for other options, unless you need to change them specifically.

    !!! note

        Region selection may affect the availability of machines and certain compute limitations for non-Enterprise users. You can find more information in the Vertex AI official documentation: [Vertex AI quotas and limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/quotas).

3. Once the repository is created, save your PROJECT_ID, Location (Region), and Repository Name to your secrets vault or `.env` file. You will need them later to tag and push your Docker image to the Artifact Registry.

### Authenticate Docker to Artifact Registry

Authenticate your Docker client to the Artifact Registry repository you just created. Run the following command in your terminal:

```sh
gcloud auth configure-docker YOUR_REGION-docker.pkg.dev
```

### Tag and push your image to Artifact Registry

Tag and push the Docker image to Google Artifact Registry.

!!! note "Use unique tags for your images"

    It is recommended to use unique tags every time you update your image. Most GCP services, including Vertex AI, rely on the image tags for automated versioning and scaling, so it is a good practice to use semantic versioning or date-based tags.

Tag your image with the Artifact Registry repository URL. Replace the placeholders with the values you saved earlier.

```sh
docker tag IMAGE_NAME:IMAGE_VERSION YOUR_REGION-docker.pkg.dev/YOUR_PROJECT_ID/YOUR_REPOSITORY_NAME/IMAGE_NAME:IMAGE_VERSION
```

Push the tagged image to the Artifact Registry repository.

```sh
docker push YOUR_REGION-docker.pkg.dev/YOUR_PROJECT_ID/YOUR_REPOSITORY_NAME/IMAGE_NAME:IMAGE_VERSION
```

Wait for the process to complete. You should now see the image in your Artifact Registry repository.

For more specific instructions on how to work with images in Artifact Registry, see the Artifact Registry documentation: [Push and pull images](https://docs.cloud.google.com/artifact-registry/docs/docker/pushing-and-pulling).

## 4. Import your model in Vertex AI

Using the Docker image you've just pushed, you can now import the model in Vertex AI.

1. In the Google Cloud navigation menu, go to Vertex AI > Model Registry. Alternatively, search for "Vertex AI" in the search bar at the top of the Google Cloud Console.

    <p align="center">
      <img width="80%" src="https://github.com/lussebullar/temp-image-storage/releases/download/docs/vertex-ai-import.png" alt="Vertex AI Model Registry import interface">
    </p>

1. Click Import.
1. Select Import as a new model.
1. Select the region. You can choose the same region as your Artifact Registry repository, but your selection should be dictated by the availability of machine types and quotas in your region.
1. Select Import an existing model container.

    <p align="center">
      <img width="80%" src="https://github.com/lussebullar/temp-image-storage/releases/download/docs/import-model.png" alt="Vertex AI import model dialog">
    </p>

1. In the Container image field, browse the Artifact Registry repository you created earlier and select the image you just pushed.
1. Scroll down to the Environment variables section and enter the predict and health endpoints, and the port that you defined in your FastAPI application.

    <p align="center">
      <img width="60%" src="https://github.com/lussebullar/temp-image-storage/releases/download/docs/predict-health-port.png" alt="Vertex AI environment variables configuration">
    </p>

1. Click Import. Vertex AI will take several minutes to register the model and prepare it for deployment. You will receive an email notification once the import is complete.

## 5. Create a Vertex AI Endpoint and deploy your model

!!! note "Endpoints vs Models in Vertex AI"

    In Vertex AI terminology, **endpoints** refer to the **deployed** models, since they represent the HTTP endpoints where you send inference requests, whereas **models** are the trained ML artifacts stored in the Model Registry.

To deploy a model, you need to create an Endpoint in Vertex AI.

1.  In your Vertex AI navigation menu, go to Endpoints. Select the region you used when importing your model. Click Create.

    <p align="center">
      <img width="60%" src="https://github.com/lussebullar/temp-image-storage/releases/download/docs/endpoint-name.png" alt="Vertex AI create endpoint interface">
    </p>

1.  Enter the Endpoint name.
1.  For Access, Vertex AI recommends using [private Vertex AI endpoints](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/predictions/choose-endpoint-type). Apart from security benefits, you get a higher payload limit if you select a private endpoint; however, you will need to configure your VPC network and firewall rules to allow access to the endpoint.
1.  Click Continue.
1.  On the Model settings dialog, select the model you imported earlier. Now you can configure the machine type, memory, and GPU settings for your model. Allow ample memory if you expect high inference loads, so I/O bottlenecks don't limit YOLO26 performance.
1.  In Accelerator type, select the GPU type you want to use for inference. If you are not sure which GPU to select, you can start with NVIDIA T4, which is CUDA-supported.

    !!! note "Region and machine type quotas"

        Remember that certain regions have very limited compute quotas, so you may not be able to select certain machine types or GPUs in your region. If this is critical, change the region of your deployment to one with a bigger quota. Find more information in the Vertex AI official documentation: [Vertex AI quotas and limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/quotas).

1.  Once the machine type is selected, you can click Continue. At this point, you can choose to enable [model monitoring](https://www.ultralytics.com/glossary/model-monitoring) in Vertex AI, an extra service that will track your model's performance and provide insights into its behavior. This is optional and incurs additional costs, so select according to your needs. Click Create.

Vertex AI will take several minutes (up to 30 min in some regions) to deploy the model. You will receive an email notification once the deployment is complete.

## 6. Test your deployed model

Once the deployment is complete, Vertex AI will provide you with a sample API interface to test your model.

To test remote inference, you can use the provided cURL command or create another Python client library that will send requests to the deployed model. Remember that you need to encode your image to base64 before sending it to the `/predict` endpoint.

<p align="center">
  <img width="50%" src="https://cdn.ul.run/i/2d19033337090867ab19758d3ce5a973.avif" alt="Vertex AI endpoint testing with cURL">
</p>

!!! note "Expect a short delay on the first request"

    Similar to local testing, expect a short delay on the first request while the model initializes its predictor and warms up on the target hardware.

You have successfully deployed a pretrained YOLO26 model with Ultralytics on Google Cloud Vertex AI.

## FAQ

### Can I use Ultralytics YOLO models on Vertex AI without Docker?

Yes; however, you will first need to [export the model](../modes/export.md) to a format supported by Vertex AI's prebuilt serving containers, such as [TensorFlow SavedModel](../integrations/tf-savedmodel.md), or package the PyTorch model with a custom handler. Google Cloud provides a guide on running `.pt` models on Vertex with a complete overview of the conversion process: [Run PyTorch models on Vertex AI](https://cloud.google.com/blog/topics/developers-practitioners/pytorch-google-cloud-how-deploy-pytorch-models-vertex-ai).

Please note that the resulting setup will rely only on the Vertex AI standard serving layer and will not support the advanced Ultralytics framework features. Since Vertex AI fully supports containerized models and can scale them automatically according to your deployment configuration, it allows you to leverage the full capabilities of Ultralytics YOLO models without needing to convert them to a different format.

### Why is FastAPI a good choice for serving YOLO26 inference?

FastAPI provides high throughput for inference workloads. Async support allows handling multiple concurrent requests without blocking the main thread, which is important when serving computer vision models.

Automatic request/response validation with FastAPI reduces runtime errors in production inference services. This is particularly valuable for object detection APIs where input format consistency is critical.

FastAPI adds minimal computational overhead to your inference pipeline, leaving more resources available for model execution and image processing tasks.

FastAPI also supports SSE (Server-Sent Events), which is useful for streaming inference scenarios.

### Why do I have to select a region so many times?

Google Cloud Platform scopes each service to a region, so you select a region for every service you use. For the task of deploying a containerized model on Vertex AI, your most important region selection is the one for the Model Registry. It will determine the availability of machine types and quotas for your model deployment.

Additionally, if you extend the setup and store prediction data or results in Cloud Storage or BigQuery, you will need to use the same region as for Model Registry to minimize latency and ensure high throughput for data access.
