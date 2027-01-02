---
plans: [free, pro, enterprise]
title: Ultralytics API Keys and yolo login
comments: true
description: Create Ultralytics Platform API keys, save one with yolo login, or set ULTRALYTICS_API_KEY on Linux, macOS, or Windows for remote training, ul:// datasets, and the REST API.
keywords: Ultralytics Platform, API keys, ULTRALYTICS_API_KEY, yolo login, set environment variable Windows, PowerShell, authentication, remote training, security, access control
---

# API Keys

[Ultralytics Platform](https://platform.ultralytics.com) API keys enable secure programmatic access for remote training, inference, and automation. Create named keys with AES-256-GCM encryption for different use cases. An assistant running [`ul cloud`](../../integrations/agent-skills.md#connect-the-platform-cli) uses the CLI's API key. Assistants connected through the [MCP server](../mcp.md) use OAuth instead. Manage their access under [Settings > Integrations](settings.md#integrations-tab).

![Ultralytics Platform Settings API Keys Tab Key List](https://cdn.ul.run/i/platform-settings-api-keys-tab-key-list.avif)

!!! note "Owner-Only"

    Only workspace owners can create, view, or revoke a workspace's **Ultralytics API keys**, because these keys authenticate as the workspace owner. Other members cannot view that key list. They can see external provider connection status, but cannot view full provider keys or change those connections. API keys themselves
    cannot create or revoke other API keys. The one exception is [On Premise worker keys](#on-premise-worker-keys),
    which are revoked by disconnecting the host from the On Premise integration.

## Create API Key

Create a new API key:

1. Go to **Settings > API Keys**
2. Click **Add Key** and select **Ultralytics** as the provider
3. Enter a name for the key (e.g., "Training Server")
4. Click **Create Key**

![Ultralytics Platform Settings API Keys Tab Create API Key Dialog](https://cdn.ul.run/i/platform-settings-api-keys-tab-create-api-key-dialog.avif)

### Key Name

Give your key a descriptive name:

- `training-server` - For remote training machines
- `ci-pipeline` - For [CI/CD](https://www.ultralytics.com/glossary/continuous-integration-ci) integration
- `local-dev` - For local development

### Key Display

After creation, the key is displayed in a confirmation dialog:

![Ultralytics Platform Settings API Keys Tab API Key Created Copy Dialog](https://cdn.ul.run/i/platform-settings-api-keys-tab-api-key-created-copy-dialog.avif)

!!! tip "Copy Your Key"

    Copy your key after creation. You can also use the copy button in the key list anytime; the list displays only each key's prefix.

## Provider Keys for Agents and Annotation

[Agents](../agents.md), [class-prompted annotation](../data/annotation.md#class-prompted-smart-annotation) and [Generate Similar Images](../data/datasets.md#paid-image-generation-models) can use external providers. Annotation and image generation use the key saved in the dataset's workspace. Only workspace owners can add, replace or remove keys. Team members can see which providers are connected.

To connect a provider while annotating, select its model in the picker. For example, choose **Gemma 4 26B** under **Google**, enter a **Google Gemini** API key and click **Save Key**. You return to the same screen with Gemma selected.

You can also add a key in **Settings > API Keys**.

1. Click **Add Key**.
2. Select the provider matching your workflow's language model, or the annotation or image generation model you want to run.
3. Paste that provider's API key into **API Key**, then click **Save Key**. The dialog's **Get an API key** link opens the provider's key page.

An Ultralytics key does not authenticate external model providers. The provider account associated with the saved key determines your quota and any token charges. Use the key row's edit control to replace a provider key.

The tab also holds the keys for [Roboflow](../integrations/roboflow.md), [Label Studio](../integrations/label-studio.md), [CVAT](../integrations/cvat.md), and [Weights & Biases](../integrations/weights-biases.md) imports. When the workspace owner connects one of these imports with a key, Platform saves that key here, replacing any key saved before, and later imports in the workspace connect with it automatically. A Roboflow or W&B key that any other team member enters is used for that import only; Label Studio and CVAT imports always run with the workspace's saved token. Delete the key row to stop using a saved key.

![Ultralytics Platform Add API Key dialog with Google Gemini selected as the provider](https://cdn.ul.run/i/platform-settings-api-keys-tab-provider-key-dialog.avif)

## Key Format

API keys follow this format:

```text
ul_a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4
```

- **Prefix**: `ul_` identifies Ultralytics keys
- **Body**: 40 random hexadecimal characters
- **Total**: 43 characters

### Key Security

- Keys are stored with **AES-256-GCM encryption**, never in plaintext
- The first 11 characters (`ul_` plus 8 hex characters) act as a display prefix, so a key can be identified without exposing it

## Using API Keys

### Environment Variable

Set your key as an environment variable:

=== "Linux/macOS"

    ```bash
    export ULTRALYTICS_API_KEY="YOUR_API_KEY"
    ```

=== "Windows PowerShell"

    ```powershell
    $env:ULTRALYTICS_API_KEY = "YOUR_API_KEY"
    ```

=== "Windows Command Prompt"

    ```bat
    set ULTRALYTICS_API_KEY=YOUR_API_KEY
    ```

These lines set the key for the current terminal session only. To keep it across sessions, save it with [`yolo login`](#yolo-cli) instead.

### YOLO CLI

Validate and save the key using the YOLO CLI on Python>=3.11. The same command works on Linux, macOS, and Windows:

```bash
yolo login YOUR_API_KEY
```

Training and `ul://` dataset downloads then use the saved key whenever `ULTRALYTICS_API_KEY` is not set; the environment variable takes precedence. Remove the saved key with `yolo logout`.

### HTTP Headers

Include the key in API requests:

```bash
curl -H "Authorization: Bearer YOUR_API_KEY" \
  https://api.ultralytics.com/v1/...
```

Or pass it to the Python SDK (`pip install "ultralytics-platform>=0.1.45"`), which reads `ULTRALYTICS_API_KEY` or the key saved by `yolo login` when `api_key` is omitted:

```python
from ultralytics_platform import Platform

client = Platform(api_key="YOUR_API_KEY")
```

See the [REST API Reference](../api/index.md) for all available endpoints.

### Remote Training

Enable metric streaming with your key.

Install or update the Ultralytics package on Python>=3.11 before starting:

```bash
pip install -U ultralytics
```

With the key saved by `yolo login` or set as an [environment variable](#environment-variable), pass a Platform `project`:

```bash
yolo train model=yolo26n.pt data=coco.yaml project=username/project name=exp1
```

See [Cloud Training](../train/cloud-training.md#remote-training) for the complete remote training guide.

## Manage Keys

### View Keys

All keys are listed on the `Settings > API Keys` tab:

Each key row shows the key name, the key prefix, the creation date, a copy button for the full key, and a remove (trash)
button.

### Revoke Key

Revoke a key that's compromised or no longer needed:

1. Find the key in the API Keys section
2. Click the remove (trash) button
3. Click **Remove Key** to confirm

!!! warning "Revocation Is Permanent"

    The key record is deleted immediately, not disabled. Applications using the key lose access to Ultralytics, with two exceptions.

    **Predict API:** [`POST /v1/predict`](../api/index.md#run-an-annotation-model) can still accept a recently used key for up to an hour after you revoke it. While requests keep arriving, it normally stops accepting the key after about a minute; after a pause, the next request can still be accepted. Models that run on your own [provider key](#provider-keys-for-agents-and-annotation) check your API key on every request.

    **Deployments:** a [deployment bound to the key](../deploy/endpoints.md#authentication), including one created in the app, still accepts it on direct requests whenever it is running, also after a stop and restart. Its Monitoring tab and predictions through Platform, including in Agents, stop working. The **Remove API Key** dialog lists these deployments. To cut off access for good, delete them.

### Regenerate Key

If a key is compromised:

1. Create a new key with the same name
2. Update your applications, except where they call a deployment directly
3. Revoke the old key. The **Remove API Key** dialog lists the deployments bound to it: note their names before you click **Remove Key**
4. Replace each of those deployments without delay, as in step 3 of [Key Rotation](#key-rotation): it accepts the old key until it is stopped or deleted

## Workspace API Keys

API keys are scoped to the currently active workspace:

- **Personal workspace**: Keys authenticate as your personal account
- **Team workspace**: Keys authenticate as the team workspace owner, with full owner permissions in that workspace

When switching workspaces in the sidebar, the API Keys section shows keys for that workspace. Because a workspace key
carries owner permissions, only workspace owners can create, view, or revoke one. See [Teams](teams.md) for role
details.

### On Premise Worker Keys

Connecting an [On Premise](../integrations/on-premise.md) host mints a separate worker key. Worker keys are managed from
the On Premise integration rather than this tab, are never listed alongside your API keys, and are revoked by
disconnecting the host — which also cancels that host's queued and running jobs.

## Security Best Practices

### Do

- Store keys in environment variables
- Use separate keys for different environments
- Revoke unused keys promptly
- Rotate keys periodically
- Use descriptive names to identify key purposes

### Don't

- Commit keys to version control
- Share keys between applications
- Log keys in application output
- Embed keys in client-side code

### Key Rotation

Rotate keys periodically for security:

1. Create a new key with the same name
2. Update applications to use the new key, except where they call a deployment directly
3. Replace each deployment bound to the old key. To find them, click the remove (trash) button on the old key, note the deployments the dialog lists, and click **Cancel**. [Create each one again through the API](../api/index.md#create-deployment) with the new key, under a different deployment name and with the same `region`, `cpu`, and `memoryGi` (the size defaults to 1 vCPU and 2 GiB), and add any [background camera](../deploy/inference.md#background-camera) again. When it is ready, move its callers: direct requests need the new URL and key, and requests through the Platform API and [Agents](../agents.md) need the new deployment name. Then delete the old deployment. At your deployment limit, delete the old deployment first; its callers fail until you move them.
4. Verify applications work correctly
5. Revoke the old key

!!! tip "Rotation Schedule"

    Consider rotating keys every 90 days for sensitive applications.

## Troubleshooting

### Invalid Key Error

```text
Invalid API key. Create an API key at https://platform.ultralytics.com/settings?tab=api-keys and send it as Authorization: Bearer <api_key>
```

The API answers `401` with this message. It starts with `Invalid API key format` when a `ul_` value is malformed, such
as truncated, and with `Sign in or send an API key` when the request carries no `ul_` key.

Solutions:

1. Verify the key is copied correctly (including the `ul_` prefix)
2. Check that the key hasn't been revoked
3. Confirm the environment variable is set
4. Ensure you're using Python>=3.11 and `ultralytics>=8.4.233`

### Permission Denied

```text
Access denied
```

The API answers `403` with this message, or with `Requires editor role or higher` (or another role) when your team role
is too low. Reading a private resource you cannot access returns `404` instead, for example `Dataset not found`.

Solutions:

1. Verify you're the resource owner or have appropriate workspace access
2. Check the key belongs to the correct workspace
3. If you're managing keys in a team workspace, confirm you're a workspace owner — other roles get
   `Workspace owner access required`
4. Create a new key if needed

### Rate Limited

```text
Rate limit of 100/min exceeded, wait 12s
```

The message says how long to wait and, for a [category limit](../api/index.md#rate-limits), names that limit.

Solutions:

1. Reduce request frequency — see the [rate limit table](../api/index.md#rate-limits) for per-category limits
2. Implement exponential backoff using the `Retry-After` header
3. Use a [dedicated endpoint](../deploy/endpoints.md) when you need isolated inference capacity

## FAQ

### How many keys can I create?

There's no hard limit on API keys. Create as many as needed for different applications and environments.

### Do keys expire?

Keys don't expire automatically. They remain valid until revoked, so rotate them periodically for security.

### Can I see my key after creation?

Yes. The key list on `Settings > API Keys` shows each key's prefix, and its copy button copies the full key value anytime.

### Are keys region-specific?

Keys work across regions but access data in your account's region only.

### Can I share keys with team members?

No — a team workspace key authenticates as the workspace owner, so only owners can create or view one, and sharing it
hands over owner permissions. Have each member create a key in their own personal workspace instead, and ask an owner
to mint a dedicated workspace key for shared automation such as CI.

### Do keys work in every workspace I belong to?

Partly. Account-scoped endpoints, such as `/v1/account/summary`, `/v1/api-keys`, and `/v1/trash`, act on the workspace
that created the key. A personal key also reaches a team's datasets, projects, and models through paths or `owner`
fields that name the team, with your role in that team. Create a key in the team workspace for account-scoped calls and shared automation.
