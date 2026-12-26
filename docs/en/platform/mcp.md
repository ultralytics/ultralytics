---
plans: [free, pro, enterprise]
comments: true
title: Connect AI Assistants to Ultralytics with MCP
description: Connect Claude, ChatGPT, Codex, Antigravity, Cursor, VS Code, Kimi Code, DeepSeek Harness, Qwen Code, ZCode, or any MCP app to your Ultralytics account and let it manage datasets, train, export, and deploy models through the Ultralytics MCP server.
keywords: Ultralytics, MCP, Model Context Protocol, connector, Claude, Claude Code, ChatGPT, Codex, Antigravity, Cursor, VS Code, Kimi Code, DeepSeek Harness, Qwen Code, ZCode, OAuth, projects, models, datasets, training, deployment
---

# MCP Server

The Ultralytics Model Context Protocol (MCP) server connects an AI assistant such as Claude, ChatGPT, or Cursor to your Ultralytics account. With your permission, the assistant can inspect projects, models, and datasets, import and label data, train, export, and deploy models.

| Setting        | Value                                  |
| -------------- | -------------------------------------- |
| Server URL     | `https://platform.ultralytics.com/mcp` |
| Transport      | Streamable HTTP                        |
| Authentication | OAuth with your Ultralytics account    |
| Access         | The permissions you allow at sign-in   |

You sign in with your existing Ultralytics account: there is no API key to create or paste.

## Connect

The **Ultralytics** MCP server is listed in the Claude and ChatGPT directories next to **Ultralytics YOLO**, which adds [Agent Skills](../integrations/agent-skills.md) that guide an assistant through YOLO code and workflows ([how the two differ](../integrations/agent-skills.md#skills-and-the-mcp-server)). In other apps, add the server by its URL. When you connect, the app opens Ultralytics in your browser. Sign in to your Ultralytics account if asked, check the account named on the consent screen, uncheck any [permission](#permissions) you do not want the app to have, and click **Allow**.

### Claude

1. Open the [Ultralytics connector in Claude's directory](https://claude.ai/directory/ultralytics), or select **Customize**, then **Connectors**, and search for **Ultralytics**.
2. Click **Connect to Claude** or **Add**, whichever the page shows. On a Team or Enterprise plan, an Owner first adds it for the organization with **Connect for your team**, and each member then connects their own account.
3. Sign in to your Ultralytics account and click **Allow**.
4. In a conversation, enable the **Ultralytics** connector from the **+** button in the message box.

The connector then works in Claude on the web, Claude Desktop, and the Claude mobile apps, and in Claude Code when you sign in there with the same Claude account. For a worked example, see [how to build a parcel counter with Ultralytics in Claude](https://www.ultralytics.com/blog/ultralytics-mcp-in-claude).

### Claude Code

```bash
claude mcp add --transport http ultralytics https://platform.ultralytics.com/mcp
```

Then run `/mcp` in a Claude Code session, select the `ultralytics` server, and sign in to your Ultralytics account from its menu, or run `claude mcp login ultralytics` in your shell.

### ChatGPT

1. Open the [Ultralytics plugin](https://chatgpt.com/plugins/plugin_asdk_app_6b161c4bb8888191b55172570e3b5203) in the ChatGPT plugin directory, or search for **Ultralytics** under **Plugins**.
2. Install the plugin and sign in to your Ultralytics account.
3. Start a new conversation, type `@`, and select the **Ultralytics** plugin.

### Codex

```bash
codex mcp add ultralytics --url https://platform.ultralytics.com/mcp
codex mcp login ultralytics
```

The ChatGPT desktop app, Codex CLI, and IDE extension share this configuration.

### Antigravity

```bash
agy mcp add ultralytics https://platform.ultralytics.com/mcp
```

Then run `/mcp` in an `agy` session, select the `ultralytics` server, and choose **Authenticate** to sign in to your Ultralytics account. The Antigravity IDE reads the same global configuration file, `~/.gemini/config/mcp_config.json`.

### Other Apps

Any app that supports remote MCP servers with OAuth can connect: add the server URL and sign in to your Ultralytics account when the app opens your browser. The consent screen names the app, its publisher, and where access is sent. An app that registered itself shows **Unverified** as its publisher: nothing confirms its name, so allow it only if you started the connection yourself.

=== "Cursor"

    Add the server to `~/.cursor/mcp.json`, then sign in from **Settings > MCP**:

    ```json
    {
        "mcpServers": {
            "ultralytics": { "url": "https://platform.ultralytics.com/mcp" }
        }
    }
    ```

=== "VS Code"

    Add the server to `.vscode/mcp.json`, then start the server and sign in to your Ultralytics account when prompted:

    ```json
    {
        "servers": {
            "ultralytics": { "type": "http", "url": "https://platform.ultralytics.com/mcp" }
        }
    }
    ```

=== "Kimi Code"

    Add the server to `~/.kimi-code/mcp.json`, then run `/mcp-config login ultralytics` in a session to sign in:

    ```json
    {
        "mcpServers": {
            "ultralytics": { "url": "https://platform.ultralytics.com/mcp" }
        }
    }
    ```

=== "DeepSeek Harness"

    1. Open **Plugins** and turn on **Connectors** (`@deepseek-ai/dsh-client-ui-connectors`) under **Experimental plugins**.
    2. In **Connectors**, click **+**, then **Add MCP server**. Name it `ultralytics`, enter `https://platform.ultralytics.com/mcp` as the URL, and choose **OAuth**.
    3. Save the server, then click **Connect** and sign in.

=== "Qwen Code"

    ```bash
    qwen mcp add --transport http ultralytics https://platform.ultralytics.com/mcp
    ```

    Then run `/mcp` in a `qwen` session, select the `ultralytics` server, and choose **Authenticate** to sign in to your Ultralytics account.

=== "ZCode"

    1. Open **Settings > MCP Servers** and click **New**.
    2. Name it `ultralytics`, choose **HTTP** as the type, enter `https://platform.ultralytics.com/mcp` as the URL, and click **Save**. Leave **Headers** empty so ZCode signs in with OAuth.
    3. Click **Open authorization** on the server's row and sign in.

## Verify the Connection

Ask “Which Ultralytics account am I connected to, and how many datasets do I have?” The assistant can answer with `account_summary` using only **View**. Check the username before asking it to make changes. For a team project, include the project URL.

## What the Assistant Can Do

The server generates tools from the same OpenAPI document as the [API reference](https://platform.ultralytics.com/api/docs) and [Python SDK](api/index.md#python-sdk). Each tool takes its name from the SDK resource and method. For example, `projects_list` calls `client.projects.list`. The [REST API](api/index.md) documents the parameters and results. The assistant chooses among the tools your permissions allow. The server omits secret fields and excludes operations that require them.

| Area                | Example tools                                                    | Permission                        |
| ------------------- | ---------------------------------------------------------------- | --------------------------------- |
| Account and billing | `account_summary`, `billing_usage_summary`                       | View                              |
| Projects and models | `projects_list`, `projects_create`, `models_update`              | View, Create and edit             |
| Datasets and images | `datasets_list`, `datasets_create`, `datasets_ingest`            | View, Create and edit             |
| Auto-annotation     | `datasets_create_batch`, `images_predict`                        | Create and edit                   |
| Inference           | `inference_predict`, `models_predict`, `deployments_predict`     | Create and edit, Train and deploy |
| Training            | `training_estimate`, `training_start`, `models_delete_training`  | View, Train and deploy            |
| Export              | `exports_create`                                                 | Create and edit                   |
| Deployments         | `deployments_create`, `deployments_update`, `deployments_delete` | Train and deploy                  |
| Trash               | `lifecycle_restore`, `projects_delete`, `lifecycle_delete_trash` | Create and edit, Delete           |

Example prompts (for a complete project, see [how to build an empty-shelf detector with your AI assistant](https://www.ultralytics.com/blog/build-vision-ai-poc-with-ai-assistant)):

- "Which of my Ultralytics models has the highest mAP50-95?"
- "Create a dataset from my connected Amazon S3 bucket, add the classes car and person, and auto-annotate the unlabeled images."
- "How much would 100 epochs of YOLO26s on my newest dataset cost? If my credits cover it, start it."
- "Export my best model to ONNX and deploy it in the region closest to Frankfurt."

Tools that start long work, such as training, exports, imports, and deployments, return at once; the assistant checks progress with the matching read tool.

No tool takes a key, password, or other secret, so an assistant never needs one in the chat. Save a [Roboflow](integrations/roboflow.md), [Label Studio](integrations/label-studio.md), or [CVAT](integrations/cvat.md) key in **Settings > API Keys**, connect [cloud storage](integrations/index.md) in **Settings > Integrations**, and set an IP camera URL on the deployment's [Predict tab](deploy/inference.md#background-camera); the tools then work with what you saved.

Each tool is marked for the app as read-only or not, and tools that change, replace, or delete existing data or spend credits, such as training, deployments, predictions, and ingesting data into an existing dataset, are also marked destructive. Apps that act on these marks can ask you to confirm before running such a tool.

## Permissions

The consent screen lists the permissions the app asks for, up to four. **View** is required; uncheck any other to withhold it. A connected app only sees the tools its permissions allow.

![Ultralytics Platform MCP Consent Screen Permissions](https://cdn.ul.run/i/7b20204139342433d986ad74167509a4.avif)<!-- screenshot -->

| Permission           | Allows                                                                                                                                                                                                                                                            |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **View**             | Everything the API reads: projects, models, training results, datasets, images, exports and download links, deployments, plan, credits, teams                                                                                                                     |
| **Create and edit**  | Upload and import data, label and organize images, copy and export models, run models on images, save agents                                                                                                                                                      |
| **Train and deploy** | Start and cancel cloud training, and create, change, run, and delete deployments                                                                                                                                                                                  |
| **Delete**           | Move projects, datasets, and models to trash, empty the trash, and permanently delete images, exports, agents, storage connections, and dataset classes with their annotations. Trashing a project or model also cancels its training and deletes its deployments |

The app acts as your account with those permissions: it reaches your own workspace, the [team workspaces](account/teams.md) you belong to with your role there, and public content. It gets what an [API key](account/api-keys.md) from your personal workspace gets, so it cannot read stored API key values, create or revoke keys, or transfer workspace ownership.

!!! warning "Paid actions"

    Cloud training, deployments, auto-annotation, and hosted inference are paid from the workspace's credits, and from its saved card if automatic top-up is on, as they are in Platform and through the API. Withhold both **Create and edit** and **Train and deploy** from an app that should not spend credits.

To change an app's permissions, disconnect it and connect again. [Settings > Integrations > AI assistants](https://platform.ultralytics.com/settings?tab=integrations&integration=ai-assistants) lists each connected app with the permissions it holds. Click **Disconnect** there and the app's next call is refused.

![Ultralytics Platform Settings Integrations AI Assistants Connected Apps](https://cdn.ul.run/i/bc81d6c6b6240f08b5d0cc871c0354b9.avif)<!-- screenshot -->

## Privacy

Tool results go to the app you connected, which handles them under its own terms. Ultralytics handles your account data as described in its [Privacy Policy](https://www.ultralytics.com/legal/privacy). Deleting your Ultralytics account also removes every app connection.

## Limits

- **Rate limits:** tool calls count against the same per-account [rate limits](api/index.md#rate-limits) as your API keys. When a limit is reached, the tool returns the API's error with the time to retry.
- **File uploads:** a tool call cannot carry a file. `inference_predict`, `models_predict`, and `deployments_predict` take a public image URL or a base64-encoded image as `source`; to upload local files, use Platform or the [REST API](api/index.md).
- **Browser-only apps:** an app that calls the server from a web page, with no backend of its own, cannot connect.

## Troubleshooting

| Problem                                              | Solution                                                                                                                                                                  |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The consent screen shows the wrong account           | Click **Deny**, sign out at [platform.ultralytics.com](https://platform.ultralytics.com), sign in with the account you want, and connect again from the app               |
| "This request expired"                               | A connection request lasts 10 minutes, and the app itself may stop waiting sooner. Start again from the app and answer on the newest browser tab                          |
| The app cannot connect                               | Check the URL is exactly `https://platform.ultralytics.com/mcp` and that the app supports remote MCP servers with OAuth. In Claude, keep **Claude's OAuth client (CIMD)** |
| The assistant explains YOLO but has no account tools | Check that you connected the **Ultralytics** MCP server; **Ultralytics YOLO** provides [skills](../integrations/agent-skills.md#skills-and-the-mcp-server) only.          |
| I can view a run but cannot start training           | Check [permissions](#permissions) for **Train and deploy** and your [team role](account/teams.md#roles-and-permissions).                                                  |
| A private project or dataset is missing              | Ask "Which Ultralytics account am I connected as?" and check that account belongs to the workspace that owns it                                                           |
