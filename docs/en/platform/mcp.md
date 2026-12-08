---
plans: [free, pro, enterprise]
comments: true
title: Connect AI Assistants to Ultralytics with MCP
description: Connect Claude, ChatGPT, Codex, Cursor, VS Code, Gemini CLI, or any MCP app to your Ultralytics account and let it manage datasets, train, export, and deploy models through the Ultralytics MCP server.
keywords: Ultralytics, MCP, Model Context Protocol, connector, Claude, Claude Code, ChatGPT, Codex, Cursor, VS Code, Gemini CLI, OAuth, projects, models, datasets, training, deployment
---

# MCP Server

The Ultralytics MCP server connects an AI assistant such as Claude, ChatGPT, or Cursor to your Ultralytics account. The assistant can do what the [REST API](api/index.md) does, with the permissions you allow: inspect projects, models, and datasets, import and label data, train, export, and deploy models.

| Setting        | Value                                  |
| -------------- | -------------------------------------- |
| Server URL     | `https://platform.ultralytics.com/mcp` |
| Transport      | Streamable HTTP                        |
| Authentication | OAuth with your Ultralytics account    |
| Access         | The permissions you allow at sign-in   |

You sign in with your existing Ultralytics account: there is no API key to create or paste.

## Connect

Ultralytics is not yet listed in the Claude or ChatGPT directories, so you add it by its URL. When you connect, the app opens Ultralytics in your browser. Sign in if asked, check the account named on the consent screen, uncheck any [permission](#permissions) you do not want the app to have, and click **Allow**.

### Claude

Custom connectors work on every Claude plan; the Free plan allows one. Follow Anthropic's [custom connector guide](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) for the current steps:

1. On an individual plan, open **Customize > Connectors**, click **+ Add**, then **Add custom connector**. On a Team or Enterprise plan, an Owner adds it once in **Organization settings > Connectors** (**Add**, then **Custom > Web**), and each member clicks **Connect** on it in **Customize > Connectors**.
2. Enter `https://platform.ultralytics.com/mcp` and click **Continue**.
3. Keep the sign-in method **OAuth** with **Claude's OAuth client (CIMD)**, click **Add**, then connect it and sign in to Ultralytics.
4. In a conversation, turn Ultralytics on from the **+** button under **Connectors**.

The connector then works in Claude on the web, Claude Desktop, and the Claude mobile apps.

### Claude Code

```bash
claude mcp add --transport http ultralytics https://platform.ultralytics.com/mcp
```

Then run `/mcp` in a Claude Code session, select `ultralytics`, and sign in from its menu, or run `claude mcp login ultralytics` in your shell.

### ChatGPT

Custom MCP servers are added on ChatGPT on the web, on Pro, Business, and Enterprise/Edu plans. In a Business workspace only admins and owners can add one; in Enterprise/Edu, admins and owners can, as can members they authorize, and only admins and owners publish it for the workspace. Follow OpenAI's [custom MCP server guide](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt) for the current steps:

1. Go to **Plugins**, select the plus button, then **Add custom MCP server**.
2. Name it `Ultralytics`, enter `https://platform.ultralytics.com/mcp` under **Connection**, and choose OAuth authentication.
3. Review the risk warning, select **I understand and want to continue**, then **Create as a plugin**.
4. Install the plugin and sign in to Ultralytics, then start a new conversation, type `@`, and select Ultralytics.

### Codex

```bash
codex mcp add ultralytics --url https://platform.ultralytics.com/mcp
codex mcp login ultralytics
```

The ChatGPT desktop app, Codex CLI, and IDE extension share this configuration.

### Other Apps

Any app that supports remote MCP servers with OAuth can connect: add the server URL and sign in when the app opens your browser. The consent screen names the app, its publisher, and where access is sent. An app that registered itself shows **Unverified** as its publisher: nothing confirms its name, so allow it only if you started the connection yourself.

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

    Add the server to `.vscode/mcp.json`, then start it and sign in when prompted:

    ```json
    {
        "servers": {
            "ultralytics": { "type": "http", "url": "https://platform.ultralytics.com/mcp" }
        }
    }
    ```

=== "Gemini CLI"

    ```bash
    gemini mcp add --transport http ultralytics https://platform.ultralytics.com/mcp
    ```

## What the Assistant Can Do

The server has one tool for each operation of the [REST API](api/index.md), generated from the same OpenAPI document as the [API reference](https://platform.ultralytics.com/api/docs) and the [Python SDK](api/index.md#python-sdk), so a new API operation becomes a tool without a server update. Each tool is named after its SDK method: `projects_list` is `client.projects.list`. Arguments and results are the API's own, and the assistant picks the tools itself.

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

Example prompts:

- "Which of my Ultralytics models has the highest mAP50-95?"
- "Create a dataset from this Roboflow project and auto-annotate the unlabeled images."
- "How much would 100 epochs of YOLO26s on my newest dataset cost? If my credits cover it, start it."
- "Export my best model to ONNX and deploy it in the region closest to Frankfurt."

Tools that start long work, such as training, exports, imports, and deployments, return at once; the assistant checks progress with the matching read tool.

No tool takes a key, password, or other secret, so an assistant never needs one in the chat. Save a [Roboflow](integrations/roboflow.md), [Label Studio](integrations/label-studio.md), or [CVAT](integrations/cvat.md) key in **Settings > API Keys**, connect [cloud storage](integrations/index.md) in **Settings > Integrations**, and set an IP camera URL on the deployment's [Predict tab](deploy/inference.md#background-camera); the tools then work with what you saved. The two API operations that require storage credentials, connecting and discovering cloud storage, are not tools.

Each tool is marked for the app as read-only or not, and tools that change, replace, or delete existing data or spend credits, such as training, deployments, predictions, and ingesting data into an existing dataset, are also marked destructive. Apps that act on these marks can ask you to confirm before running such a tool.

## Permissions

The consent screen lists the permissions the app asks for, up to four. **View** is required; uncheck any other to withhold it. A connected app only sees the tools its permissions allow.

![Ultralytics Platform MCP Consent Screen Permissions](https://cdn.ul.run/i/7b20204139342433d986ad74167509a4.avif)<!-- screenshot -->

| Permission           | Allows                                                                                                                                                                                                                                                            |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **View**             | Everything the API reads: projects, models, training results, datasets, images, exports and download links, deployments, plan, credits, teams                                                                                                                     |
| **Create and edit**  | Upload and import data, label and organize images, copy and export models, run models on images, connect cloud storage, save agents                                                                                                                               |
| **Train and deploy** | Start and cancel cloud training, and create, change, run, and delete deployments                                                                                                                                                                                  |
| **Delete**           | Move projects, datasets, and models to trash, empty the trash, and permanently delete images, exports, agents, storage connections, and dataset classes with their annotations. Trashing a project or model also cancels its training and deletes its deployments |

The app acts as your account with those permissions: it reaches your own workspace, the [team workspaces](account/teams.md) you belong to with your role there, and public content. It gets what an [API key](account/api-keys.md) from your personal workspace gets, so it cannot read stored API key values, create or revoke keys, or transfer workspace ownership.

!!! warning "Paid actions"

    Cloud training, deployments, auto-annotation, and hosted inference are paid from the workspace's credits, and from its saved card if automatic top-up is on, as they are in Platform and through the API. Withhold both **Create and edit** and **Train and deploy** from an app that should not spend credits.

To change an app's permissions, disconnect it and connect again. [Settings > Integrations > AI assistants](https://platform.ultralytics.com/settings?tab=integrations&integration=ai-assistants) lists each connected app with the permissions it holds. Click **Disconnect** there and the app's next call is refused.

![Ultralytics Platform Settings Integrations AI Assistants Connected Apps](https://cdn.ul.run/i/218353c88d395ce97f67b5382742abfd.avif)<!-- screenshot -->

## Privacy

Tool results go to the app you connected, which handles them under its own terms. Ultralytics handles your account data as described in its [Privacy Policy](https://www.ultralytics.com/legal/privacy). Deleting your Ultralytics account also removes every app connection.

## Limits

- **Rate limits:** tool calls count against the same per-account [rate limits](api/index.md#rate-limits) as your API keys. When a limit is reached, the tool returns the API's error with the time to retry.
- **File uploads:** a tool call cannot carry a file. `inference_predict`, `models_predict`, and `deployments_predict` take a public image URL or a base64-encoded image as `source`; to upload local files, use Platform or the [REST API](api/index.md).
- **Browser-only apps:** an app that calls the server from a web page, with no backend of its own, cannot connect.

## Troubleshooting

| Problem                                    | Solution                                                                                                                                                                  |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The consent screen shows the wrong account | Click **Deny**, sign out at [platform.ultralytics.com](https://platform.ultralytics.com), sign in with the account you want, and connect again from the app               |
| "This request expired"                     | A connection request lasts 10 minutes, and the app itself may stop waiting sooner. Start again from the app and answer on the newest browser tab                          |
| The app cannot connect                     | Check the URL is exactly `https://platform.ultralytics.com/mcp` and that the app supports remote MCP servers with OAuth. In Claude, keep **Claude's OAuth client (CIMD)** |
| A private project or dataset is missing    | Ask "Which Ultralytics account am I connected as?" and check that account belongs to the workspace that owns it                                                           |
