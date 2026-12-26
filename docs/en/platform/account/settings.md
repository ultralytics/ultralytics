---
plans: [free, pro, enterprise]
comments: true
description: Configure your Ultralytics Platform profile, plan, billing, usage, teams, integrations, and data settings with GDPR-compliant data export and deletion options.
keywords: Ultralytics Platform, settings, profile, preferences, usage, integrations, GDPR, data export, privacy
title: Account Settings
---

# Settings

[Ultralytics Platform](https://platform.ultralytics.com) settings let you configure your profile, social links, and workspace preferences, and manage your data with GDPR-compliant export and deletion options.

Settings is organized into nine tabs (in order): `Profile`, `API Keys`, `Plans`, `Billing`, `Usage`, `Referrals`, `Team`, `Integrations`, and `Trash`.

Settings is workspace-aware. Switch workspaces in the sidebar and the profile, keys, billing, usage, members,
integrations, and trash tabs show data for the workspace you're in; referrals stay tied to your personal account. On
extra-wide screens a sidebar next to the tabs lists your five most recent training charges and payments.

## Profile Tab

The `Profile` tab contains your profile information, email, social links, default visibility, data region, connected
accounts, and account management options.

### Profile Information

Update your profile information:

![Ultralytics Platform Settings Profile Tab Display Name Bio Company Fields](https://cdn.ul.run/i/a6b36b141a5e7cb7c5748843b61c2a73.avif)<!-- screenshot -->

| Field                      | Description                                              |
| -------------------------- | -------------------------------------------------------- |
| **Display Name**           | Your public name (required)                              |
| **Username**               | Unique identifier (set at signup, read-only)             |
| **Company / Organization** | Company or organization name                             |
| **Primary Use Case**       | Primary application (select from list)                   |
| **Bio**                    | Short description (minimum 10 characters when filled in) |
| **Profile Picture**        | Avatar with color, initials, or image                    |

In a team workspace the same card edits the workspace profile and icon, and requires the Admin role or higher.

#### Username Rules

- 4-32 characters
- Lowercase letters, numbers, and hyphens
- No leading, trailing, or consecutive hyphens
- Must be unique, and cannot use a name reserved for Platform routes (for example `settings`, `explore`, or `docs`)

!!! note "Username is Permanent"

    Your username is set during onboarding and cannot be changed. It appears in all your public URLs (e.g., `platform.ultralytics.com/username`).

#### Use Case Options

| Use Case                | Description                |
| ----------------------- | -------------------------- |
| Manufacturing & QC      | Quality control workflows  |
| Retail & Inventory      | Retail and inventory tasks |
| Security & Surveillance | Security monitoring        |
| Healthcare & Medical    | Medical imaging            |
| Automotive & Robotics   | Self-driving and robotics  |
| Agriculture             | Agricultural monitoring    |
| Research & Academia     | Academic research          |
| Personal Project        | Personal or hobby projects |

### Edit Profile

1. Go to **Settings > Profile**
2. Update fields (display name, company, use case, bio, and social links)
3. Click **Save changes** on the bar that appears at the bottom of the screen once you have unsaved changes, or
   **Discard** to revert them.

### Early Access

Switch to your personal workspace using the sidebar workspace selector, then open **Settings > Profile**, enable **Early access**, and click **Save changes** to opt in to experimental updates. The preference belongs to your account and follows you into team workspaces. It unlocks **Ultralytics Image 9B** and **Krea 2 Turbo** in [Generate Similar Images](../data/datasets.md#generate-similar-images). [Agents](../agents.md) does not depend on it.

### Default Visibility

The **Default Visibility** switches set whether new projects and new datasets in the current workspace start as Public
or Private; click **Save changes** to apply them. Each workspace has its own defaults, and in a team workspace only
owners and admins can change them. Until they are changed, new projects and datasets start Private in Enterprise
workspaces and Public otherwise. You can still choose the visibility of each new project or dataset when you create it,
except [On Premise](../integrations/on-premise.md) datasets, which are always private. Clones start private when the
default is Private and otherwise keep the source's visibility, which you can change in the clone dialog.
[Roboflow](../integrations/roboflow.md), [Label Studio](../integrations/label-studio.md), and
[CVAT](../integrations/cvat.md) imports and the projects that remote training creates use the default directly.

### Social Links

Connect your professional profiles:

![Ultralytics Platform Settings Profile Tab Social Links Grid](https://cdn.ul.run/i/1dfabd4d695fc3b5448c101d5fbcfe14.avif)<!-- screenshot -->

| Platform           | Format         |
| ------------------ | -------------- |
| **GitHub**         | username       |
| **LinkedIn**       | profile-slug   |
| **X (Twitter)**    | username       |
| **YouTube**        | channel-handle |
| **Google Scholar** | user-id        |
| **Discord**        | username       |
| **Website**        | `example.com`  |

Social links appear on your public profile page.

### Email

The **Email** card on the `Profile` tab of your personal workspace shows your sign-in email with a **Verified** or
**Unverified** badge, plus a **Company** badge for a verified work address. Team workspaces have no email card.

To change it, enter the new address under **Change email address**, click **Send code**, then enter the 6-digit code
sent to that address and click **Verify** (**Resend** sends another). The new address replaces the old one for sign-in,
notifications, and account recovery.

!!! tip "Company Email Bonus"

    Changing your email to a verified company or work address (not gmail.com, outlook.com, and similar consumer
    domains) adds the remaining $20 of the $25 signup credit to your balance. The bonus is granted once per account.
    See [Billing](billing.md#free-plan).

### Data Region

View your data region on the `Profile` tab:

{% include "macros/platform-data-regions.md" %}

!!! note "Data Region"

    Your data region is selected during onboarding and cannot be changed yourself. It applies to datasets, models, and
    managed training data. Dedicated deployments use the region selected when each endpoint is created. Contact support
    to request an account data-region change.

### Security

The `Profile` tab includes a **Connected accounts** card that lists the Google and GitHub accounts linked to your
sign-in. Click **Connect Google** or **Connect GitHub** to link another provider, or **Disconnect** to remove one.

### Storage Usage

Monitor your storage consumption on the [`Usage` tab](#usage-tab) and the **Home** page:

![Ultralytics Platform Settings Profile Tab Storage Usage Card](https://cdn.ul.run/i/c8843292144425576446f1da8ea25451.avif)<!-- screenshot -->

The storage card shows:

- **Overall progress bar** with color-coded status (green under 70%, amber 70-89%, red 90%+)
- **Category breakdown** for datasets, models, and exports
- **Resource counts** for projects, datasets, models, images, and deployments
- **Largest items** to help identify what consumes the most space

| Category     | Description                                           |
| ------------ | ----------------------------------------------------- |
| **Datasets** | Uploaded images, videos, labels, and annotation files |
| **Models**   | Trained model checkpoints (`.pt` files)               |
| **Exports**  | Exported model formats (ONNX, TensorRT, CoreML, etc.) |

#### Storage Limits

| Plan           | Storage   | Models    | Deployments |
| -------------- | --------- | --------- | ----------- |
| **Free**       | 100 GB    | 100       | 3           |
| **Pro**        | 500 GB    | 500       | 10          |
| **Enterprise** | Unlimited | Unlimited | Unlimited   |

#### Upload Size Limits

| File Type                                           | Free  | Pro   | Enterprise |
| --------------------------------------------------- | ----- | ----- | ---------- |
| **Image**                                           | 50 MB | 50 MB | 50 MB      |
| **Video**                                           | 1 GB  | 1 GB  | 1 GB       |
| **Model (.pt)**                                     | 1 GB  | 1 GB  | 1 GB       |
| **Dataset (ZIP/TAR incl. `.tar.gz`/`.tgz`/NDJSON)** | 10 GB | 20 GB | 50 GB      |

#### Trash and Storage

Items in the trash still count toward your storage quota. To free up space, permanently delete items from the trash. Trash items are automatically removed after 30 days. See [Trash](trash.md) for details.

#### Reduce Storage

To free up storage:

1. Delete unused datasets or remove unnecessary images
2. Remove old model checkpoints
3. Delete exported model formats you no longer need
4. Empty trash in [**Settings > Trash**](trash.md)

### GDPR Compliance

Ultralytics Platform supports GDPR rights:

#### Data Export

Download all your data:

1. Go to **Settings > Profile**
2. Scroll to the **Export Your Data** card
3. Click **Export All Data**
4. An asynchronous export job runs in the background; a **Download Export** link appears on the same card when the job
   completes (the link is valid for 60 minutes)

The export is a single JSON file of metadata — images and model weights are not included. It contains:

- Profile information
- Storage usage records
- Project metadata
- Saved [Agents](../agents.md) workflows
- Dataset metadata
- Model metadata
- Full activity history
- API key metadata: key ID, name, and prefix only (key values are never exported)

#### Account Deletion

Permanently delete your account:

1. Go to **Settings > Profile**
2. Scroll to the **Delete My Account** card
3. Click **Delete My Account**
4. Type `DELETE` in the confirmation field, then confirm

!!! warning "Irreversible Action"

    Account deletion is permanent. Your sign-in account is removed immediately, and the associated Platform data and
    stored files are deleted.

If you own any team workspaces, deletion is refused until you delete those teams or
[transfer ownership](teams.md#roles-and-permissions) to someone else. For a team where you are an owner but not the
primary owner, ask another owner to change your role.

##### What's Deleted

- All projects and trained models
- All datasets and images
- All API keys and credentials
- All activity history
- Credit balance

#### Team Deletion

In a team workspace the same card reads **Delete Team** and is visible only to owners, and only the primary owner
can complete it. Remove every other member first — the confirmation refuses while other members hold seats — then type `DELETE` to confirm. Team resources
are deleted automatically.

## API Keys Tab

The `API Keys` tab lets you create and manage API keys for remote training and inference, and stores provider keys for
Agents, class-prompted annotation, paid image generation, and Roboflow, Label Studio, CVAT, and W&B imports. Only
workspace owners can view Ultralytics API keys or add, replace, or revoke any key — a workspace key acts as the owner.
See [API Keys](api-keys.md) for full documentation.

## Plans Tab

The `Plans` tab lets you compare available plans and upgrade or downgrade your subscription.

![Ultralytics Platform Settings Plans Tab Free Pro Enterprise Comparison](https://cdn.ul.run/i/48f9dedf6de52877d8fda310a310781d.avif)<!-- screenshot -->

{% include "macros/platform-plan-comparison.md" %}

From this tab you can:

- **Compare features** across Free, Pro, and Enterprise tiers, in monthly or yearly pricing
- **Upgrade to Pro** to unlock more storage, models, team collaboration, cloud storage datasets, and B200/B300 GPU access
- **Cancel or resume** a Pro subscription — the card shows the date it cancels on
- **Request an Enterprise demo**, including SSO/SAML and commercial licensing — see [Ultralytics Licensing](https://www.ultralytics.com/license)

In a team workspace, plan changes require the Admin role or higher; other members see **Admin Required**.

See [Billing](billing.md) for detailed plan information, pricing, and upgrade instructions.

## Billing Tab

The `Billing` tab is where you manage credits, payment methods, and review transaction history. Credits pay for
metered compute: cloud training, batch annotation, and custom-resource endpoint uptime.

![Ultralytics Platform Settings Billing Tab Credit Balance And Plan Card](https://cdn.ul.run/i/b329827cf381e65fb5fbbc6bd9c3cd44.avif)<!-- screenshot -->

From this tab you can:

- **View your current plan** and cancel, resume, or upgrade it from the plan card
- **View credit balance** and monitor remaining credits
- **Add credits** via manual top-up (presets from $10–$500 or custom amounts of $5–$1,000)
- **Redeem a promo code** you did not apply at signup (personal workspaces only; see
  [Redeem a Promo Code](billing.md#redeem-a-promo-code))
- **Enable auto top-up** to automatically add credits when your balance falls below a threshold, reducing the chance of
  training interruption
- **Manage payment methods** and set the default card used for top-ups and renewals
- **Set a billing address** used on invoices
- **Review transaction history** with search, a date-range filter, and CSV/JSON export

!!! tip "Training Costs"

    Before each training run, the platform estimates the cost based on your selected GPU, dataset size, and epochs.
    The estimate is a balance check, not a credit reservation; GPU usage is metered against your balance while the run
    is in progress and settled when it ends.

In a team workspace, plan changes require the Admin role or higher. Top-ups, payment methods, the billing address, and the transaction history require the Admin role or higher, or an [add-on](teams.md#roles-and-permissions) that grants them. Other members can view only the plan and balance.

See [Billing](billing.md) for full documentation on credits, payment, and plan management.

## Usage Tab

The `Usage` tab shows usage and spend for the active workspace by UTC day, next to its storage.

![Ultralytics Platform Settings Usage Tab Dashboard](https://cdn.ul.run/i/bee0d61c8b2047a36006954c01c535b4.avif)<!-- screenshot -->

- **Stat cards**: **Spend** for the period, with the current balance under it; **Requests**, the [`POST /v1/predict`](../api/index.md#run-an-annotation-model) calls and the images of [Batch Annotation](../data/annotation.md#batch-annotation) and whole-dataset face blurring runs, with the success rate and average API response time when the period has successful API calls; **Tokens**, the input and output tokens of language models; and **Errors**, their share of requests and how many were rate limited (`429`). Click a card to chart that metric. Team workspaces add a **Users** card, the number of distinct accounts with recorded usage; click it to group by user.
- **Over time chart**: daily or monthly totals of the selected metric, set with **Interval**
- **Group by**: category (the default), model, API key, user, status code, GPU type, or dataset — applied to the chart,
  the share pie chart, and the table
- **Usage table**: requests, errors, input and output tokens, and spend per group. Grouped by user, rows of identified
  members link to their profiles and a requests column is added per category, such as **Auto-Annotation requests** and
  **Inference requests**; grouped by model, rows for Platform-hosted annotation models and your project models link to
  the model; grouped by status code, each code has a short explanation, such as **Too many requests** for `429`. **Export data** downloads the table as CSV or JSON, with one row per period and group
- **Date range**: any custom range, defaulting to the last 30 days
- **Storage card**: the same storage breakdown shown on the **Home** page (see [Storage Usage](#storage-usage))

Predict API requests and the images of Batch Annotation and face blurring runs, with their tokens and errors, and
Predict API spend appear up to ten minutes after they run. Model predictions you run in the
[annotation editor](../data/annotation.md#smart-annotation) with **Predict** or **Annotate similar** count as
**Auto-Annotation** requests in your personal workspace's `Usage` tab, even on a team's dataset, and add no spend.

In a team workspace, grouping by API key shows which automation sent requests; grouped by user, requests appear under
**Not recorded**, and member rows show charges such as training. Spend and usage require the Admin role or higher, or an
[add-on](teams.md#roles-and-permissions) with access to invoices. Other members see only the storage card.

## Referrals Tab

The `Referrals` tab holds your personal referral link under the heading **Give $10, get $10**. Click **Copy link** and
share it anywhere — the code is applied automatically at signup.

![Ultralytics Platform Settings Referrals Tab](https://cdn.ul.run/i/84cbc3b69c3dc394d17a47b0ee6bae4d.avif)<!-- screenshot -->

- A friend who signs up with your link gets $10 in bonus credits, on top of the usual
  [signup credit](billing.md#free-plan), once their paid top-ups on their personal account reach $20
- You get $10 at the same time; Pro subscriptions and team payments do not count toward the $20
- Rewards land in your Platform balance as [Promo Bonus](billing.md#transaction-types) transactions
- Each link covers up to 10 friends ($100 in rewards); the tab counts signups, qualified referrals, earned credit, and
  signups used

Referral rewards apply to new users only, one code per person. You cannot refer yourself or accounts you control, and
the rewards are Platform credits with no cash value that cannot be transferred. A refund that drops a friend's paid
top-ups below $20 reverses both rewards, and that friend cannot earn another one.

## Team Tab {#teams-tab}

The `Team` tab lets you manage workspace members, roles, and invitations. Member seats are available on
[Pro and Enterprise plans](billing.md#plans) — on the Free plan, **Invite** opens the
**Upgrade to Pro** dialog.

![Ultralytics Platform Teams Member List With Roles](https://cdn.ul.run/i/3c19b396b09d123399c7bf7b493e3dd1.avif)<!-- screenshot -->

The member card header shows the workspace name, plan badge, username, and a seat summary such as
`3 of 5 seats used · 2 available (includes 1 pending invite)`.

### Roles and Permissions

{% include "macros/platform-team-roles.md" %}

The **Roles** tab lists the permissions of every role and add-on, and **Compare** shows them side by side. See
[Teams](teams.md#roles-and-permissions) for a summary.

### Manage Members

Owners and admins can manage the team from the actions menu on each row:

- **Invite members** via email (invites expire after 14 days; pending invites reserve a seat)
- **Edit access**: change a member's access level and add-ons — only owners can assign or remove the Admin and Owner
  roles, and no one can change the primary owner
- **Remove from team**: removes the member immediately
- **Leave team**: any member except an owner can leave the team, which returns them to their personal workspace
- **Cancel invitation** / **Resend invitation**: cancel a pending invitation to free its seat, or rotate its token and restart
  the 14-day window
- **Transfer ownership**: make another member the primary owner of a team workspace (primary owner only; you become an
  Admin)

### Shared Resources

All resources created in a team workspace belong to the team, not individual members. Team members share:

- **Datasets, projects, and models** — accessible by all members based on their role
- **Credit balance** — shared across team members for cloud training
- **Storage and resource limits** — counted at the team level

!!! note "Team Billing"

    On Pro plans, each member occupies a paid seat at $29/month or $290/year. Adding a member mid-cycle charges a
    prorated amount for the rest of the period, unless a seat you already paid for this period is vacant. The team
    credit balance is shared across all members.

See [Teams](teams.md) for full documentation on team creation, switching workspaces, and enterprise features.

## Integrations Tab

Search the `Integrations` tab by service name or browse by category.

**Infrastructure**

- **On Premise** — run Platform training on your own hardware and keep dataset files on your host. See [On Premise](../integrations/on-premise.md).
- **Amazon S3** — use datasets stored in S3 without uploading a copy. See [Amazon S3](../integrations/amazon-s3.md).
- **Google Cloud Storage** — use datasets stored in GCS without uploading a copy. See [Google Cloud Storage](../integrations/google-cloud-storage.md).
- **Azure Blob Storage** — use datasets stored in Azure without uploading a copy. See [Azure Blob Storage](../integrations/azure-blob-storage.md).

**Access**

- **AI assistants** — review the [permissions](../mcp.md#permissions) you granted each app and click **Disconnect** to revoke access. Jobs the app already started continue running. To change permissions, [connect again from the app](../mcp.md#connect).

**Notifications**

- **Slack** — send selected training, export, auto-annotation, and deployment results to a [Slack channel](../integrations/slack.md).

**Imports**

- **Weights & Biases** — select W&B projects and [import their YOLO checkpoints](../integrations/weights-biases.md) using a W&B API key.
- **Roboflow** — preview and import annotated datasets from a [Roboflow](../integrations/roboflow.md) workspace using a Roboflow API key.
- **Labelbox** — upload a [Labelbox](../integrations/labelbox.md) NDJSON export directly, with no key to connect.
- **LabelMe** — upload a zipped folder of LabelMe JSON annotations and their images directly, with no conversion or key. See the [LabelMe guide](../integrations/labelme.md).
- **CVAT** — preview and import projects and tasks from [CVAT](../integrations/cvat.md) Online using an access token that the workspace owner connects, or upload an export from self-hosted CVAT.
- **Label Studio** — preview and import projects from hosted [Label Studio](../integrations/label-studio.md) using an access token that the workspace owner connects.

!!! note "Cloud Storage Requires a Paid Plan"

    Google Cloud Storage, Amazon S3, and Azure Blob Storage datasets require a Pro or Enterprise plan. On Premise is an
    Enterprise capability. Import integrations and Slack are available on every plan.

See [Integrations](../integrations/index.md) for the full list of supported services.

## Trash Tab

The `Trash` tab shows all deleted items and lets you restore or permanently remove them. Deleted items follow a 30-day soft delete policy before automatic permanent deletion.

![Ultralytics Platform Settings Trash Tab With Items And Storage Treemap](https://cdn.ul.run/i/4064971de37d562219756e7b1131945c.avif)<!-- screenshot -->

From this tab you can:

- **Browse deleted items** filtered by type (All, Datasets, Projects, Models) and search them by name
- **View the storage treemap** to see the relative size of trashed items
- **Restore items** to their original location with all data intact
- **Permanently delete** individual items, or use the trash icon in the header to empty the whole trash at once

Restoring and deleting require the Editor role or higher in a team workspace.

!!! warning "Storage Impact"

    Items in the trash still count toward your storage quota. To free up space immediately, permanently delete items you no longer need.

See [Trash](trash.md) for full documentation including cascade behavior and API access.

## Help & Feedback

The **Help** page is accessible from the sidebar footer. Use it to:

- **Rate your experience** with a 1-5 star rating
- **Choose a feedback type**: Bug, Feature, or General
- **Describe the issue** with a text message
- **Attach screenshots** for visual context

Feedback is private and sent directly to the Ultralytics team to help prioritize features and fix issues.

## FAQ

### How do I change my email?

1. In your personal workspace, go to **Settings > Profile**
2. In the **Email** card, enter the new address and click **Send code**
3. Enter the 6-digit code sent to it and click **Verify**

### How do I change my password?

If you signed up with email and password, use the password reset flow on the sign-in page. If you signed up with an OAuth provider, manage your password through that provider:

- **Google**: accounts.google.com
- **GitHub**: github.com/settings/security

### Is two-factor authentication available?

Platform settings do not include a two-factor authentication option. If you sign in through Google or GitHub, configure
multi-factor authentication with that provider.

### How long until deleted data is removed?

- **Trash items** remain recoverable for 30 days before automatic permanent deletion.
- **Account deletion** removes the sign-in account immediately, along with associated Platform records and stored
  files. The action cannot be undone.
