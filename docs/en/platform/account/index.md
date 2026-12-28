---
title: "Ultralytics Platform Account and Workspace Settings"
plans: [free, pro, enterprise]
comments: true
description: "Manage your Ultralytics Platform account: profile settings, API keys, plans and billing, teams, activity, trash recovery, security, and GDPR export."
keywords: Ultralytics Platform, account, settings, API keys, billing, security, GDPR
---

# Account Management

Manage your [profile](settings.md), [team members](teams.md), and [billing](billing.md) in [Ultralytics Platform](https://platform.ultralytics.com). For scripts and remote training, [create an API key](api-keys.md) in the workspace you want to use.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/u_s1R5ZXcSE"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Get Started with Ultralytics Platform - Account
</p>

## Overview

The Account section helps you:

- **Configure** your profile, social links, and workspace preferences
- **Create** and manage API keys for remote training and programmatic access
- **Track** credit balance, spend, payments, and billing
- **Collaborate** with team members using shared workspaces
- **Monitor** account activity and audit events
- **Recover** deleted items from Trash within 30 days
- **Export** your data for [GDPR compliance](settings.md#gdpr-compliance)

![Ultralytics Platform Settings Profile Tab Display Name Bio Company Fields](https://cdn.ul.run/i/platform-settings-profile-tab-display-name-bio-company-fields.avif)

## Account Features

| Feature      | Description                                                 |
| ------------ | ----------------------------------------------------------- |
| **Settings** | Profile, email, social links, and data region               |
| **API Keys** | Generate AES-256-GCM encrypted keys for programmatic access |
| **Plans**    | Free, Pro, and Enterprise plan comparison                   |
| **Billing**  | Credits, payment methods, and transaction history           |
| **Usage**    | Spend, requests, tokens, errors, and storage                |
| **Team**     | Members, roles, invites, and seat management                |
| **Trash**    | Recover deleted items within 30 days                        |
| **Activity** | Event log with inbox, archive, search, and undo             |

## Settings Tabs

Account management is organized into nine tabs within `Settings` (in order):

| Tab            | Description                                                                                       |
| -------------- | ------------------------------------------------------------------------------------------------- |
| `Profile`      | Display name, bio, company, use case, email, social links, data region, connected accounts        |
| `API Keys`     | Create and manage API keys for remote training and programmatic access                            |
| `Plans`        | Compare Free, Pro, and Enterprise plans                                                           |
| `Billing`      | Credit balance, top-ups, promo codes, payment methods, billing address, transactions              |
| `Usage`        | Spend, requests, tokens, and errors by day, and storage for the active workspace                  |
| `Referrals`    | Personal referral link and the $10 credit you and a referred friend each get once they top up $20 |
| `Team`         | Member list, roles, add-ons, invites, and seat allocation                                         |
| `Integrations` | Manage storage, compute, Slack, imports, and [AI assistant access](../mcp.md#permissions)         |
| `Trash`        | Soft-deleted projects, datasets, and models (30-day recovery)                                     |

## Security

Ultralytics Platform implements multiple [security measures](https://www.ultralytics.com/security):

### Authentication

- **OAuth**: Sign in with Google or GitHub
- **Email/password**: Sign in with email and password
- **Session management**: Sessions shared across Ultralytics subdomains

### Data Protection

- **Transport security**: Platform traffic uses HTTPS
- **API Keys**: AES-256-GCM encrypted storage
- **Data region**: Datasets, models, and managed training data use your selected US, EU, or AP region; deployment
  regions are selected separately

### Access Control

- **Owner-only API keys**: Only workspace owners can create, view, or revoke a workspace's API keys, because a
  workspace key acts as the owner
- **Team roles**: Owner, Admin, Editor, and Viewer roles with optional add-ons (Pro and Enterprise)
- **Audit logging**: Track all account activity in the Activity feed

## Quick Links

- [**Settings**](settings.md): Profile, social links, data region, and account management
- [**Teams**](teams.md): Team creation, roles, shared resources, and enterprise features
- [**Billing**](billing.md): Credits, plans, and payment management
- [**API Keys**](api-keys.md): Create and manage API keys
- [**Activity**](activity.md): Track account events and notifications
- [**Trash**](trash.md): Recover deleted projects, datasets, and models

## FAQ

### How do I change my username?

Usernames cannot be changed after account creation. Your username is set during onboarding and is permanent.

### How do I change my email?

Change it in the **Email** card of `Settings > Profile` by confirming a 6-digit code sent to the new address. See
[Settings](settings.md#email).

### How do I delete my account?

Account deletion is available in Settings:

1. Go to `Settings > Profile`
2. Scroll to the **Delete My Account** card at the bottom
3. Click **Delete My Account**
4. Type `DELETE` to confirm, then click **Delete My Account**

In a team workspace the same card reads **Delete Team** and is visible only to owners, and only the primary owner
can complete it. Remove every other member first; the team's resources are deleted automatically.

!!! warning "Permanent Action"

    Account deletion is permanent. All data, models, and deployments are removed, along with any remaining credit
    balance. Export your data first if needed.

### Is my data secure?

Yes, Ultralytics Platform implements:

- Secure encrypted connections (HTTPS)
- AES-256-GCM encryption for API keys
- Regional storage for datasets, models, and managed training data (US, EU, AP)

### Can I change my data region?

Your [data region](https://academy.ultralytics.com/courses/build-with-ultralytics-platform/regions-and-compliance) is selected during onboarding and can't be changed yourself. Contact support to request a region
change. Dedicated deployments use the deployment region selected when each endpoint is created.
