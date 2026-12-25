| Role       | Permissions                                                                                                                                 |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| **Owner**  | All Admin permissions, plus managing Admins, other Owners, and API keys. The primary owner can also transfer ownership and delete the team. |
| **Admin**  | All Editor permissions, plus team settings, billing, add-ons, and management of Editors and Viewers.                                        |
| **Editor** | View, create, edit, and delete resources. Upload data and train, export, and deploy models.                                                 |
| **Viewer** | View team resources and members without making changes.                                                                                     |

Add-ons grant extra permissions on top of a role. The built-in **Annotator** add-on lets a Viewer add, edit, and delete image annotations, without access to dataset exports, model downloads, training, or billing. On the **Roles** tab of `Settings > Team`, Owners and Admins can click **New add-on** to combine permissions for datasets, models and training, deployments, and billing, and can limit the dataset permissions to selected datasets.
