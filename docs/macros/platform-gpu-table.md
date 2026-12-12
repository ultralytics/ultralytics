| GPU          | Architecture |   VRAM | Suggested use                          |
| ------------ | ------------ | -----: | -------------------------------------- |
| RTX 2000 Ada | Ada          |  16 GB | Small models and quick test runs       |
| RTX A4500    | Ampere       |  20 GB | Small models that exceed 16 GB         |
| RTX A5000    | Ampere       |  24 GB | Small models with larger batches       |
| RTX 4000 Ada | Ada          |  20 GB | Small models and moderate image sizes  |
| RTX 3090     | Ampere       |  24 GB | Small and medium models                |
| RTX PRO 4000 | Blackwell    |  24 GB | Small and medium models on Blackwell   |
| L4           | Ada          |  24 GB | Small models and inference experiments |
| A40          | Ampere       |  48 GB | Larger batches that exceed 24 GB       |
| RTX A6000    | Ampere       |  48 GB | Medium models at higher resolution     |
| RTX PRO 4500 | Blackwell    |  32 GB | Medium models that exceed 24 GB        |
| L40          | Ada          |  48 GB | Larger images and batches              |
| RTX 4090     | Ada          |  24 GB | Repeated runs that fit in 24 GB        |
| RTX PRO 5000 | Blackwell    |  48 GB | Medium models with larger batches      |
| RTX 6000 Ada | Ada          |  48 GB | Higher-resolution training             |
| L40S         | Ada          |  48 GB | Repeated runs that fit in 48 GB        |
| RTX 5090     | Blackwell    |  32 GB | Repeated runs that fit in 32 GB        |
| A100 PCIe    | Ampere       |  80 GB | Large models and batches               |
| A100 SXM     | Ampere       |  80 GB | Repeated runs that fit in 80 GB        |
| RTX PRO 6000 | Blackwell    |  96 GB | Default for estimating time and cost   |
| H100 PCIe    | Hopper       |  80 GB | Large models and batches               |
| H100 NVL     | Hopper       |  94 GB | Larger batches that exceed 80 GB       |
| H200 NVL     | Hopper       | 143 GB | High-resolution runs that exceed 96 GB |
| H100 SXM     | Hopper       |  80 GB | Repeated runs that fit in 80 GB        |
| H200 SXM     | Hopper       | 141 GB | Large models that exceed 96 GB         |
| B200         | Blackwell    | 180 GB | Runs above 143 GB (Pro or Enterprise)  |
| B300         | Blackwell    | 288 GB | Runs above 180 GB (Pro or Enterprise)  |

The RTX PRO 6000 is the default. B200 and B300 require Pro or Enterprise. Every other GPU in the table is available on all plans. If a run exceeds GPU memory, reduce the batch size or choose more VRAM. Compare the estimated run cost in the training dialog and check hourly rates in the GPU picker or on the [pricing page](https://www.ultralytics.com/pricing).
