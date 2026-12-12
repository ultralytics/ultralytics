| GPU          | Architecture |   VRAM | Plan              |
| ------------ | ------------ | -----: | ----------------- |
| RTX 2000 Ada | Ada          |  16 GB | All plans         |
| RTX A4500    | Ampere       |  20 GB | All plans         |
| RTX A5000    | Ampere       |  24 GB | All plans         |
| RTX 4000 Ada | Ada          |  20 GB | All plans         |
| RTX 3090     | Ampere       |  24 GB | All plans         |
| RTX PRO 4000 | Blackwell    |  24 GB | All plans         |
| L4           | Ada          |  24 GB | All plans         |
| A40          | Ampere       |  48 GB | All plans         |
| RTX A6000    | Ampere       |  48 GB | All plans         |
| RTX PRO 4500 | Blackwell    |  32 GB | All plans         |
| L40          | Ada          |  48 GB | All plans         |
| RTX 4090     | Ada          |  24 GB | All plans         |
| RTX PRO 5000 | Blackwell    |  48 GB | All plans         |
| RTX 6000 Ada | Ada          |  48 GB | All plans         |
| L40S         | Ada          |  48 GB | All plans         |
| RTX 5090     | Blackwell    |  32 GB | All plans         |
| A100 PCIe    | Ampere       |  80 GB | All plans         |
| A100 SXM     | Ampere       |  80 GB | All plans         |
| RTX PRO 6000 | Blackwell    |  96 GB | All plans         |
| H100 PCIe    | Hopper       |  80 GB | All plans         |
| H100 NVL     | Hopper       |  94 GB | All plans         |
| H200 NVL     | Hopper       | 143 GB | All plans         |
| H100 SXM     | Hopper       |  80 GB | All plans         |
| H200 SXM     | Hopper       | 141 GB | All plans         |
| B200         | Blackwell    | 180 GB | Pro or Enterprise |
| B300         | Blackwell    | 288 GB | Pro or Enterprise |

Start with the RTX PRO 6000 for a baseline. If the run exceeds GPU memory, reduce the batch size or choose more VRAM. Compare the estimated run cost in the training dialog with the hourly rate in the GPU picker or on the [pricing page](https://www.ultralytics.com/pricing).
