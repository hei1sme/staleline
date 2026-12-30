# Data, models and licences

Checked at the source on 30 December 2026.

| What | Used for | Licence and source |
|---|---|---|
| VisA | image scores; the small circuit boards in `src/staleline/example/camera.zip` (object pcb1, resized to 224 pixels) | CC BY 4.0, [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff#license) |
| RobustAD, revision 82c642b2 | image scores | CC BY 4.0, [AmazonScience/RobustAD](https://huggingface.co/datasets/AmazonScience/RobustAD) |
| N-BaIoT | network scores | CC BY 4.0, [UCI, dataset 442](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot). Single files were fetched from the Kaggle copy `mkashifn/nbaiot-dataset`, which states no licence of its own; the UCI licence applies |
| DINOv2-S/14 weights through timm | image detector | Apache-2.0, [model card](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) |
| WideResNet-50 weights through torchvision | image detector | torchvision is BSD-3-Clause; the weights were trained on ImageNet |
| nonconform 2.3.0 | comparison | BSD-3-Clause |

Looked at and not used: MVTec AD 2 (CC BY-NC-SA 4.0, no commercial use), M2AD (120,000 large images, more than this test needs),
AeBAD (we could not confirm its licence), UCI Air Quality and Gas Sensor Drift (their descriptions exclude commercial use, although
the pages also show CC BY 4.0).

Only scores and the small circuit boards are stored here, no other images and no network records.
