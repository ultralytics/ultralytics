# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
YOLO model metadata and README benchmark plot.

Latency in ms/image uses batch 1, ONNX Runtime 1.32 FP32 on eight EPYC 9655 cores (cpu), TensorRT 11.5 FP16
on RTX PRO 6000 (rtx6000) and, for models the Ultralytics package exports, Core AI FP16 with the Neural Engine
preferred on an Apple M5 Pro MacBook Pro with macOS 27.3, timed in Swift (coreai). External NMS is excluded.
YOLO26 uses its default head. YOLO27 and YOLOv10 are NMS-free.
FLOPs values mirror each model's own docs page, which is their source of truth.

From the repository root, run `python -m docs.model_data` to write model_data.json
or `python -m docs.model_data --plot` to write performance-comparison.png.
"""

data = {
    "YOLO27": {
        "author": "Ultralytics",
        "org": "Ultralytics",
        "date": None,
        "arxiv": None,
        "github": "https://github.com/ultralytics/ultralytics",
        "docs": "https://docs.ultralytics.com/models/yolo27",
        "performance": {
            "n": {"size": 640, "map": 42.6, "cpu": 7.91, "rtx6000": 0.479, "params": 3.0, "flops": 7.2},
            "s": {"size": 640, "map": 50.1, "cpu": 21.89, "rtx6000": 0.680, "params": 11.8, "flops": 28.2},
            "m": {"size": 640, "map": 56.4, "cpu": 53.55, "rtx6000": 1.039, "params": 24.6, "flops": 64.6},
            "l": {"size": 640, "map": 60.5, "cpu": 130.71, "rtx6000": 1.904, "params": 72.3, "flops": 166.7},
        },
    },
    "YOLO26": {
        "author": "Glenn Jocher and Jing Qiu",
        "org": "Ultralytics",
        "date": "2026-01-14",
        "arxiv": None,
        "github": "https://github.com/ultralytics/ultralytics",
        "docs": "https://docs.ultralytics.com/models/yolo26",
        "performance": {
            "n": {"size": 640, "map": 40.9, "cpu": 5.49, "rtx6000": 0.447, "coreai": 1.74, "params": 2.4, "flops": 5.5},
            "s": {"size": 640, "map": 48.6, "cpu": 15.83, "rtx6000": 0.592, "coreai": 3.53, "params": 9.5, "flops": 20.9},
            "m": {"size": 640, "map": 53.1, "cpu": 47.82, "rtx6000": 0.924, "coreai": 10.39, "params": 20.4, "flops": 68.4},
            "l": {"size": 640, "map": 55.0, "cpu": 59.54, "rtx6000": 1.251, "coreai": 12.03, "params": 24.8, "flops": 86.8},
            "x": {"size": 640, "map": 57.5, "cpu": 125.82, "rtx6000": 1.859, "coreai": 25.05, "params": 55.7, "flops": 194.4},
        },
    },
    "YOLO12": {
        "author": "Yunjie Tian, Qixiang Ye, and David Doermann",
        "org": "University at Buffalo and University of Chinese Academy of Sciences",
        "date": "2025-02-18",
        "arxiv": "https://arxiv.org/abs/2502.12524",
        "github": "https://github.com/sunsmarterjie/yolov12",
        "docs": "https://docs.ultralytics.com/models/yolo12",
        "performance": {
            "n": {"size": 640, "map": 40.6, "cpu": 10.80, "rtx6000": 0.809, "coreai": 3.38, "params": 2.6, "flops": 7.5},
            "s": {"size": 640, "map": 48.0, "cpu": 21.01, "rtx6000": 1.172, "coreai": 6.85, "params": 9.3, "flops": 23.3},
            "m": {"size": 640, "map": 52.5, "cpu": 57.08, "rtx6000": 1.570, "coreai": 16.94, "params": 20.2, "flops": 70.7},
            "l": {"size": 640, "map": 53.7, "cpu": 79.33, "rtx6000": 2.655, "coreai": 25.68, "params": 26.4, "flops": 95.4},
            "x": {"size": 640, "map": 55.2, "cpu": 156.88, "rtx6000": 3.378, "coreai": 45.30, "params": 59.1, "flops": 208.9},
        },
    },
    "YOLO11": {
        "author": "Glenn Jocher and Jing Qiu",
        "org": "Ultralytics",
        "date": "2024-09-27",
        "arxiv": None,
        "github": "https://github.com/ultralytics/ultralytics",
        "docs": "https://docs.ultralytics.com/models/yolo11",
        "performance": {
            "n": {"size": 640, "map": 39.5, "cpu": 8.66, "rtx6000": 0.399, "coreai": 1.70, "params": 2.6, "flops": 6.5},
            "s": {"size": 640, "map": 47.0, "cpu": 19.01, "rtx6000": 0.523, "coreai": 3.34, "params": 9.4, "flops": 21.6},
            "m": {"size": 640, "map": 51.5, "cpu": 48.47, "rtx6000": 0.898, "coreai": 10.17, "params": 20.1, "flops": 68.1},
            "l": {"size": 640, "map": 53.4, "cpu": 60.03, "rtx6000": 1.269, "coreai": 11.77, "params": 25.3, "flops": 87.2},
            "x": {"size": 640, "map": 54.7, "cpu": 127.95, "rtx6000": 1.854, "coreai": 24.74, "params": 56.9, "flops": 195.3},
        },
    },
    "YOLOv10": {
        "author": "Ao Wang, Hui Chen, Lihao Liu, et al.",
        "org": "Tsinghua University",
        "date": "2024-05-23",
        "arxiv": "https://arxiv.org/abs/2405.14458",
        "github": "https://github.com/THU-MIG/yolov10",
        "docs": "https://docs.ultralytics.com/models/yolov10",
        "performance": {
            "n": {"size": 640, "map": 38.5, "cpu": 9.08, "rtx6000": 0.433, "coreai": 1.72, "params": 2.3, "flops": 6.7},
            "s": {"size": 640, "map": 46.3, "cpu": 17.32, "rtx6000": 0.575, "coreai": 3.12, "params": 7.2, "flops": 21.6},
            "m": {"size": 640, "map": 51.1, "cpu": 41.81, "rtx6000": 0.952, "coreai": 6.24, "params": 15.4, "flops": 59.1},
            "b": {"size": 640, "map": 52.5, "cpu": 64.40, "rtx6000": 1.089, "coreai": 8.87, "params": 19.1, "flops": 92.0},
            "l": {"size": 640, "map": 53.2, "cpu": 83.23, "rtx6000": 1.303, "coreai": 10.90, "params": 24.4, "flops": 120.3},
            "x": {"size": 640, "map": 54.4, "cpu": 119.55, "rtx6000": 1.705, "coreai": 15.57, "params": 29.5, "flops": 160.4},
        },
    },
    "YOLOv9": {
        "author": "Chien-Yao Wang and Hong-Yuan Mark Liao",
        "org": "Institute of Information Science, Academia Sinica, Taiwan",
        "date": "2024-02-21",
        "arxiv": "https://arxiv.org/abs/2402.13616",
        "github": "https://github.com/WongKinYiu/yolov9",
        "docs": "https://docs.ultralytics.com/models/yolov9",
        "performance": {
            "t": {"size": 640, "map": 38.3, "cpu": 11.19, "rtx6000": 0.767, "coreai": 1.81, "params": 2.0, "flops": 7.7},
            "s": {"size": 640, "map": 46.8, "cpu": 23.50, "rtx6000": 0.890, "coreai": 3.15, "params": 7.2, "flops": 26.7},
            "m": {"size": 640, "map": 51.4, "cpu": 60.96, "rtx6000": 1.107, "coreai": 7.52, "params": 20.1, "flops": 76.8},
            "c": {"size": 640, "map": 53.0, "cpu": 73.07, "rtx6000": 1.188, "coreai": 8.94, "params": 25.5, "flops": 102.8},
            "e": {"size": 640, "map": 55.6, "cpu": 174.56, "rtx6000": 2.459, "coreai": 254.08, "params": 58.1, "flops": 192.5},
        },
    },
    "YOLOv8": {
        "author": "Glenn Jocher, Ayush Chaurasia, and Jing Qiu",
        "org": "Ultralytics",
        "date": "2023-01-10",
        "arxiv": None,
        "github": "https://github.com/ultralytics/ultralytics",
        "docs": "https://docs.ultralytics.com/models/yolov8",
        "performance": {
            "n": {"size": 640, "map": 37.3, "cpu": 9.54, "rtx6000": 0.328, "coreai": 1.73, "params": 3.2, "flops": 8.7},
            "s": {"size": 640, "map": 44.9, "cpu": 20.86, "rtx6000": 0.492, "coreai": 3.09, "params": 11.2, "flops": 28.6},
            "m": {"size": 640, "map": 50.2, "cpu": 52.42, "rtx6000": 0.836, "coreai": 6.86, "params": 25.9, "flops": 78.9},
            "l": {"size": 640, "map": 52.9, "cpu": 101.19, "rtx6000": 1.295, "coreai": 12.78, "params": 43.7, "flops": 165.1},
            "x": {"size": 640, "map": 53.9, "cpu": 164.01, "rtx6000": 1.744, "coreai": 19.93, "params": 68.2, "flops": 257.8},
        },
    },
    "YOLOv7": {
        "author": "Chien-Yao Wang, Alexey Bochkovskiy, and Hong-Yuan Mark Liao",
        "org": "Institute of Information Science, Academia Sinica, Taiwan",
        "date": "2022-07-06",
        "arxiv": "https://arxiv.org/abs/2207.02696",
        "github": "https://github.com/WongKinYiu/yolov7",
        "docs": "https://docs.ultralytics.com/models/yolov7",
        "performance": {
            "l": {"size": 640, "map": 51.4, "cpu": 69.16, "rtx6000": 1.074, "params": 36.9, "flops": 104.7},
            "x": {"size": 640, "map": 53.1, "cpu": 125.26, "rtx6000": 1.610, "params": 71.3, "flops": 189.9},
        },
    },
    "YOLOv6-3.0": {
        "author": "Chuyi Li, Lulu Li, Yifei Geng, Hongliang Jiang, Meng Cheng, Bo Zhang, Zaidan Ke, Xiaoming Xu, and Xiangxiang Chu",
        "org": "Meituan",
        "date": "2023-01-13",
        "arxiv": "https://arxiv.org/abs/2301.05586",
        "github": "https://github.com/meituan/YOLOv6",
        "docs": "https://docs.ultralytics.com/models/yolov6",
        "performance": {
            "n": {"size": 640, "map": 37.5, "cpu": 6.94, "rtx6000": 0.285, "params": 4.7, "flops": 11.4},
            "s": {"size": 640, "map": 45.0, "cpu": 24.38, "rtx6000": 0.466, "params": 18.5, "flops": 45.3},
            "m": {"size": 640, "map": 50.0, "cpu": 50.50, "rtx6000": 0.844, "params": 34.9, "flops": 85.8},
            "l": {"size": 640, "map": 52.8, "cpu": 88.72, "rtx6000": 1.565, "params": 59.6, "flops": 150.7},
        },
    },
    "YOLOv5": {
        "author": "Glenn Jocher",
        "org": "Ultralytics",
        "date": "2020-06-26",
        "arxiv": None,
        "github": "https://github.com/ultralytics/yolov5",
        "docs": "https://docs.ultralytics.com/models/yolov5",
        "performance": {
            "n": {"size": 640, "map": 28.0, "cpu": 4.53, "rtx6000": 0.266, "params": 1.9, "flops": 4.5},
            "s": {"size": 640, "map": 37.4, "cpu": 11.02, "rtx6000": 0.367, "params": 7.2, "flops": 16.5},
            "m": {"size": 640, "map": 45.4, "cpu": 30.16, "rtx6000": 0.674, "params": 21.2, "flops": 49.0},
            "l": {"size": 640, "map": 49.0, "cpu": 63.42, "rtx6000": 1.104, "params": 46.5, "flops": 109.1},
            "x": {"size": 640, "map": 50.7, "cpu": 123.80, "rtx6000": 1.688, "params": 86.7, "flops": 205.7},
        },
    },
    "PP-YOLOE+": {
        "author": "PaddlePaddle Authors",
        "org": "Baidu",
        "date": "2022-04-02",
        "arxiv": "https://arxiv.org/abs/2203.16250",
        "github": "https://github.com/PaddlePaddle/PaddleDetection/",
        "docs": "https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/configs/ppyoloe/README.md",
        "performance": {
            "t": {"size": 640, "map": 39.9, "cpu": 20.03, "rtx6000": 0.584, "params": 4.85, "flops": 19.15},
            "s": {"size": 640, "map": 43.7, "cpu": 17.00, "rtx6000": 0.537, "params": 7.93, "flops": 17.36},
            "m": {"size": 640, "map": 49.8, "cpu": 40.97, "rtx6000": 1.021, "params": 23.43, "flops": 49.91},
            "l": {"size": 640, "map": 52.9, "cpu": 68.45, "rtx6000": 1.470, "params": 52.20, "flops": 110.07},
            "x": {"size": 640, "map": 54.7, "cpu": 132.92, "rtx6000": 2.183, "params": 98.42, "flops": 206.59},
        },
    },
    "DAMO-YOLO": {
        "author": "Xianzhe Xu, Yiqi Jiang, Weihua Chen, Yilun Huang, Yuan Zhang, and Xiuyu Sun",
        "org": "Alibaba Group",
        "date": "2022-11-23",
        "arxiv": "https://arxiv.org/abs/2211.15444v2",
        "github": "https://github.com/tinyvision/DAMO-YOLO",
        "docs": "https://github.com/tinyvision/DAMO-YOLO/blob/master/README.md",
        "performance": {
            "t": {"size": 640, "map": 42.0, "cpu": 15.84, "rtx6000": 0.452, "params": 8.5, "flops": 18.1},
            "s": {"size": 640, "map": 46.0, "cpu": 27.06, "rtx6000": 0.616, "params": 16.3, "flops": 37.8},
            "m": {"size": 640, "map": 49.2, "cpu": 39.82, "rtx6000": 0.937, "params": 28.2, "flops": 61.8},
            "l": {"size": 640, "map": 50.8, "cpu": 59.50, "rtx6000": 1.301, "params": 42.1, "flops": 97.3},
        },
    },
    "YOLOX": {
        "author": "Zheng Ge, Songtao Liu, Feng Wang, Zeming Li, and Jian Sun",
        "org": "Megvii",
        "date": "2021-07-18",
        "arxiv": "https://arxiv.org/abs/2107.08430",
        "github": "https://github.com/Megvii-BaseDetection/YOLOX",
        "docs": "https://yolox.readthedocs.io/en/latest/",
        "performance": {
            "nano": {"size": 416, "map": 25.8, "cpu": 1.77, "rtx6000": 0.292, "params": 0.91, "flops": 1.08},
            "tiny": {"size": 416, "map": 32.8, "cpu": 5.16, "rtx6000": 0.346, "params": 5.06, "flops": 6.45},
            "s": {"size": 640, "map": 40.5, "cpu": 17.46, "rtx6000": 0.515, "params": 9.0, "flops": 26.8},
            "m": {"size": 640, "map": 46.9, "cpu": 43.78, "rtx6000": 0.848, "params": 25.3, "flops": 73.8},
            "l": {"size": 640, "map": 49.7, "cpu": 87.49, "rtx6000": 1.407, "params": 54.2, "flops": 155.6},
            "x": {"size": 640, "map": 51.1, "cpu": 164.15, "rtx6000": 2.074, "params": 99.1, "flops": 281.9},
        },
    },
    "RTDETRv2": {
        "author": "Wenyu Lv, Yian Zhao, Qinyao Chang, Kui Huang, Guanzhong Wang, and Yi Liu",
        "org": "Baidu",
        "date": "2024-07-24",
        "arxiv": "https://arxiv.org/abs/2407.17140",
        "github": "https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch",
        "docs": "https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch#readme",
        "performance": {
            "s": {"size": 640, "map": 48.1, "cpu": 45.25, "rtx6000": 0.770, "params": 20, "flops": 60},
            "m": {"size": 640, "map": 51.9, "cpu": 69.75, "rtx6000": 1.065, "params": 36, "flops": 100},
            "l": {"size": 640, "map": 53.4, "cpu": 97.84, "rtx6000": 1.416, "params": 42, "flops": 136},
            "x": {"size": 640, "map": 54.3, "cpu": 156.33, "rtx6000": 1.999, "params": 76, "flops": 259},
        },
    },
    "EfficientDet": {
        "author": "Mingxing Tan, Ruoming Pang, and Quoc V. Le",
        "org": "Google",
        "date": "2019-11-20",
        "arxiv": "https://arxiv.org/abs/1911.09070",
        "github": "https://github.com/google/automl/tree/master/efficientdet",
        "docs": "https://github.com/google/automl/tree/master/efficientdet#readme",
        "performance": {
            "d0": {"size": 512, "map": 34.6, "cpu": 10.12, "rtx6000": 0.798, "params": 3.9, "flops": 2.54},
            "d1": {"size": 640, "map": 40.5, "cpu": 21.12, "rtx6000": 1.199, "params": 6.6, "flops": 6.10},
            "d2": {"size": 768, "map": 43.0, "cpu": 37.26, "rtx6000": 1.572, "params": 8.1, "flops": 11.0},
            "d3": {"size": 896, "map": 47.5, "cpu": 100.29, "rtx6000": 2.527, "params": 12.0, "flops": 24.9},
            "d4": {"size": 1024, "map": 49.7, "cpu": 206.78, "rtx6000": 3.882, "params": 20.7, "flops": 55.2},
            "d5": {"size": 1280, "map": 51.5, "cpu": 575.62, "rtx6000": 7.503, "params": 33.7, "flops": 130.0},
            "d6": {"size": 1280, "map": 52.6, "cpu": 912.38, "rtx6000": 11.694, "params": 51.9, "flops": 226.0},
            "d7": {"size": 1536, "map": 53.7, "cpu": 1400.23, "rtx6000": 15.770, "params": 51.9, "flops": 325.0},
        },
    },
    "Gold-YOLO": {
        "author": "Cheng Wang, Wei He, Ying Nie, Jianyuan Guo, Chuanjian Liu, Yunhe Wang, and Kai Han",
        "org": "Huawei Noah's Ark Lab",
        "date": "2023-09-20",
        "arxiv": "https://arxiv.org/abs/2309.11331",
        "github": "https://github.com/huawei-noah/Efficient-Computing/tree/master/Detection/Gold-YOLO",
        "docs": "https://github.com/huawei-noah/Efficient-Computing/blob/master/Detection/Gold-YOLO/README.md",
        "performance": {
            "n": {"size": 640, "map": 39.9, "cpu": 8.04, "rtx6000": 0.377, "params": 5.6, "flops": 12.1},
            "s": {"size": 640, "map": 46.4, "cpu": 26.66, "rtx6000": 0.607, "params": 21.5, "flops": 46.0},
            "m": {"size": 640, "map": 51.1, "cpu": 54.61, "rtx6000": 0.974, "params": 41.3, "flops": 87.5},
            "l": {"size": 640, "map": 53.3, "cpu": 94.64, "rtx6000": 1.757, "params": 75.1, "flops": 151.7},
        },
    },
    "D-FINE": {
        "author": "Yansong Peng, Hebei Li, Peixi Wu, Yueyi Zhang, Xiaoyan Sun, and Feng Wu",
        "org": "University of Science and Technology of China",
        "date": "2024-10-17",
        "arxiv": "https://arxiv.org/abs/2410.13842",
        "github": "https://github.com/Peterande/D-FINE",
        "docs": "https://github.com/Peterande/D-FINE/blob/master/README.md",
        "performance": {
            "n": {"size": 640, "map": 42.8, "cpu": 16.73, "rtx6000": 0.508, "params": 4, "flops": 7},
            "s": {"size": 640, "map": 48.5, "cpu": 34.35, "rtx6000": 0.754, "params": 10, "flops": 25},
            "m": {"size": 640, "map": 52.3, "cpu": 59.86, "rtx6000": 1.090, "params": 19, "flops": 57},
            "l": {"size": 640, "map": 54.0, "cpu": 83.55, "rtx6000": 1.512, "params": 31, "flops": 91},
            "x": {"size": 640, "map": 55.8, "cpu": 148.49, "rtx6000": 2.267, "params": 62, "flops": 202},
        },
    },
    "YOLO-World": {
        "author": "Tianheng Cheng, Lin Song, Yixiao Ge, Wenyu Liu, Xinggang Wang, and Ying Shan",
        "org": "Tencent AILab Computer Vision Center",
        "date": "2024-01-30",
        "arxiv": "https://arxiv.org/abs/2401.17270",
        "github": "https://github.com/AILab-CVC/YOLO-World",
        "docs": "https://docs.ultralytics.com/models/yolo-world",
        "performance": {
            "s": {"size": 640, "map": 46.1, "cpu": 27.91, "rtx6000": 0.577, "params": 12.7, "flops": 51.0},
            "m": {"size": 640, "map": 51.0, "cpu": 61.40, "rtx6000": 1.091, "params": 28.4, "flops": 110.5},
            "l": {"size": 640, "map": 53.9, "cpu": 114.67, "rtx6000": 1.629, "params": 46.8, "flops": 204.5},
            "x": {"size": 640, "map": 54.7, "cpu": 180.19, "rtx6000": 2.019, "params": 72.88, "flops": 309.3},
        },
    },
    "RTMDet": {
        "author": "Chengqi Lyu, Wenwei Zhang, Haian Huang, Yue Zhou, Yudong Wang, Yanyi Liu, Shilong Zhang, and Kai Chen",
        "org": "OpenMMLab",
        "date": "2022-12-14",
        "arxiv": "https://arxiv.org/abs/2212.07784",
        "github": "https://github.com/open-mmlab/mmdetection/tree/3.x/configs/rtmdet",
        "docs": "https://github.com/open-mmlab/mmdetection/tree/3.x/configs/rtmdet#readme",
        "performance": {
            "t": {"size": 640, "map": 41.1, "cpu": 11.93, "rtx6000": 0.422, "params": 4.8, "flops": 8.1},
            "s": {"size": 640, "map": 44.6, "cpu": 18.07, "rtx6000": 0.525, "params": 8.89, "flops": 14.8},
            "m": {"size": 640, "map": 49.4, "cpu": 45.96, "rtx6000": 1.030, "params": 24.71, "flops": 39.27},
            "l": {"size": 640, "map": 51.5, "cpu": 90.07, "rtx6000": 1.693, "params": 52.3, "flops": 80.23},
            "x": {"size": 640, "map": 52.8, "cpu": 164.19, "rtx6000": 2.439, "params": 94.86, "flops": 141.67},
        },
    },
    "YOLO-NAS": {
        "author": "Shay Aharon, Louis-Dupont, Ofri Masad, Kate Yurkova, Lotem Fridman, Lkdci, Eugene Khvedchenya, Ran Rubin, Natan Bagrov, Borys Tymchenko, Tomer Keren, Alexander Zhilko, and Eran-Deci",
        "org": "Deci AI (acquired by NVIDIA)",
        "date": "2023-05-03",
        "arxiv": None,
        "github": "https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md",
        "docs": "https://docs.ultralytics.com/models/yolo-nas",
        "performance": {
            "s": {"size": 640, "map": 47.5, "cpu": 28.74, "rtx6000": 0.725, "params": 12.2, "flops": 32.8},
            "m": {"size": 640, "map": 51.6, "cpu": 65.10, "rtx6000": 1.065, "params": 31.9, "flops": 88.9},
            "l": {"size": 640, "map": 52.2, "cpu": 85.92, "rtx6000": 1.473, "params": 42.02, "flops": 121.09},
        },
    },
    "FCOS": {
        "author": "Zhi Tian, Chunhua Shen, Hao Chen, and Tong He",
        "org": "The University of Adelaide",
        "date": "2019-04-02",
        "arxiv": "https://arxiv.org/abs/1904.01355",
        "github": "https://github.com/tianzhi0549/FCOS/",
        "docs": "https://github.com/tianzhi0549/FCOS/?tab=readme-ov-file#installation",
        "performance": {
            "R50": {"size": 800, "map": 36.6, "cpu": 142.92, "rtx6000": 1.814, "params": 32.3, "flops": 250.9},
            "R101": {"size": 800, "map": 39.1, "cpu": 194.16, "rtx6000": 2.343, "params": 51.28, "flops": 346.1},
        },
    },
    "SSD": {
        "author": "Wei Liu, Dragomir Anguelov, Dumitru Erhan, Christian Szegedy, Scott Reed, Cheng-Yang Fu, and Alexander C. Berg",
        "org": "University of North Carolina at Chapel Hill",
        "date": "2015-12-08",
        "arxiv": "https://arxiv.org/abs/1512.02325",
        "github": "https://github.com/weiliu89/caffe/tree/ssd",
        "docs": "https://github.com/weiliu89/caffe/tree/ssd?tab=readme-ov-file#installation",
        "performance": {
            "300": {"size": 300, "map": 25.5, "cpu": 36.95, "rtx6000": 0.402, "params": 34.3, "flops": 68.7},
            "512": {"size": 512, "map": 29.5, "cpu": 105.61, "rtx6000": 0.792, "params": 36.0, "flops": 197.3},
        },
    },
    "RTDETRv3": {
        "author": "Shuo Wang, Chunlong Xia, Feng Lv and Yifeng Shi",
        "org": "Baidu",
        "date": "2024-09-13",
        "arxiv": "https://arxiv.org/abs/2409.08475",
        "github": "https://github.com/clxia12/RT-DETRv3",
        "docs": "https://github.com/clxia12/RT-DETRv3/blob/main/README.md",
        "performance": {
            "s": {"size": 640, "map": 48.1, "cpu": 46.35, "rtx6000": 0.772, "params": 20, "flops": 60},  # R18
            "m": {"size": 640, "map": 49.9, "cpu": 65.06, "rtx6000": 1.023, "params": 36, "flops": 100},  # R34
            "l": {"size": 640, "map": 53.4, "cpu": 95.58, "rtx6000": 1.442, "params": 42, "flops": 136},  # R50
        },
    },
    "LWDETR": {
        "author": "Qiang Chen, Xiangbo Su, Xinyu Zhang, Jian Wang, Jiahui Chen, Yunpeng Shen, Chuchu Han, Ziliang Chen, Weixiang Xu, Fanrong Li, Shan Zhang, Kun Yao, Errui Ding, Gang Zhang, and Jingdong Wang",
        "org": "Baidu",
        "date": "2024-06-05",
        "arxiv": "https://arxiv.org/abs/2406.03459",
        "github": "https://github.com/Atten4Vis/LW-DETR",
        "docs": "https://github.com/Atten4Vis/LW-DETR/blob/main/README.md",
        "performance": {
            "t": {"size": 640, "map": 42.6, "cpu": 49.13, "rtx6000": 0.454, "params": 12.1, "flops": 11.2},
            "s": {"size": 640, "map": 48.0, "cpu": 68.25, "rtx6000": 0.597, "params": 14.6, "flops": 16.6},
            "m": {"size": 640, "map": 52.5, "cpu": 109.48, "rtx6000": 0.815, "params": 28.2, "flops": 42.8},
            "l": {"size": 640, "map": 56.1, "cpu": 153.86, "rtx6000": 1.143, "params": 46.8, "flops": 71.6},
            "x": {"size": 640, "map": 58.3, "cpu": 291.91, "rtx6000": 1.861, "params": 118.0, "flops": 174.1},
        },
    },
}  # fmt: skip


def plot_benchmarks():
    """Render the README comparison from the published COCO detection results."""
    from PIL import Image

    from ultralytics.utils import USER_CONFIG_DIR
    from ultralytics.utils.checks import check_file
    from ultralytics.utils.plots import Plots

    colors = {
        "YOLO26": "#0a23a9",
        "YOLO11": "#ff7800",
        "YOLOv10": "#16a34a",
        "YOLOv9": "#ef3846",
        "YOLOv8": "#8b5cf6",
        "YOLOv7": "#946348",
        "YOLOv6-3.0": "#e34fba",
        "YOLOv5": "#808080",
        "PP-YOLOE+": "#b0b516",
        "DAMO-YOLO": "#06b6d4",
        "RTMDet": "#dd9b00",
    }
    chart = Plots(3840, 1680)  # Draw at double resolution for smooth lines and markers.
    url = "https://raw.githubusercontent.com/ultralytics/assets/main/yolo/ultralytics_yolo_logomark_blue_512_512.png"
    logo = Image.open(check_file(url, download_dir=USER_CONFIG_DIR)).convert("RGBA").resize((208, 208), Image.LANCZOS)
    chart.image.paste(logo, (54, 22), logo)
    chart.text(290, 76, "Ultralytics YOLO26", 80, "start", chart.ink)
    chart.text(290, 168, "NVIDIA RTX PRO 6000, TensorRT 11.5 FP16, batch size 1", 52, "start")
    ylim = (35, 60)
    project = chart.axes((300, 280, 3420, 1148), (0, 2.5), ylim, ticks=5, scale=3)
    chart.text(72, 854, "COCO mAP50–95", 66, angle=90)
    chart.text(34, 678, "val", 56, angle=90)
    chart.text(2010, 1600, "GPU latency (ms/image)", 66)

    chart.rect(2590, 796, 1130, 594, chart.grid, 24)
    chart.rect(2593, 799, 1124, 588, "white", 21)
    for i, (name, color) in reversed(list(enumerate(colors.items()))):  # Draw YOLO26 last, above the other curves.
        if i:
            color = Plots.tint(color, 0.53)
        rows = data[name]["performance"]
        sizes, latency, accuracy = zip(*((k, v["rtx6000"], v["map"]) for k, v in rows.items() if v["map"] >= ylim[0]))
        points = project(latency, accuracy)
        width, r = (7, 14) if i else (15, 22)
        chart.line(points, color, width)
        for size, (x, y) in zip(sizes, points):
            chart.draw.ellipse((x - r, y - r, x + r, y + r), color)
            if not i:
                dx, dy, anchor = (24, 94, "start") if size == "n" else (-24, -56, "end")
                chart.text(x + dx, y + dy, f"{name}{size}", 62, anchor, color)

        x, y = 2660 + i // 6 * 525, 862 + i % 6 * 94
        chart.line([(x, y), (x + 112, y)], color, width)
        chart.draw.ellipse((x + 56 - r, y - r, x + 56 + r, y + r), color)
        chart.text(x + 146, y, name, 56, "start", "#333333")
    chart.image.resize((1920, 840), Image.LANCZOS).save("performance-comparison.png", optimize=True)


if __name__ == "__main__":
    import json
    import sys

    if "--plot" in sys.argv:
        plot_benchmarks()
    else:
        with open("model_data.json", "w") as f:
            json.dump(data, f)
