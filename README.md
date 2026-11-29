<div align="center">

# Vigilo AI Models (`vigilo-ai-models`)

### Core Computer Vision and Machine Learning Intelligence Engine

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO-Ultralytics-00599C?style=flat-square)](https://github.com/ultralytics/ultralytics)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2+-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![CUDA](https://img.shields.io/badge/CUDA-Hardware%20Accelerated-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)

<br/>

<p align="center">
<b>vigilo-ai-models</b> is the neural vision and predictive intelligence backbone of the Vigilo ecosystem. It contains the model architectures, training datasets, fine-tuning notebooks, spatial feature extraction pipelines, and inference runtimes that power real-time crowd dynamics analysis across edge nodes and cloud servers.
</p>

---

## Multi-Stage AI Vision Pipeline

</div>

<div align="left">

```
                        INPUT VIDEO FRAME
                               │
                               ▼
                    ┌─────────────────────┐
                    │  YOLO26m Pedestrian │
                    │      Detector       │ ──► Fine-Tuned on CrowdHuman
                    └──────────┬──────────┘
                               │
                               ▼
                     Bounding Box Detections
                               │
                               ▼
                    ┌─────────────────────┐
                    │ 21-Feature Density  │
                    │  Extraction Engine  │ ──► Spatial, Geometric & Distance
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    Random Forest    │
                    │   Crowd Classifier  │ ──► Crowd vs. Sparse Flow Probability
                    └──────────┬──────────┘
                               │
          ┌────────────────────┴────────────────────┐
          ▼                                         ▼
┌───────────────────┐                     ┌───────────────────┐
│ 2D Floor Thermal  │                     │ Adaptive Spatial  │
│  Ground Heatmap   │                     │  Cluster Hulls    │
└───────────────────┘                     └───────────────────┘
```

</div>

<div align="center">

---

## Architectural Stages

### Stage 1: Fine-Tuned YOLO26m Pedestrian Detector
Fine-tuned on the dense CrowdHuman benchmark dataset, optimized for severe occlusion, overlapping pedestrians, perspective foreshortening, and low-light surveillance conditions. Outputs high-confidence person bounding boxes with precise spatial coordinates.

<br/>

### Stage 2: 21-Feature Spatial, Geometric, and Density Engine
Extracts a comprehensive 21-dimensional telemetry vector from raw bounding boxes to evaluate structural crowd formation:

</div>

<div align="center">

| Feature Group | Features Extracted | Mathematical Description |
| :---: | :---: | :---: |
| **Count Metrics** | `person_count`, `density_per_megapixel` | Absolute headcount and normalized image area saturation |
| **Bounding Box Geometry** | `mean_bbox_area`, `std_bbox_area`, `median_aspect_ratio` | Perspective scale normalization and pedestrian proximity |
| **Spatial Proximity** | `nearest_neighbor_mean`, `nearest_neighbor_min`, `nearest_neighbor_std` | Euclidean distance between closest pedestrian centroid pairs |
| **Dispersion & Spread** | `centroid_x_spread`, `centroid_y_spread`, `spatial_variance` | Global dispersion vs. localized cluster aggregation |
| **Clustering Indices** | `dense_clusters_count`, `gatherings_count`, `isolated_count` | BFS graph traversal grouping into dense hulls (6+) and huddles (3-5) |

</div>

<div align="center">

<br/>

### Stage 3: Random Forest Crowd Density Classifier
A trained ensemble classifier (`crowd_random_forest_v1.pkl`) operating on the 21-feature vector. Evaluates real-time crowd surge probability (0.0 to 1.0) and classifies the frame into operational risk states:
- **Safe Sparse Flow** (0% - 39%): Normal pedestrian transit.
- **Elevated Density** (40% - 64%): Emerging pedestrian concentration.
- **Chokepoint Bottleneck** (65% - 100%): High-risk crowd surge requiring intervention.

<br/>

### Stage 4: Real-Time Floor Thermal Heatmaps and Spatial Clusters
- **2D Floor Thermal Heatmap**: Estimates pedestrian ground contact points and projects perspective-scaled Gaussian kernels (`COLORMAP_TURBO`, under 1.5ms latency).
- **Adaptive Cluster Hulls**: Identifies high-density clusters (6+ people) as crimson convex hull polygons and gatherings (3-5 people) as royal blue zones.

---

## Inference Execution Interfaces

</div>

<div align="left">

### 1. Static Image Batch Inference (`infer.py`)
Processes single images or directories, running YOLO detection, 21-feature extraction, and Random Forest classification:

```bash
python infer.py --source input/station.jpg --output output/ --conf 0.45
```

### 2. Video Tracking and Spatial Analysis (`infer_video.py`)
Processes video files, local webcams, or RTSP feeds with ByteTrack / BoT-SORT multi-object tracking and visual HUD overlays:

```bash
python infer_video.py --source input/surveillance.mp4 --output output/tracked.mp4 --heatmap --clusters
```

### 3. Live 24/7 CCTV FastAPI Streaming Server (`stream_server.py`)
Full-featured streaming server providing MJPEG video feeds, HUD overlays, and real-time telemetry endpoints:

```bash
python stream_server.py --source 0 --port 8000 --heatmap --clusters
```

### 4. Microservice Model API (`pcp-model-api/app.py`)
Standalone FastAPI inference service exposing REST endpoints for image classification and feature vectors:

```bash
cd pcp-model-api
uvicorn app:app --host 0.0.0.0 --port 7860
```

</div>

<div align="center">

---

## Hardware Inference Benchmarks

| Device / Architecture | Framework | Resolution | Single-Frame Latency | Throughput (FPS) |
| :---: | :---: | :---: | :---: | :---: |
| **Intel Core i5-11400 (CPU)** | OpenVINO / ONNX | 720p (1280x720) | ~45 - 65 ms | 15 - 22 FPS |
| **NVIDIA GTX 1650 (4GB)** | PyTorch CUDA 12.x | 720p (1280x720) | ~18 - 24 ms | 40 - 55 FPS |
| **NVIDIA RTX 3060 (12GB)** | PyTorch CUDA 12.x | 720p (1280x720) | ~9 - 13 ms | 75 - 110 FPS |
| **NVIDIA RTX 4070 (12GB)** | TensorRT 10.x | 720p (1280x720) | ~4 - 7 ms | 140 - 250 FPS |
| **NVIDIA Jetson Orin Nano (8GB)** | TensorRT 10.x | 720p (1280x720) | ~16 - 22 ms | 45 - 60 FPS |

---

## Model Training and Datasets

- **Foundation Dataset**: Trained and validated on the [CrowdHuman Benchmark](https://arxiv.org/abs/1805.00123) (15,000 train images, 4,370 validation images, 470,000 human instances).
- **Feature Extraction Dataset**: Feature vectors extracted to `datasets/crowdhuman_ml_dataset.csv`.
- **Training Notebooks**: Available in `yolo26m_fine_tune_ml_train_code_v1/`:
  - `pedestrian_0_yolo_ft-v1.ipynb`: First-stage YOLO fine-tuning.
  - `pedestrian_1_yolo_ft-v1.ipynb`: Second-stage head fine-tuning and weight consolidation.
  - `pedestrian_ML_train.ipynb`: Random Forest training, hyperparameter optimization, and validation.

---

## Quick Start

### Installation

</div>

<div align="left">

```bash
# 1. Clone repository
git clone git@github.com:kodo-kaze/model.git vigilo-ai-models
cd vigilo-ai-models

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

</div>

<div align="center">

---

Part of the **[Vigilo](https://github.com/vigilo-hq)** ecosystem.

</div>
