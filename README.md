# Human Action Recognition

![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![CMake](https://img.shields.io/badge/Build-CMake-064F8C?logo=cmake&logoColor=white)
![Accuracy](https://img.shields.io/badge/LOSO%20Accuracy-75%25-238636)

A classical computer vision system for **human action recognition and person localization** in grayscale image sequences, implemented in C++ with OpenCV.

The system combines motion-based segmentation, handcrafted spatial and temporal features, dense optical flow, and hierarchical Random Forest classification. It predicts one action label per sequence and estimates a bounding box for the subject in each frame, without relying on an end-to-end deep learning classifier.

Developed by **Matteo Gidoni** as a Computer Vision final project (September 2026).

## Project Report

[Read the full project report](Human_Action_Recognition_Project.pdf)

## Results at a glance

| Metric | Result |
| :--- | ---: |
| Classification accuracy (LOSO) | **75.0%** |
| Correct predictions | **54 / 72** |
| Mean bounding-box IoU at frame 20 | **0.745** |
| Action classes | 6 |
| Test subjects | 3 |

## Overview

The supported actions are divided into two groups:

| Stationary actions | Locomotion actions |
| :--- | :--- |
| Boxing | Jogging |
| Handclapping | Running |
| Handwaving | Walking |

The pipeline is designed to capture both global displacement and local body motion.

```mermaid
flowchart TD
    A[Input image sequence] --> B[MOG2 and morphological filtering]
    B --> C{At least 80% empty masks?}
    C -->|No| D[Motion-guided GrabCut]
    C -->|Yes| E[MediaPipe pose landmarks and ROI]
    E --> F[ROI-guided GrabCut]
    D --> G[Mask refinement]
    F --> G
    G --> H[Frame-wise bounding boxes]
    H --> I[Sequence-level feature extraction]
    I --> J{Motion energy > 0.04?}
    J -->|Yes| K[Locomotion Random Forest]
    J -->|No| L[Static Random Forest]
    K --> M[Predicted action label]
    L --> M
```

### Methodology

- **Foreground segmentation:** MOG2 background subtraction, shadow filtering and a 3×3 morphological kernel produce motion masks. GrabCut uses these masks to recover a more complete body silhouette, with a more conservative initialization when excessive foreground is detected.
- **Optional pose-based fallback:** MediaPipe Pose Landmarker estimates a person-centered ROI when at least 80% of motion masks are empty. This ROI guides GrabCut rather than replacing it with a pose-based mask.
- **Mask refinement and localization:** residual shadow removal, tiny-mask suppression and temporal filling improve the foreground representation. Frame-wise bounding boxes preserve temporal alignment.
- **Feature extraction:** bounding-box geometry, normalized trajectories, regional motion statistics and Farnebäck dense optical flow are aggregated into one fixed-dimensional vector per sequence.
- **Hierarchical classification:** a motion-energy threshold of 0.04 selects one of two Random Forest models, each trained on a task-specific feature subset.

## Getting started

### Requirements

- C++17-compatible compiler
- CMake
- OpenCV development libraries (including the `ml` module)
- Python 3, MediaPipe and Python OpenCV for the optional pose-based fallback

On Ubuntu/Debian, the core C++ dependencies can be installed with:

```bash
sudo apt update
sudo apt install build-essential cmake libopencv-dev
```

### 1. Clone the repository

```bash
git clone https://github.com/matte-12/ActionRecognition.git
cd ActionRecognition
```

### 2. Prepare the dataset

The project uses a balanced subset of the KTH Action Recognition Dataset:

- 72 sequences from three subjects (`person01`, `person02`, `person03`)
- Six action classes, with 12 sequences per class
- Four acquisition variants (`d1`–`d4`) per subject and action
- 40 consecutive frames per sequence
- Ground-truth bounding-box annotation for frame 20

The dataset is distributed separately due to the submission size limit.

**[Download the project dataset (Google Drive)](https://drive.google.com/drive/folders/13tP1OnK2clin47TbCLNlUzBvLhoLGaER)**

Create `local_sequences/` in the project root and copy the individual sequence directories into it. Preserve all frames and annotation files. If the downloaded dataset groups sequences under directories such as `sequences/running/` or `sequences/walking/`, copy the sequence directories themselves, not the action-specific parent directories.

Expected layout:

```text
ActionRecognition/
├── CMakeLists.txt
├── local_sequences/
│   ├── person01_boxing_d1/
│   ├── person01_handclapping_d1/
│   ├── person01_running_d1/
│   ├── ...
│   └── person03_walking_d4/
└── results/                  # Output directory
```

### 3. Set up the MediaPipe fallback (optional)

The standard segmentation path uses classical computer vision. To enable the pose-based fallback, install the Python dependencies in the environment used by the C++ application:

```bash
python3 -m pip install mediapipe opencv-python
```

Download the official [Pose Landmarker Lite model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) and ensure `pose_landmarker_lite.task` and `mp_roi.py` are available at the paths expected by the C++ fallback. For the relative paths used during development, place both in the project root and run the executable from that directory.

See the [MediaPipe documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) for platform and Python compatibility requirements. On Windows, ensure the Python command invoked by the fallback is available in your environment.

### 4. Build and run

From the project root:

```bash
cmake -S . -B build
cmake --build build
```

**Linux / Virtual Lab**

```bash
./build/ActionRecognition local_sequences results
```

**Windows (PowerShell, single-config build)**

```powershell
.\build\ActionRecognition.exe local_sequences results
```

For multi-config generators, the executable may instead be under `build/Debug/` or `build/Release/`. Ensure the OpenCV runtime libraries are available on your `PATH`.

The first argument identifies the input dataset directory; the second identifies the output directory.

## Evaluation

The system is evaluated using **Leave-One-Subject-Out (LOSO)** cross-validation. Each fold trains on 48 sequences from two subjects and tests on 24 sequences from the remaining subject. All 72 sequences are evaluated exactly once as held-out samples.

### Class-wise performance

| Action | Precision | Recall | F1-score |
| :--- | ---: | ---: | ---: |
| Boxing | 1.000 | 0.833 | 0.909 |
| Handclapping | 0.800 | 1.000 | 0.889 |
| Handwaving | 1.000 | 0.917 | 0.957 |
| Jogging | 0.429 | 0.500 | 0.462 |
| Running | 0.600 | 0.500 | 0.545 |
| Walking | 0.750 | 0.750 | 0.750 |

### Confusion matrix

Rows represent ground-truth classes; columns represent predictions.

| True / Predicted | Boxing | Handclapping | Handwaving | Jogging | Running | Walking |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Boxing | **10** | 2 | 0 | 0 | 0 | 0 |
| Handclapping | 0 | **12** | 0 | 0 | 0 | 0 |
| Handwaving | 0 | 1 | **11** | 0 | 0 | 0 |
| Jogging | 0 | 0 | 0 | **6** | 4 | 2 |
| Running | 0 | 0 | 0 | 5 | **6** | 1 |
| Walking | 0 | 0 | 0 | 3 | 0 | **9** |

### Subject-independent performance

| Held-out subject | Correct / Total | Accuracy |
| :--- | ---: | ---: |
| person01 | 19 / 24 | 79.2% |
| person02 | 16 / 24 | 66.7% |
| person03 | 19 / 24 | 79.2% |

Stationary actions are recognized particularly well. Most errors occur between jogging and running, which exhibit similar motion patterns. No cross-group classification errors appear in the reported final confusion matrix.

### Design trade-offs

| Configuration | Accuracy | Mean IoU (frame 20) |
| :--- | ---: | ---: |
| **Final configuration (3×3 + GrabCut)** | **75.0%** | **0.745** |
| 5×5 kernel with MediaPipe fallback | ≈68% | 0.684 |
| Motion-mask return in problematic GrabCut cases | 79.2% | ≈0.690 |

Larger morphological kernels can remove shadow-related noise but also suppress weak motion in stationary actions, increasing fallback usage and computational cost. The final configuration prioritizes a balance between recognition and localization rather than classification accuracy alone.

## Outputs

The application generates annotated frames with predicted bounding boxes and sequence-level action labels, together with quantitative evaluation results. The project report includes the methodology, experimental comparisons, classification metrics, confusion matrix and per-sequence qualitative and quantitative examples in its appendix.

## Limitations and future work

- Improve discrimination between jogging and running through more robust gait-periodicity descriptors, such as autocorrelation or Fourier analysis.
- Reduce sensitivity to cast shadows, illumination changes and inter-subject variability.
- Investigate adaptive morphological kernel selection to preserve weak motion while suppressing noise.
- Evaluate localization across entire sequences when frame-wise ground-truth annotations become available. The reported IoU currently measures only frame 20.

## References

- [KTH Action Recognition Dataset](https://www.csc.kth.se/cvap/actions/)
- Z. Zivkovic, *Improved Adaptive Gaussian Mixture Model for Background Subtraction*, 2004.
- C. Rother, V. Kolmogorov and A. Blake, *GrabCut: Interactive Foreground Extraction Using Iterated Graph Cuts*, 2004.
- G. Farnebäck, *Two-Frame Motion Estimation Based on Polynomial Expansion*, 2003.
- L. Breiman, *Random Forests*, 2001.
- C. Lugaresi et al., *MediaPipe: A Framework for Building Perception Pipelines*, 2019.
- V. Bazarevsky et al., *BlazePose: On-device Real-time Body Pose Tracking*, 2020.

## Author

**Matteo Gidoni** — Computer Vision final project, September 2026.

GitHub: [matte-12](https://github.com/matte-12)
