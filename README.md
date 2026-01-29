# SafeZone: Panoramic Industrial Safety Monitor
## Engineering Design Document

**Target Hardware:** NVIDIA Jetson Orin Nano (Edge)
**Target Stack:** DeepStream 6.3, TAO Toolkit, TensorRT, auto-clustering

---

### 1. System Architecture Design

The "SafeZone" system is designed as a fully edge-resident pipeline on the Jetson Orin Nano to minimize latency for critical safety interlocks.

#### 1.1 Data Flow Architecture
1.  **Ingestion:** Twin RTSP Cameras (1080p @ 30fps) cover the assembly line.
2.  **Surface Transformation (`nvdewarper`):** Incoming fisheye or wide-angle streams are dewarped and projected onto a panoramic surface. 
    *   *Implementation Note provided config uses `tiled-display` for efficient monitoring, but production design uses `gst-nvdewarper` for seamless stitching.*
3.  **DeepStream Pipeline:**
    *   **Muxer:** Batches streams for parallel inference.
    *   **Primary Inference (PGIE):** Object Detection (Person, Forklift, Helmet) using retrained PeopleNet.
    *   **Secondary Inference (SGIE):** Semantic Segmentation for "Walkway" vs "Machine Zone" delineation.
    *   **Tracker (NvDCF):** Assigns unique IDs to track movement over time.
4.  **Logic Engine (Python Probe):** A GstPadProbe taps into the metadata stream (not the video buffer) to perform lightweight geometry checks (Intersection over Union) between tracking boxes and segmentation masks.
5.  **Output:** 
    *   **Immediate:** HDMI OSD (Opencv/EGL) for local operators.
    *   **Analytics:** Metadata sent via Message Broker (Redis/Kafka) to local storage.
    *   **Batch:** Periodic upload of movement logs for unsupervised clustering.

#### 1.2 Edge vs. Cloud Responsibilities
*   **Edge (Jetson):** Real-time inference (detection, safety alerts), immediate visual feedback, video decoding/encoding, and robust tracking.
*   **Cloud (AWS/Azure):** Long-term data aggregation, DBSCAN clustering (for very large datasets > 1 week), Model Retraining (TAO), and Fleet Management (OTA).

#### 1.3 Latency-Sensitive vs. Batch Architecture
*   **Latency-Sensitive (Critical Path):**
    *   **Components:** Object Detection (PGIE), Segmentation (SGIE), Safety Logic Probe, OSD Alert.
    *   **SLA:** Must process within 33ms (30 FPS) to trigger an immediate interlock (e.g., stopping a machine). High priority in `cgroups`.
*   **Batch / Asynchronous Components:**
    *   **Components:** Metadata serialization (JSON), Message Broker Upload, Unsupervised Clustering (DBSCAN).
    *   **Behavior:** These run primarily on the Cloud or as low-priority background threads on Edge. Network glitches do not stop safety checks.

#### 1.4 Failure Handling
*   **Network Failure:** System uses a "Store-and-Forward" mechanism. Metadata is written to a local SQLite buffer or Redis queue. When connectivity is restored, the message broker flushes the queue to the cloud.
*   **Camera Loss:** DeepStream `bus-watch` detects source loss. The pipeline is designed to restart the specific source bin or switch to "Single Camera Mode" without crashing the entire application.
*   **Model Drift:** Confidence distributions for known classes are monitored. If the mean confidence for "Person" drops below 0.65 (baseline 0.85), a "Retrain Required" flag is sent to the cloud dashboard.

#### 1.5 Power, Thermal & Memory Constraints (Orin Nano)
To address the hardware constraints explicitly:
*   **Power Mode:** The system is configured to run in **15W Mode** (`nvpmodel -m 0`) to prevent drawing excess current from the industrial PoE splitter.
*   **Thermals:** We avoid `jetson_clocks` (max frequency) to prevent thermal shutdowns in fanless enclosures. We offload the Primary Inspector to the **DLA (Deep Learning Accelerator)** to reduce GPU heat generation.
*   **Memory (RAM) Limits:** The Orin Nano has 8GB shared memory. Application budget is tight:
    *   **OS/Heads:** 2GB reserved.
    *   **DeepStream Pipeline:** 4GB (Frame Buffers + Models).
    *   **Strategy:** We force **INT8 weights** (4x smaller than FP32) and use `nvstreammux` batching to ensure we never exceed swap limits.

---

### 2. Model & AI Pipeline Design

#### 2.1 Object Detection (Supervised)
*   **Model:** We selected **PeopleNet (ResNet-34 based)** as the backbone.
*   **Why:**
    *   **Hardware Efficiency:** It is natively optimized for NVIDIA DLA (Deep Learning Accelerator), leaving the GPU free for the heavy segmentation task.
    *   **Occlusion Robustness:** We selected PeopleNet because it is pre-trained on the CrowdHuman dataset. This provides superior detection of workers who are partially occluded by machinery, a common failure point for standard COCO-trained models in industrial environments.
*   **Training Strategy (TAO Toolkit):**
    *   Start with the pre-trained PeopleNet (Person, Face, Bag).
    *   Use **Transfer Learning** to add "Forklift" and "Helmet".
    *   **Dataset:** Collect 5,000 site-specific images. Label using CVAT.
    *   **Augmentation:** Use TAO to apply random rotation and lighting jitter to simulate different shifts (day/night).

#### 2.2 Semantic Segmentation
*   **Model:** UNet or SegFormer.
*   **Purpose:** Dynamically identifies safe walking paths vs. dangerous machine operation zones, which can change as equipment moves.

#### 2.3 Unsupervised Learning (Pattern Discovery)
*   **Algorithm:** **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise).
*   **Application:** Analyzes `(x, y)` centroids of workers over 8-hour shifts.
*   **Insight:** Identifies "hotspots" (high density) that deviate from designated walkways, indicating process inefficiencies or safety violations (e.g., workers taking shortcuts through machine zones).

---

### 3. Optimization & Deployment

#### 3.1 Optimization Strategy
1.  **Pruning:** We use TAO to prune the ResNet-34 model, removing 40-60% of weights that contribute minimally to activation, reducing model size by ~2x with <1% accuracy loss.
2.  **Quantization (INT8):** Critical for Orin Nano. We calibrate the model using `tensorrt_calibration` to map FP32 weights to INT8. This provides a ~4x speedup on Tensor Cores compared to FP32.
3.  **DLA Offloading:** The Primary GIE is configured to run on the DLA (`enable-dla=1` in full config), reserving GPU CUDA cores for the Segmentation model and Image Stitching.

#### 3.2 Deployment (Docker & OTA)
*   **Containerization:** The application is packaged as a Docker container based on `nvcr.io/nvidia/deepstream:6.3-triton-multiarch`. This ensures that CUDA/TensorRT versions are consistent across all fleet devices.
*   **Monitoring:** Real-time metrics (FPS, GPU Usage, Thermal status) are tracked via `tegra-stats`. Model Drift is monitored by analyzing the distribution of confidence scores over time; significant drops trigger an alert.
*   **OTA Updates:** We use **NVIDIA Fleet Command**. When a model is retrained (e.g., to detect a new type of helmet), the new `.etlt` file is pushed as a helm chart update. The DeepStream app detects the new model hash on restart and regenerates the engine.

#### 3.3 Assumptions & Constraints
*   **Lighting Conditions:** We assume the assembly line has consistent indoor industrial lighting (>300 lux). Low-light scenarios would require retraining the PeopleNet model with gamma-corrected augmentations.
*   **Camera Calibration:** We assume cameras are static. Any movement of the camera sensors themselves would require re-calibration of the nvdewarper parameters.
*   **Network Availability:** We assume intermittent connectivity. The system is designed to function 100% locally for safety checks, with only reporting requiring an uplink.

---

### 4. Trade-off Analysis

| Decision | Option A | Option B | Selected & Why |
| :--- | :--- | :--- | :--- |
| **Precision** | **FP16** | **INT8** | **INT8.** On Edge devices, memory bandwidth is the bottleneck. INT8 halves memory usage and doubles throughput. The 1-2% mAP drop is acceptable for safety detection (Person is a large object). |
| **Stitching** | **3D Warping (Gst-nvdewarper)** | **2D Tiling (NvMultistreamTiler)** | **2D Tiling (Initial).** 3D Warping is computationally expensive (GPU heavy). For a safety dashboard, a Tiled view offers lower latency (15ms vs 45ms). Warping is optional for high-end visualization. |
| **Compute** | **Cloud Inference** | **Edge Inference** | **Edge Inference.** Safety systems cannot tolerate network latency (RTT > 100ms) or outages. Decisions must be made in <30ms locally. |
| **Platform** | **Raspberry Pi 4 + Coral** | **Jetson Orin Nano** | **Orin Nano.** Pi struggles with decoding 2x 1080p streams + running heavy Segmentation. Jetson has dedicated NVDEC and Tensor Cores required for this multi-model pipeline. |

---

### 5. Implementation Guide (How to Run)

The attached code artifacts demonstrate the core logic:

1.  **`deepstream_app_config.txt`**: The definition of the video pipeline.
    *   *Usage:* `deepstream-app -c deepstream_app_config.txt`
2.  **`safety_analytics_probe.py`**: The "Smart" logic that correlates Detection + Segmentation.
    *   *Usage:* Imported into the Python binding runtime.
3.  **`unsupervised_clustering.py`**: The Data Science component.
    *   *Usage:* `python unsupervised_clustering.py` to generate the heatmaps from the metadata.
4.  **`test_safety_logic.py`**: A mocked unit test to verify safety logic without hardware.
