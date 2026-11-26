# SmartAOI

[Tiếng Việt](README_VI.md)

SmartAOI is a desktop prototype of an automated optical inspection (AOI) station for printed circuit boards and surface-mount assembly. It shows how a board image becomes a traceable quality decision, from acquisition and inspection to a station result, a database record, and operator review.

The default demo runs a **simulated camera, conveyor, and Modbus TCP PLC** using public PCB images and synthetic good-board variants. The PySide6 interface and CLI drive the same inspection and persistence services.

![SmartAOI live inspection displaying a simulated DeepPCB unit and its defect overlays](assets/screenshots/02_live_en.png)

## Quick start

On Linux with Bash and Python 3.11 or 3.12, use the CPU-only PyTorch build for the demo or omit `--cpu-only` to use the default package index selection.

```bash
git clone https://github.com/hana200804/SmartAOI.git
cd SmartAOI
bash scripts/setup.sh --cpu-only
.venv/bin/python -m app.cli demo --line deeppcb --units 5
.venv/bin/python -m app.gui.main --lang en
```

Setup creates `.venv`, installs the GUI, ML, OCR, and test dependencies, downloads DeepPCB and the VisA PCB subset, builds the demo, and runs the tests. Add `--skip-visa` for the DeepPCB demo alone, or `--fit-patchcore` to build the model for the VisA demo. In the GUI, open **Live inspection**, select **DeepPCB · Bare PCB**, and click **Start**. [Installation and clean-clone verification](docs/INSTALL.md) · [Operator guide](docs/USER_GUIDE.md)

## Status and measured results

| Capability | Evidence and scope |
| --- | --- |
| Simulated station and operator workflow | The CLI and GUI use a simulated camera, conveyor, and PLC. Inspection records carry the simulation flag. The HMI shows the verdict, evidence, serial history, review notes, and report exports. [Clean-clone smoke run](docs/INSTALL.md#xác-minh-trên-clone-sạch) |
| Golden-sample inspection | On the DeepPCB test split with ORB, class-agnostic box F1 was **92.80%** after matching the annotation box convention for scoring and **6.21%** with tight predicted boxes. The synthetic good-board check rejected **3 of 100** images. JSON keys `test.orb.convention_matched.class_agnostic.f1`, `test.orb.strict.class_agnostic.f1`, and `synthetic_good_false_rejects`. [JSON](evaluation/reports/golden_deeppcb.json) · [Protocol](docs/reports/GOLDEN_EVAL.md) |
| Anomaly detection | PatchCore with ResNet-18 reached **0.9309 image AUROC** on the VisA PCB1 test split. PaDiM and the classical baseline are also evaluated. JSON key `results[0].image_auroc` in the anomaly report. [JSON](evaluation/reports/anomaly_visa.json) · [Comparison](docs/reports/CLASSICAL_VS_DL.md) |
| YOLO and ONNX | Full 120-epoch training on a Kaggle T4 (YOLO11n, YOLOv8n, YOLO11s; `official` and `group_holdout` splits). YOLO11n `official` ONNX reached **0.9674 mAP@50** on the DeepPCB test split, but at confidence 0.25 it rejected **30.0%** of good templates. With a threshold chosen on the validation split (0.80), good-template false rejects fell to **4.0%** with **2 of 500** defective images escaping, at the cost of box recall dropping to **0.7666**. JSON keys `onnx_inspector.ap.map50`, `onnx_inspector.negative_templates.false_reject_rate`, `test.chosen`. [Eval JSON](evaluation/reports/detection_deeppcb_yolo11n_official.json) · [Threshold JSON](evaluation/reports/detection_threshold_deeppcb_yolo11n_official.json) · [Report](docs/reports/DETECTION_EVAL.md) |
| Detector latency | YOLO11n `official` at 640 px on the development laptop (i5-11400H, RTX 3050 Laptop): total P95 **74.27 ms** with ONNX Runtime CPU FP32 (the deployed inspector path) and **13.94 ms** with PyTorch CUDA FP32. JSON keys `results[*].latency_ms.total.p95` with `backend` and `imgsz`. [JSON](benchmarks/reports/detector_benchmark_yolo11n_official.json) · [Report](docs/reports/DETECTION_EVAL.md) |
| OCR and serial traceability | On synthetic labels, exact match was **80.31%** for QR, **57.50%** for EAN-13, and **89.56%** for OCR serial text. Performance on PCB labels or laser markings remains unmeasured. JSON keys `overall.qr.exact_match_rate`, `overall.barcode.exact_match_rate`, and `overall.ocr.exact_match_rate`. [JSON](evaluation/reports/ocr_synthetic.json) · [OCR guide](docs/OCR.md) |
| Production integration | Physical line validation, GenICam integration, MES/OPC UA, and deployment validation on PostgreSQL remain future work. [Roadmap](ROADMAP.md) |

## How it works

```mermaid
flowchart LR
    PLC["Modbus TCP PLC (simulated)"] -->|Trigger and part ID| Station["Station controller"]
    Station -->|Acquire frame| Camera["Camera adapter (dataset in demo)"]
    Camera --> Pipeline["Inspection pipeline"]
    Recipe["Product recipe and regions of interest"] --> Pipeline
    Pipeline --> Inspectors["Golden sample, YOLO, anomaly detection, OCR"]
    Inspectors --> Decision["Decision engine: PASS / FAIL / REVIEW"]
    Decision --> Store["SQLite and image files: results, audits, and reviews"]
    Store --> HMI["PySide6 HMI and report exports"]
    Store -->|Persisted outcome| Station
    Station -->|Result and acknowledgement| PLC
```

An enabled inspector can return evidence or a system error. The decision engine routes system errors to `REVIEW` or `FAIL` according to the recipe. `REVIEW` keeps the unit pending for operator assessment. The history view keeps the automatic verdict and the operator's review as separate records. [Architecture](docs/ARCHITECTURE.md) · [PLC handshake](docs/PLC_INTERFACE.md)

![SmartAOI history view with filters, an inspection image, and serial lookup](assets/screenshots/04_history_en.png)

## Data and licenses

| Resource | Scope and terms |
| --- | --- |
| DeepPCB | Paired template and test images for bare boards. The upstream repository carries an MIT license and its README describes research use. Many defects were inserted artificially by the dataset authors. [DeepPCB](https://github.com/tangsanli5201/DeepPCB) |
| VisA | The PCB subset provides images and masks for anomaly evaluation on assembled boards. The dataset is distributed under CC BY 4.0. [VisA on AWS Open Data](https://registry.opendata.aws/visa/) |
| SolDef_AI | Solder-joint data referenced by the training workflow. Review the distribution terms for the dataset itself. [Dataset and license notes](docs/DATASETS_AND_LICENSES.md) |
| Code and models | SmartAOI declares MIT in its package metadata. Third-party terms include AGPL-3.0 or commercial licensing for Ultralytics, Apache-2.0 for RapidOCR's bundled PaddleOCR models, and LGPL for PySide6. Check the terms attached to each dependency and set of weights. [License inventory](docs/DATASETS_AND_LICENSES.md) |

Datasets, generated model weights, and local run data live outside version control.

## Project structure

| Path | Role |
| --- | --- |
| `app/` | CLI, Qt HMI, and services that connect acquisition, inspection, and persistence |
| `core/`, `configs/` | Pipeline, decision rules, product recipes, and station configuration |
| `vision/` | Alignment, Golden Sample, YOLO, anomaly detection, and OCR |
| `industrial/` | Camera adapters, Modbus station control, and simulation |
| `database/` | Inspection history, audit records, KPIs, and CSV/Excel exports |
| `evaluation/`, `benchmarks/`, `training/` | Reproducible evaluations, benchmark reports, and training workflows |
| `scripts/`, `tests/`, `docs/` | Setup and data utilities, test suite, and guides |

## Testing and roadmap

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -m gui
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Tests that need local data or weights report skips when those inputs are absent. The next milestones are full detector training and held-out evaluation, followed by validation with actual optics, lighting, and production samples. [Installation evidence](docs/INSTALL.md#xác-minh-trên-clone-sạch) · [Roadmap](ROADMAP.md)

SmartAOI is a research and portfolio prototype. It has no certification for product acceptance or machine safety. Simulated runs are labeled in the interface, logs, and stored inspection records. The project makes no claims about any company's actual manufacturing processes.
