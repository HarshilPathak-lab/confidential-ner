# 🚀 Confidential NER: Project Tracking Board

This board tracks the progress across all milestones, providing a comprehensive overview of the current status, next steps, and enhancements.

| Milestone | Phase / Component | Status | Details & Remarks | Enhancements / Notes |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 0** | Scaffold & Configs | 🟢 DONE | Basic structure, 7 YAML configs, Makefile, CLI entry point. | Migrated to `uv` for 10x faster dependency resolution. |
| **Milestone 1** | Basic Data Generator | 🟢 DONE | Implemented `faker_generator.py` for a small subset (`FIRST_NAME`, `LAST_NAME`, `EMAIL`). | Started with a small, testable subset before scaling. |
| **Milestone 1** | Baseline Model | 🟢 DONE | Implemented PyTorch wrapper for `DistilBERT` in `src/models/bert_ner.py`. | Used `transformers` `AutoModelForTokenClassification`. |
| **Milestone 1** | Training Loop | 🟢 DONE | Basic local training loop in `trainer.py` to overfit on dummy data. | Loss successfully reduced to ~0.11 after 3 epochs! |
| **Milestone 2** | Full Data Generation | ⚪ PENDING | Scale generators to 66 entities, templates, and documents. | Integrate `nlpaug` for robustness. |
| **Milestone 2** | Data Quality (GX) | ⚪ PENDING | Great Expectations suites for schema & BIO consistency. | |
| **Milestone 2** | MLOps Tracking | ⚪ PENDING | Integrate MLflow & DVC for run/data versioning. | Use `mlflow-skinny` for lightweight tracking. |
| **Milestone 2** | Orchestration | ⚪ PENDING | Prefect flows for end-to-end automation. | |
| **Milestone 3** | Advanced Models | ⚪ PENDING | Add `RoBERTa`, `XLM-R`, and Soft-voting Ensemble. | Focus on multilingual support with XLM-R. |
| **Milestone 3** | Model Serving | ⚪ PENDING | Export to ONNX, stand up FastAPI and KServe. | Dynamic quantization for ONNX models to reduce latency. |
| **Milestone 4** | Monitoring | ⚪ PENDING | Evidently (Data Drift) & NannyML (Concept Drift). | |
| **Milestone 4** | Active Learning | ⚪ PENDING | LabelStudio integration for human-in-the-loop. | Use entropy-based uncertainty sampling. |

*Status Legend: 🟢 DONE | 🟡 IN PROGRESS | ⚪ PENDING | 🔴 BLOCKED*
