# Milestone 1 Improvement Areas

During the execution of Milestone 1 (End-to-End Baseline), we successfully built a "Walking Skeleton" to validate data flow, alignment, and basic training. However, to scale to production standards in subsequent milestones, the following modules require specific enhancements:

## 1. Data Generation (`src/data/generators/faker_generator.py`)
1.  **Template Engine Fragility**: The current string replacement logic (`text.replace`) is sequential and fragile. If a generated value coincidentally contains a substring matching another placeholder, it could break alignment. Migrate to a regex-based or token-aware template engine that isolates injection points.
2.  **Hardcoded Values**: Locales and the 3 entity types are currently hardcoded. Refactor to dynamically ingest `configs/entities.yaml` and `configs/data_generation.yaml` to scale to 66 entities and multiple locales.
3.  **Class Imbalance Handling**: Introduce logic to control the distribution and frequency of different entity types, ensuring rare entities (e.g., `GENETIC_DATA`) are generated frequently enough for the model to learn.
4.  **Edge Case Injection**: Inject common real-world errors like typos, missing spaces, and varying capitalization (e.g., all-caps documents) to improve model robustness.
5.  **Multilingual & Contextual Support**: Support localized context, ensuring that locale-specific entities (like German addresses) appear in German sentence templates rather than simply injecting foreign strings into English contexts.

## 2. Label Alignment (`src/data/labelers/bio_labeler.py`)
1.  **Whitespace & Punctuation Edge Cases**: The alignment checks for token overlaps, but complex tokenization around punctuation (e.g., hyphens in phone numbers) can cause off-by-one span errors. Add strict boundary assertion checks and handle trailing whitespace stripping before alignment.
2.  **Sequence Length Limits**: The labeler currently truncates at 512 tokens. Implement a sliding window approach with stride to handle long documents (e.g., medical records) without losing entities at the tail end.
3.  **Multi-token Entity Alignment**: Ensure multi-token entities are strictly labeled `B-` for the first sub-token and `I-` for all subsequent sub-tokens, handling punctuation splits smoothly.
4.  **Alignment Verification**: Add an internal consistency check that reconstructs the text from tokens and verifies an exact match with the original spans, throwing an error if misalignment occurs.
5.  **Cross-Encoder Tokenizer Support**: Abstract the tokenization alignment logic to gracefully support different tokenizer backends (BPE, WordPiece, SentencePiece) uniformly.

## 3. Dataset Handling (`src/data/dataset.py`)
1.  **Memory Inefficiency**: The `NERDataset` currently stores the entire generated list of dictionaries in RAM. For 5 million records, this will cause Out-Of-Memory (OOM) crashes. Transition to HuggingFace `datasets.IterableDataset` or chunked Parquet file loading.
2.  **Dynamic Padding Optimization**: Implement smart batching (grouping sequences by length) rather than padding all batches to the maximum sequence length, saving GPU memory and compute time.
3.  **Data Augmentation On-the-Fly**: Integrate `nlpaug` directly into the Dataset `__getitem__` pipeline for dynamic, stochastic data augmentation rather than doing it purely statically during generation.
4.  **Distributed Training Support**: Add support for PyTorch `DistributedSampler` directly into the dataset instantiation to seamlessly prepare for Distributed Data Parallel (DDP) training.
5.  **Cache Management**: Implement local caching for tokenized datasets to dramatically speed up consecutive training runs using HuggingFace's fingerprinting caching mechanism.

## 4. Modeling (`src/models/bert_ner.py`)
1.  **Static Architecture**: The model is hardcoded to `distilbert-base-uncased`. Refactor to a dynamic factory pattern (`registry.py`) that reads `model.yaml` to instantiate BERT, RoBERTa, or XLM-R on the fly.
2.  **Custom Head Configurations**: Add support for Conditional Random Field (CRF) heads on top of the transformer representations, which often yield higher performance for NER tasks than simple linear classifiers.
3.  **Gradient Checkpointing**: Implement optional gradient checkpointing to save GPU memory during the training of very large models (e.g., XLM-R large), allowing for larger batch sizes.
4.  **Freezing Layers**: Add configuration options to freeze the bottom embedding/attention layers of the transformer, allowing for faster fine-tuning of just the upper layers and classification head.
5.  **Weight Initialization**: Explicitly handle custom weight initialization for the newly added classification head to ensure stable early training dynamics.

## 5. Training Loop (`src/training/trainer.py`)
1.  **Feature Completeness**: The current loop is a bare-bones local PyTorch loop. Integrate Automatic Mixed Precision (AMP), gradient accumulation, seqeval evaluation hooks, early stopping, and periodic checkpoint saving to disk.
2.  **Learning Rate Schedulers**: Implement warm-up steps and cosine annealing LR schedulers instead of using a static learning rate for the entire training cycle.
3.  **Loss Function Alternatives**: Add support for Focal Loss or Class-Balanced Loss to better handle rare entity types, preventing the model from collapsing to predicting only `O` tags.
4.  **Distributed Data Parallel (DDP)**: Add multi-GPU support using PyTorch DDP, replacing the simplistic single-device approach.
5.  **Profiling & Debugging**: Integrate PyTorch Profiler or Weights & Biases trace logging to detect GPU bottlenecks, data loading stalls, and memory leaks.

## 6. CLI Integration (`main.py`)
1.  **Configuration Disconnect**: `cmd_train` currently bypasses the YAML configurations for the sake of the baseline demonstration. Wire `main.py` to fully parse and pass configuration objects to the downstream components.
2.  **Argument Parsing Robustness**: Consider transitioning from standard `argparse` to `typer` or `Hydra` for more robust CLI building, auto-documentation, and deep config overriding capabilities.
3.  **Logging Infrastructure**: Set up a structured logger (like `loguru`) instead of raw `print` statements, supporting file outputs, JSON formatting, and different verbosity levels.
4.  **Graceful Error Handling**: Implement global exception handlers to catch CUDA OOMs or dataset errors, returning meaningful error codes and saving partial state when a crash occurs.
5.  **Dry-Run Mode**: Add a `--dry-run` flag to validate configurations, memory requirements, and dataset paths without actually triggering compute-heavy GPU tasks.
