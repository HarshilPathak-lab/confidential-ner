# Implementation Plan: Milestone 01 - As Executed

This document outlines the exact implementation details of the components delivered during Milestone 1 (End-to-End Baseline).

## 1. Data Layer: Subset Generation & Alignment

### `src/data/generators/faker_generator.py`
- Built the `FakerNERGenerator` inheriting from `DataGenerator`.
- Initialized `Faker` with a default `en_US` locale.
- Hardcoded a subset of 3 entities: `FIRST_NAME`, `LAST_NAME`, and `EMAIL`.
- Implemented a static list of string templates (e.g., `"My name is {FIRST_NAME}..."`).
- Utilized sequential string replacement (`text.replace`) to inject synthetic data into the templates while simultaneously tracking the character `start` and `end` indices to generate ground-truth spans.

### `src/data/labelers/bio_labeler.py`
- Built the `BIOLabeler` class.
- Implemented `align_labels`, which utilizes the HuggingFace tokenizer's `return_offsets_mapping=True` to map character-level spans directly to sub-word tokens.
- Enforced strict BIO (`B-` and `I-`) prefixing by iterating through the token offsets and checking boundary overlaps.

### `src/data/dataset.py`
- Built the PyTorch `NERDataset` inheriting from `torch.utils.data.Dataset`.
- Currently holds the entire generated dictionary array in memory.
- In `__getitem__`, passes the raw text and spans to the `BIOLabeler` to retrieve tensors for `input_ids`, `attention_mask`, and `labels`.
- Built a custom `ner_collate_fn` to dynamically pad sequences (`input_ids` with `0`, `labels` with `-100` for CrossEntropy ignore index).

## 2. Modeling Layer

### `src/models/bert_ner.py`
- Built the `BaselineNERModel` wrapping HuggingFace's `AutoModelForTokenClassification`.
- Hardcoded to instantiate `distilbert-base-uncased` by default.
- Dynamically resizes the classification head based on the `num_labels` passed from the dataset's label map (7 labels for the baseline 3-entity subset + O tag).

## 3. Training Layer

### `src/training/trainer.py`
- Built the `NERTrainer` class.
- Implemented a standard PyTorch training loop (`train_epoch` and `train`).
- Utilizes the `AdamW` optimizer and computes standard CrossEntropy Loss from the HuggingFace model outputs.
- Prints epoch progress and average loss using `tqdm`.

## 4. Integration

### `main.py`
- Updated the `cmd_train` CLI function.
- Dynamically wires the components:
  1. Instantiates `FakerNERGenerator` and generates 100 samples.
  2. Instantiates the HuggingFace tokenizer and `NERDataset`.
  3. Instantiates `BaselineNERModel`.
  4. Wraps them in `NERTrainer` and triggers a 3-epoch local training run on GPU (if available) or CPU.
