import os
import pandas as pd
from pathlib import Path
from src.data.generators.faker_generator import FakerNERGenerator
from src.mlops.data_version import DataVersionControl
from src.data.validation.suites import DataValidator
from src.data.dataset import NERDataset, ner_collate_fn
from src.models.bert_ner import BaselineNERModel
from src.training.trainer import NERTrainer
from src.data.taxonomy import Taxonomy
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch

def run_generation_step(volume: int, output_path: str) -> str:
    print(f"Generating {volume} synthetic samples...")
    generator = FakerNERGenerator()
    data = generator.generate(volume=volume)

    # Ensure a unique output filename – if the file already exists, append a numeric suffix
    from pathlib import Path
    import os
    output_file = Path(output_path)
    if output_file.suffix == "":
        # If caller omitted extension, default to .parquet
        output_file = output_file.with_suffix('.parquet')
    # Append timestamp to filename
    from datetime import datetime
    timestamp = datetime.now().strftime("%d_%m_%Y_%H%M%S")
    output_file = output_file.with_name(f"{output_file.stem}_{timestamp}{output_file.suffix}")
    # Ensure uniqueness if file already exists
    counter = 1
    unique_path = output_file
    while unique_path.exists():
        unique_path = output_file.with_name(f"{output_file.stem}_{counter}{output_file.suffix}")
        counter += 1
    # Save to Parquet (raw output)
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(unique_path), exist_ok=True)
    df.to_parquet(str(unique_path), engine="pyarrow")
    print(f"Saved generated data to {unique_path}")

    # ---------- Create BIO‑tag version ----------
    # Simple whitespace tokenization; assign B-/I- tags based on spans
    bio_records = []
    for entry in data:
        text = entry["text"]
        tokens = text.split()
        tags = ["O"] * len(tokens)
        for span in entry.get("spans", []):
            label = span["label"]
            # Determine token indices covered by the span using character offsets
            span_start = span["start"]
            span_end = span["end"]
            # Find token boundaries
            char_idx = 0
            for i, token in enumerate(tokens):
                token_start = text.find(token, char_idx)
                token_end = token_start + len(token)
                if token_start >= span_start and token_end <= span_end:
                    tags[i] = f"B-{label}" if token_start == span_start else f"I-{label}"
                char_idx = token_end
        bio_records.append({"text": text, "bio_tags": " ".join(tags)})
    bio_df = pd.DataFrame(bio_records)
    # Save BIO version to bio folder
    bio_dir = Path("data/bio")
    bio_dir.mkdir(parents=True, exist_ok=True)
    bio_path = bio_dir / unique_path.name
    bio_df.to_parquet(str(bio_path), engine="pyarrow")
    print(f"Saved BIO‑tag data to {bio_path}")



    # DVC – track the newly created file
    dvc = DataVersionControl()
    dvc.init_dvc()
    dvc.add_data(str(unique_path))
    dvc.commit("Added new synthetic data chunk via generator")

    return str(unique_path)

def run_validation_step(data_path: str) -> str:
    print(f"Validating {data_path}...")
    validator = DataValidator(data_path)
    validator.validate()
    print("Validation passed.")
    return data_path

def run_training_step(data_path: str, model_name: str, epochs: int):
    print("Setting up dataset and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    taxonomy = Taxonomy()
    label_map = taxonomy.get_label_map()
    
    dataset = NERDataset(data_path, tokenizer, label_map)
    dataloader = DataLoader(dataset, batch_size=4, collate_fn=ner_collate_fn, shuffle=True)
    
    print("Initializing model...")
    model = BaselineNERModel(model_name, num_labels=len(label_map))
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = NERTrainer(model, dataloader, learning_rate=5e-5, device=device)
    
    trainer.train(epochs=epochs)
    print("Training completed successfully!")
