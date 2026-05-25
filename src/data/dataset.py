import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any, Union
import pandas as pd
from .labelers.bio_labeler import BIOLabeler

class NERDataset(Dataset):
    def __init__(self, data: Union[List[Dict[str, Any]], str], tokenizer, label_map: Dict[str, int]):
        if isinstance(data, str):
            df = pd.read_parquet(data)
            self.data = df.to_dict('records')
        else:
            self.data = data
            
        self.labeler = BIOLabeler(tokenizer, label_map)
        
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        
        spans = item["spans"]
        if hasattr(spans, "tolist"):
            spans = spans.tolist()
            
        labels, tokenized = self.labeler.align_labels(text, spans)
        
        return {
            "input_ids": torch.tensor(tokenized["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(tokenized["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }

def ner_collate_fn(batch):
    """Pad batch tensors to max length in the batch."""
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]
    
    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
    # Use -100 for ignore_index in CrossEntropyLoss
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }
