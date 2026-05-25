import torch.nn as nn
from transformers import AutoModelForTokenClassification

class BaselineNERModel(nn.Module):
    def __init__(self, model_name: str, num_labels: int):
        super().__init__()
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name, 
            num_labels=num_labels,
            ignore_mismatched_sizes=True
        )
        
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
