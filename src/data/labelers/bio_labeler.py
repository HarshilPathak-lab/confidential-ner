from typing import List, Dict, Any

class BIOLabeler:
    def __init__(self, tokenizer, label_map: Dict[str, int]):
        self.tokenizer = tokenizer
        self.label_map = label_map
        
    def align_labels(self, text: str, spans: List[Dict[str, Any]]) -> List[int]:
        """Align character spans to token labels."""
        tokenized = self.tokenizer(
            text, 
            return_offsets_mapping=True, 
            truncation=True, 
            max_length=512
        )
        
        offsets = tokenized["offset_mapping"]
        labels = [self.label_map["O"]] * len(offsets)
        
        for span in spans:
            span_start = span["start"]
            span_end = span["end"]
            entity_label = span["label"]
            
            b_label = self.label_map[f"B-{entity_label}"]
            i_label = self.label_map[f"I-{entity_label}"]
            
            entity_started = False
            for i, (tok_start, tok_end) in enumerate(offsets):
                # Skip special tokens
                if tok_start == tok_end == 0:
                    continue
                
                # If token falls within the entity span
                if tok_start >= span_start and tok_end <= span_end:
                    if not entity_started:
                        labels[i] = b_label
                        entity_started = True
                    else:
                        labels[i] = i_label
                # Handle cases where token overlaps span boundaries slightly
                elif tok_start < span_end and tok_end > span_start:
                    if not entity_started:
                        labels[i] = b_label
                        entity_started = True
                    else:
                        labels[i] = i_label
                        
        return labels, tokenized
