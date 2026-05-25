import torch
from torch.optim import AdamW
from tqdm import tqdm
from seqeval.metrics import precision_score, recall_score, f1_score
from src.mlops.experiment import ExperimentTracker
import numpy as np

class NERTrainer:
    def __init__(self, model, train_dataloader, learning_rate=2e-5, device="cpu", tracker=None):
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.device = device
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        self.tracker = tracker or ExperimentTracker()
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_dataloader, desc="Training")
        
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                labels=labels
            )
            
            loss = outputs.loss
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        avg_loss = total_loss / len(self.train_dataloader)
        return avg_loss
        
    def train(self, epochs: int):
        print(f"Starting training for {epochs} epochs on {self.device}...")
        
        with self.tracker.start_run():
            self.tracker.log_params({"epochs": epochs, "learning_rate": self.optimizer.param_groups[0]['lr']})
            
            for epoch in range(epochs):
                print(f"Epoch {epoch+1}/{epochs}")
                avg_loss = self.train_epoch()
                print(f"Average Loss: {avg_loss:.4f}\n")
                
                self.tracker.log_metric("train_loss", avg_loss, step=epoch)
                
                # In a full implementation, we would evaluate on a validation set here using seqeval
                # true_predictions, true_labels = self.evaluate(val_dataloader)
                # f1 = f1_score(true_labels, true_predictions)
                # self.tracker.log_metric("val_f1", f1, step=epoch)
