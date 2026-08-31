import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from typing import Dict
import os
import time
import logging
from trainer import Trainer

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def train(model: nn.Module,
          train_loader: DataLoader,
          val_loader: DataLoader,
          num_epochs: int = 10,
          device: str = "cuda",
          save_path: str = "./models/best_model.pt",
          learning_rate: float = 1e-4,
          weight_decay: float = 1e-5,
          prediction_threshold: float=0.5
    ) -> Trainer:
    
    trainer = Trainer(model, device=device, save_path=save_path)
    
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    logger.info("\n" + "="*80)
    logger.info("Starting Training")
    logger.info("="*80)
    
    for epoch in range(1, num_epochs + 1):
        logger.info(f"\n{'='*80}")
        logger.info(f"Epoch {epoch}/{num_epochs}")
        logger.info(f"{'='*80}")
        
        # Train
        train_loss = trainer.train_epoch(train_loader, optimizer)
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        val_metrics = trainer.evaluate(val_loader, 
                                       threshold=prediction_threshold,
                                       )
        
        logger.info(f"Val Loss: {val_metrics['loss']:.4f}")
        logger.info(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        logger.info(f"Val Micro F1: {val_metrics['micro_f1']:.4f}")
        logger.info(f"Val Exact Match: {val_metrics['exact_match']:.4f}")
        
        # Save best model
        if val_metrics['macro_f1'] > trainer.best_f1:
            trainer.best_f1 = val_metrics['macro_f1']
            trainer.save_model()
            trainer.patience_counter = 0
            logger.info("Best model saved!")
        else:
            trainer.patience_counter += 1
            logger.info(f"Patience: {trainer.patience_counter}")
    
    logger.info("\n" + "="*80)
    logger.info("Training completed!")
    logger.info("="*80)
    
    return trainer