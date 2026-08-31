from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from typing import Tuple, List
from typing import List

from MultiLabelDataset import MultiLabelDataset

def create_data_loaders(
    model_path: str,
    train_path: str,
    val_path: str,
    test_path: str,
    tags_list: List,
    max_length: int = 512,
    train_batch_size: int = 32,
    val_batch_size: int = 64,
    test_batch_size: int = 64
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Create datasets
    train_dataset = MultiLabelDataset(
        train_path,
        tokenizer,
        max_length=max_length,
        tags_list=tags_list
    )
    
    val_dataset = MultiLabelDataset(
        val_path,
        tokenizer,
        max_length=max_length,
        tags_list=tags_list
    )
    
    test_dataset = MultiLabelDataset(
        test_path,
        tokenizer,
        max_length=max_length,
        tags_list=tags_list
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, test_loader