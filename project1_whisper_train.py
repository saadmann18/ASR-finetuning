#!/usr/bin/env python3
"""
Whisper Fine-training Script
Optimized for RTX 5060 Ti
"""

import torch
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
)
from transformers.trainer_seq2seq import Seq2SeqTrainer
from datasets import load_from_disk, concatenate_datasets
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import sys
import evaluate
import numpy as np

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Data collator that will dynamically pad the inputs and labels"""
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split inputs and labels since they have to be of different lengths and need different padding methods
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # If bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch

def normalize_text(text):
    """Normalize text for WER computation"""
    import re
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text

def compute_metrics(pred, processor):
    """Compute WER metric"""
    import jiwer
    
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    
    # Replace -100 with pad token id
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    
    # Decode predictions and labels
    pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
    
    # Normalize text
    pred_str = [normalize_text(text) for text in pred_str]
    label_str = [normalize_text(text) for text in label_str]
    
    # Compute WER
    wer = jiwer.wer(label_str, pred_str)
    
    return {"wer": wer}

def setup_training():
    """Configure training for RTX 5060 Ti"""
    
    # Set TensorBoard logging directory (for transformers 5.0+)
    import os
    os.environ['TENSORBOARD_LOGGING_DIR'] = './logs'
    
    print("\n" + "=" * 60)
    print("WHISPER FINE-TRAINING")
    print("=" * 60)
    
    # Load model
    print("\n1. Loading Whisper-small model...")
    # First load the config to enable Flash Attention 2
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained("openai/whisper-small")
    config.use_flash_attention_2 = True  # Enable Flash Attention 2
    
    # Then load the model with the updated config
    model = WhisperForConditionalGeneration.from_pretrained(
        "openai/whisper-small",
        config=config,
        device_map="auto"
    )
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    
    # Set language and task for German transcription
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(language="german", task="transcribe")
    model.config.suppress_tokens = []
    
    print(f"   Model size: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
    print(f"   Language: German (de)")
    print(f"   Task: Transcribe")
    
    # Load MINDS14 dataset
    print("\n2. Loading MINDS14 dataset...")
    
    # Find the most recent dataset
    import os
    dataset_path = "./data/minds14_small"  # Default
    if os.path.exists("./data/minds14_large"):
        dataset_path = "./data/minds14_large"
    elif os.path.exists("./data/minds14_medium"):
        dataset_path = "./data/minds14_medium"
    elif os.path.exists("./data/minds14_small"):
        dataset_path = "./data/minds14_small"
    elif os.path.exists("./data/minds14_tiny"):
        dataset_path = "./data/minds14_tiny"
    
    print(f"   Loading dataset from: {dataset_path}")
    try:
        dataset = load_from_disk(dataset_path)
        
        # Handle different dataset formats
        if isinstance(dataset, dict) and 'train' in dataset:
            print("   Dataset format: DatasetDict")
            train_dataset = dataset['train']
            eval_dataset = dataset['validation'] if 'validation' in dataset else dataset['test']
        else:
            print("   Dataset format: Dataset")
            # For larger datasets, use a fixed validation split
            if len(dataset) > 100:
                train_eval = dataset.train_test_split(test_size=0.1, seed=42)
                train_dataset = train_eval['train']
                eval_dataset = train_eval['test']
            else:
                # For very small datasets, use 80/20 split
                dataset = dataset.train_test_split(test_size=0.2, seed=42)
                train_dataset = dataset['train']
                eval_dataset = dataset['test']
        
        # Print dataset info
        print(f"   Dataset type: {type(dataset).__name__}")
        print(f"   Train samples: {len(train_dataset)}")
        print(f"   Eval samples: {len(eval_dataset)}")
        
        # Try to print sample info without loading audio
        sample = train_dataset[0]
        print(f"   Sample keys: {list(sample.keys())}")
        if 'transcription' in sample:
            print(f"   Sample text: {sample['transcription'][:100]}...")
        
    except Exception as e:
        print(f"\n❌ Error loading dataset: {str(e)}")
        print("\nTroubleshooting steps:")
        print("1. Check if the dataset exists at ./data/test_dataset")
        print("2. Try running the setup script again: python project1_whisper_setup.py")
        print("3. Check for any error messages during dataset loading")
        raise
    
    # Filter dataset for quality
    print("\nFiltering dataset for quality...")
    def filter_dataset(example):
        """Filter out examples with invalid audio or text"""
        try:
            # Check if audio exists and has valid duration
            audio = example['audio']
            if audio is None or 'array' not in audio:
                return False
            
            audio_array = audio['array']
            sample_rate = audio['sampling_rate']
            duration = len(audio_array) / sample_rate
            
            # Filter by duration (0.5s to 30s)
            if duration < 0.5 or duration > 30.0:
                return False
            
            # Check if transcription exists and is not empty
            transcription = example.get('transcription', '').strip()
            if not transcription or len(transcription) < 2:
                return False
            
            # Check if transcription is not too long (max 448 tokens as rough estimate)
            if len(transcription) > 500:  # Conservative character limit
                return False
            
            return True
        except Exception:
            return False
    
    original_train_size = len(train_dataset)
    original_eval_size = len(eval_dataset)
    
    train_dataset = train_dataset.filter(filter_dataset)
    eval_dataset = eval_dataset.filter(filter_dataset)
    
    print(f"   Training: {original_train_size} → {len(train_dataset)} samples")
    print(f"   Evaluation: {original_eval_size} → {len(eval_dataset)} samples")
    
    # Function to prepare the data for the model
    def prepare_dataset(batch):
        # Get audio data
        audio = batch['audio']
        audio_array = audio['array']
        sample_rate = audio['sampling_rate']
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            import librosa
            audio_array = librosa.resample(
                audio_array, 
                orig_sr=sample_rate, 
                target_sr=16000
            )
            sample_rate = 16000
        
        # Process audio
        input_features = processor(
            audio_array, 
            sampling_rate=sample_rate, 
            return_tensors="pt"
        ).input_features[0]
        
        # Process labels
        labels = processor.tokenizer(batch["transcription"]).input_ids
        
        return {"input_features": input_features, "labels": labels}
    
    # Apply preprocessing with error handling
    print("\nPreprocessing dataset...")
    
    def safe_map(dataset, **kwargs):
        try:
            return dataset.map(**kwargs)
        except Exception as e:
            print(f"Error in map: {str(e)}")
            # Try with batched=False if batched=True fails
            if 'batched' in kwargs and kwargs['batched']:
                print("Trying with batched=False...")
                kwargs['batched'] = False
                return dataset.map(**kwargs)
            raise
    
    # Process training data
    print("Processing training data...")
    train_dataset = safe_map(
        train_dataset,
        function=prepare_dataset,
        remove_columns=train_dataset.column_names,
        num_proc=1,  # Use single process for stability
        batched=False  # Process one example at a time
    )
    
    # Process evaluation data
    print("Processing evaluation data...")
    eval_dataset = safe_map(
        eval_dataset,
        function=prepare_dataset,
        remove_columns=eval_dataset.column_names,
        num_proc=1,
        batched=False
    )
    
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Evaluation samples: {len(eval_dataset)}")
    
    # Training arguments - automatically adjust based on dataset size
    dataset_size = len(train_dataset)
    
    # Adjust batch size and gradient accumulation based on dataset size
    if dataset_size > 400:  # Large dataset
        batch_size = 4
        gradient_accumulation_steps = 2
        learning_rate = 2e-5  # Standard for Whisper fine-tuning
        num_epochs = 8
        warmup_steps = 50
    elif dataset_size > 100:  # Medium dataset (100-400 samples)
        batch_size = 4
        gradient_accumulation_steps = 1
        learning_rate = 1.5e-5  # Moderate for medium datasets
        num_epochs = 10
        warmup_steps = 35
    else:  # Small or tiny dataset
        batch_size = 2
        gradient_accumulation_steps = 2
        learning_rate = 1e-5  # Conservative for small datasets
        num_epochs = 15
        warmup_steps = 25
        
    print(f"\n3. Configuring training for {dataset_size} samples...")
    print(f"   Batch size: {batch_size}")
    print(f"   Gradient accumulation steps: {gradient_accumulation_steps}")
    print(f"   Effective batch size: {batch_size * gradient_accumulation_steps}")
    print(f"   Learning rate: {learning_rate}")
    print(f"   Warmup steps: {warmup_steps}")
    print(f"   Training epochs: {num_epochs}")
    
    # Training arguments optimized for RTX 5060 Ti
    print("\n4. Setting up training arguments with TensorBoard logging...")
    training_args = Seq2SeqTrainingArguments(
        output_dir="./whisper_test_tuned",  # Different directory for test runs
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,          # Warmup steps for learning rate
        num_train_epochs=num_epochs,
        eval_strategy="epoch",              # Evaluate at each epoch
        save_strategy="epoch",              # Save checkpoint every epoch
        logging_steps=10,                   # Log every 10 steps
        logging_first_step=True,            # Log first step
        save_total_limit=2,                 # Keep only 2 checkpoints
        weight_decay=0.01,
        push_to_hub=False,
        fp16=False,                         # Let BF16 handle precision
        bf16=torch.cuda.is_bf16_supported(),  # Use BF16 if available
        gradient_checkpointing=False,       # Disabled when using Flash Attention 2
        max_grad_norm=1.0,                  # Gradient clipping for stability
        report_to=["tensorboard"],          # Enable TensorBoard logging
        generation_max_length=448,          # Full Whisper context
        predict_with_generate=True,         # Generate predictions for WER
        seed=42,
        load_best_model_at_end=True,        # Load best model at the end
        metric_for_best_model="wer",        # Use WER for model selection
        greater_is_better=False,            # Lower WER is better
        group_by_length=True,               # Group samples by length to reduce padding
    )
    
    total_steps = (len(train_dataset) * training_args.num_train_epochs) / (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)
    print(f"\n4. Training Configuration:")
    print(f"   Batch size: {training_args.per_device_train_batch_size}")
    print(f"   Effective batch: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"   Mixed precision: {'BF16' if training_args.bf16 else 'FP16'}")
    print(f"   Gradient checkpointing: {'Enabled' if training_args.gradient_checkpointing else 'Disabled'}")
    print(f"   Total training steps: ~{int(total_steps)}")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Evaluation samples: {len(eval_dataset)}")
    # Estimate training time
    minutes = (len(train_dataset) * training_args.num_train_epochs) / 100
    if minutes < 2:
        time_estimate = "Less than 2 minutes"
    elif minutes < 60:
        time_estimate = f"~{int(minutes)} minutes"
    else:
        hours = minutes / 60
        time_estimate = f"~{hours:.1f} hours"
    
    print(f"   Estimated training time: {time_estimate}")
    
    # Create data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    
    # Create compute_metrics function with processor bound
    def compute_metrics_fn(pred):
        return compute_metrics(pred, processor)
    
    # Create trainer
    print("\n5. Creating trainer...")
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor,  # For transformers 5.0
        compute_metrics=compute_metrics_fn,  # Add WER computation
    )
    
    print("✓ Trainer created")
    print("✓ TensorBoard logging enabled at ./logs")
    print("✓ WER metric computation enabled")
    
    return trainer, model

def train():
    """Run training"""
    print("\n⏱️  STARTING TEST TRAINING...")
    print("   This is a test run with a small dataset")
    print("   Estimated time: 5-15 minutes on RTX 5060 Ti")
    print("   Estimated VRAM usage: 8-10 GB")
    print("   You can monitor GPU with: watch -n 1 nvidia-smi")
    
    trainer, model = setup_training()
    
    try:
        # Start training
        trainer.train()
        
        print("\n✅ TRAINING COMPLETE!")
        print("   Model saved to: ./whisper_test_tuned")
        
        # Save final model
        model.save_pretrained("./whisper_fine_tuned_final")
        print("   Final checkpoint saved")
        
        return True
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        print("   You can resume training later")
        return False
    except RuntimeError as e:
        if "out of memory" in str(e):
            print("\n❌ Out of memory error!")
            print("   Solutions:")
            print("   1. Reduce batch size (currently 8)")
            print("   2. Increase gradient accumulation steps (currently 2)")
            print("   3. Use smaller Whisper model (base instead of small)")
            return False
        raise

if __name__ == "__main__":
    success = train()
    sys.exit(0 if success else 1)
