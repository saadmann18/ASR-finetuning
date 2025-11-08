"""
Whisper Inference Script
Test the fine-tuned German ASR model
"""

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import librosa
import numpy as np
import sys
import os

def load_model(model_path="./whisper_test_tuned"):
    """Load the fine-tuned Whisper model"""
    print("\n" + "=" * 60)
    print("LOADING FINE-TUNED WHISPER MODEL")
    print("=" * 60)
    
    print(f"\nLoading model from: {model_path}")
    
    try:
        # Check if model_path is a checkpoint directory
        if os.path.exists(model_path) and os.path.isdir(model_path):
            # Look for checkpoint directories
            checkpoints = [d for d in os.listdir(model_path) if d.startswith('checkpoint-')]
            if checkpoints:
                # Use the latest checkpoint (highest number)
                checkpoint_nums = [int(cp.split('-')[1]) for cp in checkpoints]
                latest_checkpoint = f"checkpoint-{max(checkpoint_nums)}"
                model_path = os.path.join(model_path, latest_checkpoint)
                print(f"   Using checkpoint: {latest_checkpoint}")
        
        # Load model and processor
        model = WhisperForConditionalGeneration.from_pretrained(model_path)
        processor = WhisperProcessor.from_pretrained("openai/whisper-small")
        
        # Move model to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()
        
        print(f"✓ Model loaded successfully")
        print(f"✓ Device: {device}")
        print(f"✓ Model size: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")
        
        return model, processor, device
        
    except Exception as e:
        print(f"\n❌ Failed to load model: {e}")
        print("\nMake sure you have trained the model first:")
        print("  python project1_whisper_train.py")
        sys.exit(1)

def transcribe_audio(audio_path, model, processor, device):
    """Transcribe a single audio file"""
    print(f"\n📁 Processing: {audio_path}")
    
    try:
        # Load audio file
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        print(f"   Audio duration: {len(audio) / sr:.2f} seconds")
        print(f"   Sample rate: {sr} Hz")
        
        # Process audio
        input_features = processor(
            audio, 
            sampling_rate=16000, 
            return_tensors="pt"
        ).input_features
        
        # Move to device
        input_features = input_features.to(device)
        
        # Generate transcription with better parameters
        print("   Transcribing...")
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                max_length=448,
                num_beams=5,
                temperature=0.0,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3
            )
        
        # Decode transcription
        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        return transcription
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

def transcribe_batch(audio_files, model, processor, device):
    """Transcribe multiple audio files"""
    print("\n" + "=" * 60)
    print(f"BATCH TRANSCRIPTION ({len(audio_files)} files)")
    print("=" * 60)
    
    results = []
    
    for i, audio_path in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}]")
        transcription = transcribe_audio(audio_path, model, processor, device)
        
        if transcription:
            results.append({
                'file': audio_path,
                'transcription': transcription
            })
            print(f"   ✓ Transcription: {transcription}")
        else:
            results.append({
                'file': audio_path,
                'transcription': None
            })
    
    return results

def test_with_dataset_samples(model, processor, device, num_samples=5):
    """Test the model with samples from the training dataset"""
    print("\n" + "=" * 60)
    print("TESTING WITH DATASET SAMPLES")
    print("=" * 60)
    
    try:
        from datasets import load_from_disk
        
        # Find the dataset
        dataset_path = None
        for size in ['large', 'medium', 'small', 'tiny']:
            path = f"./data/minds14_{size}"
            if os.path.exists(path):
                dataset_path = path
                break
        
        if not dataset_path:
            print("\n⚠️  No dataset found. Please run project1_whisper_setup.py first.")
            return
        
        print(f"\nLoading dataset from: {dataset_path}")
        dataset = load_from_disk(dataset_path)
        
        # Get random samples
        import random
        indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
        
        print(f"\nTesting on {len(indices)} random samples...\n")
        
        results = []
        for i, idx in enumerate(indices, 1):
            sample = dataset[idx]
            
            print(f"[Sample {i}/{len(indices)}]")
            print(f"   Ground truth: {sample['transcription']}")
            
            # Get audio
            audio = sample['audio']['array']
            sr = sample['audio']['sampling_rate']
            
            # Resample if needed
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            
            # Process audio
            input_features = processor(
                audio, 
                sampling_rate=16000, 
                return_tensors="pt"
            ).input_features.to(device)
            
            # Generate transcription with better parameters
            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features,
                    max_length=448,
                    num_beams=5,
                    temperature=0.0,
                    do_sample=False,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3
                )
            
            transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            print(f"   Prediction:   {transcription}")
            
            # Calculate simple word accuracy
            ground_truth_words = sample['transcription'].lower().split()
            predicted_words = transcription.lower().split()
            
            # Simple word overlap metric
            common_words = set(ground_truth_words) & set(predicted_words)
            if ground_truth_words:
                accuracy = len(common_words) / len(ground_truth_words) * 100
                print(f"   Word overlap: {accuracy:.1f}%")
            
            results.append({
                'ground_truth': sample['transcription'],
                'prediction': transcription
            })
            print()
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error testing with dataset: {e}")
        import traceback
        traceback.print_exc()
        return None

def interactive_mode(model, processor, device):
    """Interactive mode for transcribing audio files"""
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("\nEnter audio file paths to transcribe (or 'quit' to exit)")
    print("You can also enter 'test' to test with dataset samples\n")
    
    while True:
        audio_path = input("Audio file path: ").strip()
        
        if audio_path.lower() in ['quit', 'exit', 'q']:
            print("\nExiting...")
            break
        
        if audio_path.lower() == 'test':
            test_with_dataset_samples(model, processor, device)
            continue
        
        if not audio_path:
            continue
        
        if not os.path.exists(audio_path):
            print(f"❌ File not found: {audio_path}")
            continue
        
        transcription = transcribe_audio(audio_path, model, processor, device)
        if transcription:
            print(f"\n✓ Transcription: {transcription}\n")

def main():
    """Main function"""
    print("\n" + "=" * 60)
    print("WHISPER GERMAN ASR - INFERENCE")
    print("Fine-tuned model for German speech recognition")
    print("=" * 60)
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Transcribe German audio with fine-tuned Whisper")
    parser.add_argument('--model', type=str, default='./whisper_test_tuned',
                        help='Path to fine-tuned model')
    parser.add_argument('--audio', type=str, nargs='+',
                        help='Audio file(s) to transcribe')
    parser.add_argument('--test', action='store_true',
                        help='Test with dataset samples')
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='Interactive mode')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Number of samples to test (default: 5)')
    
    args = parser.parse_args()
    
    # Load model
    model, processor, device = load_model(args.model)
    
    # Run appropriate mode
    if args.test:
        # Test with dataset samples
        test_with_dataset_samples(model, processor, device, args.num_samples)
    
    elif args.audio:
        # Transcribe provided audio files
        results = transcribe_batch(args.audio, model, processor, device)
        
        # Print summary
        print("\n" + "=" * 60)
        print("TRANSCRIPTION SUMMARY")
        print("=" * 60)
        for result in results:
            print(f"\n📁 {result['file']}")
            print(f"   {result['transcription']}")
    
    elif args.interactive:
        # Interactive mode
        interactive_mode(model, processor, device)
    
    else:
        # Default: test with dataset samples
        print("\nNo arguments provided. Running test mode...")
        print("Use --help to see available options\n")
        test_with_dataset_samples(model, processor, device, args.num_samples)
    
    print("\n" + "=" * 60)
    print("✅ INFERENCE COMPLETE")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
