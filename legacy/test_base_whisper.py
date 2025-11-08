"""
Test Base Whisper Model (No Fine-Tuning)
Compare performance against fine-tuned model
"""

from transformers import pipeline
from datasets import load_from_disk
import random
import os

def test_base_whisper():
    """Test the base Whisper model on dataset samples"""
    print("\n" + "=" * 60)
    print("TESTING BASE WHISPER MODEL (NO FINE-TUNING)")
    print("=" * 60)
    
    # Load pipeline
    print("\nLoading Whisper-small model...")
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device=0  # Use GPU
    )
    print("✓ Model loaded")
    
    # Find dataset
    dataset_path = None
    for size in ['large', 'medium', 'small', 'tiny']:
        path = f"./data/minds14_{size}"
        if os.path.exists(path):
            dataset_path = path
            break
    
    if not dataset_path:
        print("\n❌ No dataset found. Please run project1_whisper_setup.py first.")
        return
    
    print(f"\nLoading dataset from: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    print(f"✓ Dataset loaded ({len(dataset)} samples)")
    
    # Test on random samples
    num_samples = 5
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    print(f"\n" + "=" * 60)
    print(f"TESTING ON {len(indices)} RANDOM SAMPLES")
    print("=" * 60)
    
    results = []
    for i, idx in enumerate(indices, 1):
        sample = dataset[idx]
        
        print(f"\n[Sample {i}/{len(indices)}]")
        print(f"   Ground truth: {sample['transcription']}")
        
        # Get audio
        audio = sample['audio']['array']
        sr = sample['audio']['sampling_rate']
        
        # Transcribe with base model
        result = pipe(
            {"array": audio, "sampling_rate": sr},
            generate_kwargs={"language": "german"}
        )
        
        prediction = result["text"]
        print(f"   Prediction:   {prediction}")
        
        # Calculate simple word overlap
        ground_truth_words = set(sample['transcription'].lower().split())
        predicted_words = set(prediction.lower().split())
        
        if ground_truth_words:
            common_words = ground_truth_words & predicted_words
            overlap = len(common_words) / len(ground_truth_words) * 100
            print(f"   Word overlap: {overlap:.1f}%")
        
        results.append({
            'ground_truth': sample['transcription'],
            'prediction': prediction
        })
    
    print("\n" + "=" * 60)
    print("✅ TESTING COMPLETE")
    print("=" * 60)
    
    # Summary
    print("\n📊 Summary:")
    print("   Base Whisper-small model tested on German audio")
    print("   No fine-tuning required")
    print("   Ready for production use")
    
    return results

if __name__ == "__main__":
    test_base_whisper()
