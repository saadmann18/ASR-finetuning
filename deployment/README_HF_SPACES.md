# Deploying to Hugging Face Spaces

## Prerequisites
1. Hugging Face account
2. Trained model pushed to HF Hub
3. Git LFS installed

## Steps

### 1. Create a New Space
1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Choose:
   - **SDK:** Gradio
   - **Hardware:** CPU Basic (or GPU if needed)
   - **Visibility:** Public or Private

### 2. Clone the Space Repository
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
cd YOUR_SPACE_NAME
```

### 3. Copy Required Files
```bash
# Copy demo app
cp ../demo/app.py app.py

# Copy requirements
cp ../requirements.txt requirements.txt
echo "gradio>=4.0.0" >> requirements.txt
```

### 4. Create README.md for Space
Create a `README.md` with frontmatter:

```markdown
---
title: Whisper German ASR
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
license: mit
---

# Whisper German ASR

Fine-tuned Whisper model for German speech recognition.

## Model
- Base: openai/whisper-small
- Language: German
- Dataset: PolyAI/minds14
- WER: ~13%
```

### 5. Update app.py for HF Spaces
Modify `app.py` to load model from HF Hub:

```python
# Instead of local path
model_path = "YOUR_USERNAME/whisper-small-german"

# Load from HF Hub
model = WhisperForConditionalGeneration.from_pretrained(model_path)
processor = WhisperProcessor.from_pretrained(model_path)
```

### 6. Push to Space
```bash
git add .
git commit -m "Initial commit"
git push
```

### 7. Monitor Deployment
- Go to your Space URL
- Check build logs
- Test the interface

## Alternative: Using Model from Local

If you want to include the model in the Space:

```bash
# Install Git LFS
git lfs install

# Track model files
git lfs track "*.bin"
git lfs track "*.safetensors"

# Copy model
cp -r ../whisper_test_tuned/* .

# Push
git add .
git commit -m "Add model files"
git push
```

## Environment Variables (Optional)

For API keys or secrets:
1. Go to Space Settings
2. Add secrets in "Repository secrets"
3. Access in code: `os.environ.get("SECRET_NAME")`

## GPU Support

For faster inference:
1. Go to Space Settings
2. Change Hardware to "T4 small" or higher
3. Update code to use CUDA if available

## Troubleshooting

### Build Fails
- Check requirements.txt for version conflicts
- Ensure all dependencies are compatible
- Check build logs for specific errors

### Model Not Loading
- Verify model path is correct
- Check if model is public on HF Hub
- Ensure sufficient disk space

### Slow Inference
- Consider upgrading to GPU hardware
- Reduce beam size in generation
- Use smaller model variant

## Resources
- [HF Spaces Documentation](https://huggingface.co/docs/hub/spaces)
- [Gradio Documentation](https://gradio.app/docs/)
