# 🎙️ Whisper German ASR

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-orange.svg)](https://huggingface.co/transformers/)
[![HuggingFace Space](https://img.shields.io/badge/🤗-HuggingFace%20Space-yellow)](https://huggingface.co/spaces/saadmannan/ASR-finetuning)

Fine-tuned Whisper model for German Automatic Speech Recognition (ASR) with REST API, Docker support, and interactive demo.

## 📋 Table of Contents

- [Features](#-features)
- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Usage](#-usage)
- [API Documentation](#-api-documentation)
- [Deployment](#-deployment)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Development](#-development)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

- 🎯 **Fine-tuned Whisper-small** for German speech recognition
- 🚀 **FastAPI REST API** for production deployment
- 🎨 **Gradio Web Interface** for interactive demos
- 🐳 **Docker & Docker Compose** support
- ☁️ **HuggingFace Spaces** deployment ready
- 📊 **Comprehensive evaluation** with WER/CER metrics
- ⚡ **GPU acceleration** support
- 📝 **TensorBoard logging** for training visualization

## 🚀 Quick Start

### Using Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/whisper-german-asr.git
cd whisper-german-asr

# Start services with Docker Compose
docker-compose up -d

# Access the services
# API: http://localhost:8000
# Demo: http://localhost:7860
# API Docs: http://localhost:8000/docs
```

### Local Installation

```bash
# Install dependencies
pip install -r requirements.txt
pip install -r requirements-api.txt

# Run the Gradio demo
python demo/app.py

# Or run the FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## 📦 Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (optional, for faster inference)
- FFmpeg (for audio processing)

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/whisper-german-asr.git
cd whisper-german-asr
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
# Core dependencies
pip install -r requirements.txt

# API and demo dependencies
pip install -r requirements-api.txt

# Optional: Flash Attention 2 for faster training
pip install flash-attn --no-build-isolation
```

### Step 4: Download or Train Model

**Option A: Download Pre-trained Model**
```bash
# Download from Hugging Face Hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('YOUR_USERNAME/whisper-small-german', local_dir='./whisper_test_tuned')"
```

**Option B: Train Your Own Model**
```bash
# Setup dataset
python project1_whisper_setup.py

# Train model
python project1_whisper_train.py

# Monitor with TensorBoard
tensorboard --logdir=./logs
```

## 💻 Usage

### 1. Interactive Demo (Gradio)

```bash
python demo/app.py
```

Open http://localhost:7860 in your browser.

### 2. REST API (FastAPI)

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**API Endpoints:**
- `GET /` - API information
- `GET /health` - Health check
- `POST /transcribe` - Transcribe audio file
- `GET /docs` - Interactive API documentation

**Example cURL Request:**
```bash
curl -X POST "http://localhost:8000/transcribe" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@audio.wav"
```

**Example Python Request:**
```python
import requests

url = "http://localhost:8000/transcribe"
files = {"file": open("audio.wav", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

### 3. Command Line Inference

```bash
# Transcribe a single file
python project1_whisper_inference.py --audio audio.wav

# Transcribe multiple files
python project1_whisper_inference.py --audio file1.wav file2.wav file3.wav

# Test with dataset samples
python project1_whisper_inference.py --test --num-samples 10

# Interactive mode
python project1_whisper_inference.py --interactive
```

### 4. Evaluation

```bash
# Evaluate on test set
python src/evaluate.py \
  --model ./whisper_test_tuned \
  --dataset ./data/minds14_medium \
  --output evaluation_results.json

# Evaluate with limited samples
python src/evaluate.py --max-samples 50
```

## 📚 API Documentation

### POST /transcribe

Transcribe an audio file to text.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body:
  - `file`: Audio file (wav, mp3, flac, etc.)
  - `language`: Language code (default: "de")

**Response:**
```json
{
  "transcription": "Hallo, wie geht es Ihnen?",
  "language": "de",
  "duration": 2.5,
  "model": "whisper-small-german"
}
```

**Status Codes:**
- `200`: Success
- `400`: Bad request (invalid file)
- `500`: Server error
- `503`: Model not loaded

## 🐳 Deployment

### Docker

**Build Image:**
```bash
docker build -t whisper-german-asr .
```

**Run API Container:**
```bash
docker run -p 8000:8000 \
  -v $(pwd)/whisper_test_tuned:/app/whisper_test_tuned:ro \
  whisper-german-asr
```

**Run Demo Container:**
```bash
docker run -p 7860:7860 \
  -v $(pwd)/whisper_test_tuned:/app/whisper_test_tuned:ro \
  whisper-german-asr python demo/app.py
```

### Docker Compose

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### HuggingFace Spaces

See [deployment/README_HF_SPACES.md](deployment/README_HF_SPACES.md) for detailed instructions.

**Quick Steps:**
1. Create a new Gradio Space on HuggingFace
2. Copy `demo/app.py` to the Space repository
3. Update model path to HF Hub model
4. Push to Space repository

### Cloud Platforms

**AWS:**
- Use ECS/Fargate with Docker image
- Store model in S3
- Use ALB for load balancing

**Google Cloud:**
- Deploy to Cloud Run
- Use Cloud Storage for model
- Enable Cloud CDN

**Azure:**
- Use Azure Container Instances
- Store model in Blob Storage
- Use Azure Front Door

## 📊 Model Performance

### Training Results

| Metric | Value |
|--------|-------|
| **Word Error Rate (WER)** | 12.67% |
| **Character Error Rate (CER)** | ~5% |
| **Training Samples** | 274 |
| **Evaluation Samples** | 31 |
| **Training Time** | ~7 minutes (RTX 5060 Ti) |
| **Model Size** | 242M parameters |

### Performance by Epoch

| Epoch | WER | Eval Loss |
|-------|-----|-----------|
| 1 | 72.78% | 0.5412 |
| 2 | 17.77% | 0.3681 |
| 3 | 13.42% | 0.4051 |
| **4** | **12.67%** | **0.3576** |
| 10 | 14.56% | 0.4457 |

### Hardware Requirements

**Training:**
- GPU: NVIDIA RTX 5060 Ti (16GB) or better
- RAM: 16GB+
- Storage: 10GB

**Inference:**
- CPU: 4+ cores (for real-time)
- GPU: Optional (2x-5x faster)
- RAM: 4GB+
- Storage: 2GB

## 📁 Project Structure

```
whisper-german-asr/
├── api/                      # FastAPI REST API
│   └── main.py
├── demo/                     # Gradio demo interface
│   └── app.py
├── deployment/               # Deployment configurations
│   └── README_HF_SPACES.md
├── docs/                     # Documentation
│   ├── TRAINING_IMPROVEMENTS.md
│   ├── TENSORBOARD_GUIDE.md
│   └── images/
├── src/                      # Source code
│   └── evaluate.py          # Evaluation script
├── tests/                    # Unit tests
├── .github/                  # GitHub Actions workflows
│   └── workflows/
├── data/                     # Dataset (gitignored)
├── whisper_test_tuned/       # Trained model (gitignored)
├── project1_whisper_setup.py # Dataset setup
├── project1_whisper_train.py # Training script
├── project1_whisper_inference.py # Inference script
├── requirements.txt          # Core dependencies
├── requirements-api.txt      # API/demo dependencies
├── Dockerfile               # Docker configuration
├── docker-compose.yml       # Docker Compose config
├── .gitignore
└── README.md
```

## 🛠️ Development

### Setup Development Environment

```bash
# Install development dependencies
pip install -r requirements.txt
pip install -r requirements-api.txt
pip install pytest black flake8 mypy

# Run tests
pytest tests/

# Format code
black .

# Lint code
flake8 .
```

### Training Your Own Model

```bash
# 1. Setup dataset
python project1_whisper_setup.py
# Choose dataset size: tiny/small/medium/large

# 2. Train model
python project1_whisper_train.py

# 3. Monitor training
tensorboard --logdir=./logs

# 4. Evaluate model
python src/evaluate.py
```

### Key Training Parameters

```python
# In project1_whisper_train.py
learning_rate = 1.5e-5      # For medium datasets
num_epochs = 10             # Adjust based on dataset size
batch_size = 4              # Adjust based on GPU memory
warmup_steps = 35           # 5% of total steps
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Contribution Guidelines

- Follow PEP 8 style guide
- Add tests for new features
- Update documentation
- Ensure all tests pass

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for the base model
- [Hugging Face](https://huggingface.co/) for Transformers library
- [PolyAI](https://huggingface.co/datasets/PolyAI/minds14) for the MINDS14 dataset

## 📧 Contact

- **Author:** Your Name
- **Email:** your.email@example.com
- **GitHub:** [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- **HuggingFace:** [@YOUR_USERNAME](https://huggingface.co/YOUR_USERNAME)

## 🔗 Links

- [Model on HuggingFace Hub](#)
- [Demo on HuggingFace Spaces](#)
- [Documentation](docs/)
- [Issues](https://github.com/YOUR_USERNAME/whisper-german-asr/issues)

---

⭐ If you find this project useful, please consider giving it a star!
