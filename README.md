# 🦗 ChirpKit: Multi-Species Insect Sound Classifier

The open-source machine learning engine that powers [SoundCurious](https://soundcurious.com).

ChirpKit identifies **252 insect species** (crickets, katydids, grasshoppers, and cicadas) from audio recordings. Model 7.0 is a 7-model ensemble of small neural networks on embeddings from Google's [Perch 2.0](https://arxiv.org/abs/2508.04665) bioacoustics model.

**Current model:** 7.0 (December 2026), Perch 2.0 backbone, 252 species
- **Species accuracy:** 89.3% (7-model ensemble); a single model averages 87.8%
- **Top-5 accuracy:** 97.0%. Genus accuracy: 92.4%. Family accuracy: 98.2%
- **Cautious answers:** answering at genus or family level when unsure, with wrong answers kept at or under 5%, it names the exact species for 81.4% of recordings
- See [MODEL_CARD.md](MODEL_CARD.md) for how these were measured and their caveats

**How it was measured:** on 7,128 validation recordings, after removing the 412 validation recordings that are also in the training set (the same xeno-canto recording, or identical audio, in both InsectSet459 and xeno-canto). Every model was scored on the corrected species labels described below.

### Corrected labels (December 2026)

Earlier models were trained with a hand-written table that gave many xeno-canto English names the wrong scientific name. Checking xeno-canto's own recording pages showed that **4,256 of 25,140 recordings (17%) had the wrong species**. The labels were corrected recording by recording, without re-recording or re-splitting anything ([experiments/labels/](experiments/labels/), [data/manifests/label_corrections.csv](data/manifests/label_corrections.csv)).

| Model | Backbone | Classes | Species accuracy, corrected labels |
|---|---|---|---|
| 6.0 (previous) | BirdNET | 231 labels | 65.8% read literally; 76.0% crediting each old label with its majority species |
| 6.0 recipe, retrained on corrected labels | BirdNET | 252 | 80.9% |
| **7.0 (current)** | **Perch 2.0** | **252** | **89.3%** |

Model 6.0 was reported as 79.7% accurate, but that was measured against the same wrong labels it was trained on, and included validation recordings that were also in training. Old answers can be mapped to the new species with [data/manifests/old_to_new_labels.csv](data/manifests/old_to_new_labels.csv); 24 of the 231 old labels were a mix of species, so old answers for those are ambiguous.

### Caveats
- Perch 2.0 was trained on xeno-canto and iNaturalist, so it may have heard some of these validation recordings. A test on recordings uploaded after Perch's training is a planned follow-up.
- Early stopping used the validation set, as for every earlier ChirpKit model, so all figures are slightly optimistic.
- 21 species have fewer than 30 recordings; they are their own classes, and the ensemble gets about half of their validation recordings right. Two species with no training recordings (*Gryllus vocalis*, *Natula pallidula*) are not in the class list.

### Backbones
- **Perch 2.0 (model 7.0, recommended):** `pip install "chirpkit[perch]"` and set `CHIRPKIT_BACKBONE=perch`. Needs no TensorFlow or BirdNET.
- **BirdNET (model 6.0, previous):** the default when `CHIRPKIT_BACKBONE` is unset, for existing deployments. Its labels are the uncorrected ones above.

### Attribution and licences
- **Perch 2.0:** Copyright Google LLC, Apache License 2.0. ChirpKit uses the PyTorch conversion [perch-v2-pytorch](https://github.com/matijama/perch-v2-pytorch) (Apache 2.0). Their licence and NOTICE are in [third_party/perch-v2/](third_party/perch-v2/) and ship with the model files.
- **BirdNET** (model 6.0 only): its model weights are licensed for non-commercial use.
- **Training data:** InsectSet459 (CC BY 4.0) and xeno-canto recordings (per-recording Creative Commons licences, some non-commercial).
- **English species names** (`src/chirpkit/common_names.json`): iNaturalist, with gaps filled from xeno-canto. Species without an established English name show their scientific name.

## 📊 Dataset

- **25,140 recordings** from InsectSet459 (15,873) and xeno-canto (Orthoptera, 15,975 downloaded; species with at least 30 recordings kept), split 70/30 into 17,598 training and 7,542 validation recordings, stratified by the original labels. The split is unchanged since model 6.0 and is saved in [data/manifests/combined_manifest.csv](data/manifests/combined_manifest.csv).
- **252 species** after label correction. 233 have at least 30 recordings; 21 have fewer.
- Raw audio is about 390 hours (~685 GB as downloaded) and is not in this repository.

## 🚀 Quick Start

### Installation

#### Option 1: Install from GitHub (Recommended for Users)

**For Modern Python Projects (NumPy 1.26+, PyTorch 2.0+):**

```bash
# Install directly from GitHub
pip install git+https://github.com/prossm/chirpkit.git

# Minimal production install (recommended for containers/servers)
pip install "git+https://github.com/prossm/chirpkit.git#egg=chirpkit[inference]"

# Full installation with all features
pip install "git+https://github.com/prossm/chirpkit.git#egg=chirpkit[full]"

# Platform-specific optimizations:
# macOS with Apple Silicon/Intel
pip install "git+https://github.com/prossm/chirpkit.git#egg=chirpkit[full]"

# Linux/Windows with GPU support  
pip install "git+https://github.com/prossm/chirpkit.git#egg=chirpkit[tensorflow-gpu,torch]"
```

**Models are downloaded on-demand** (~44MB total):
- ✅ v6.0 Ensemble models (7 × 2.7MB = 19MB)
- ✅ BirdNET embedding extractor (25MB TFLite model)
- ✅ Label encoder for 231 labels (model 6.0)
- 📂 **Default location:** `~/.chirpkit/models/`
- 🐳 **Custom location:** Use `model_root` parameter or `CHIRPKIT_ROOT_DIR` environment variable
- 🔧 **Auto-download:** Disabled by default - enable with `auto_download=True` or use existing models

#### Option 2: Clone Repository (For Development)

```bash
# Clone with model files via Git LFS
git clone https://github.com/prossm/chirpkit.git
cd chirpkit

# Pull model files from Git LFS
git lfs pull

# Install in development mode
pip install -e .

# Or with full dependencies:
pip install -e .[full]
```

**What's included in the repository:**
- ✅ All Python source code
- ✅ Pre-trained models (via Git LFS)
- ✅ Training scripts and documentation
- ✅ Example datasets and notebooks

**Installation Recommendations:**
- **Production/Containers**: `pip install chirpkit[inference]` (minimal dependencies)
- **Development/Research**: `pip install chirpkit[full]` (all features)
- **macOS**: Includes tensorflow-macos with Metal GPU support
- **Linux**: Use `[tensorflow-gpu,torch]` for CUDA support  
- **Windows**: Use `[tensorflow,torch]` for standard setup

### Manual Model Download (If Auto-Download Fails)

If automatic model download fails, you can download manually:

```bash
# Download from GitHub Releases
wget https://github.com/prossm/chirpkit/releases/download/v6.0/chirpkit-ensemble.zip
wget https://github.com/prossm/chirpkit/releases/download/v6.0/birdnet-models.zip

# Extract to ~/.chirpkit/models/
mkdir -p ~/.chirpkit/models/trained
mkdir -p ~/.chirpkit/models/birdnet
unzip chirpkit-ensemble.zip -d ~/.chirpkit/models/trained/
unzip birdnet-models.zip -d ~/.chirpkit/models/

# Or specify custom path in your code:
from chirpkit import ChirpKitEnsembleClassifier
classifier = ChirpKitEnsembleClassifier(model_dir="/path/to/chirpkit-ensemble")
```

**Note:** If GitHub Releases are not yet published, clone the repository with Git LFS:
```bash
git clone https://github.com/prossm/chirpkit.git
cd chirpkit && git lfs pull
```

### Flexible Model Configuration

ChirpKit now supports comprehensive model configuration for maximum deployment flexibility:

**Constructor Options:**
```python
from chirpkit import InsectClassifier

# Use existing models without auto-downloading
classifier = InsectClassifier(
    model_root="/models/chirpkit",           # Root directory for all models
    auto_download=False,                     # Don't download if models exist
    validate_compatibility=True              # Check model compatibility
)

# Explicit paths for full control
classifier = InsectClassifier(
    birdnet_model_path="/path/to/birdnet.tflite",
    ensemble_path="/path/to/ensemble/",
    auto_download=False
)
```

**Environment Variables:**
- `CHIRPKIT_ROOT_DIR`: Root directory for all models
- `CHIRPKIT_BIRDNET_MODEL`: Explicit BirdNET model path
- `CHIRPKIT_ENSEMBLE_DIR`: Explicit ensemble directory path
- `CHIRPKIT_AUTO_DOWNLOAD`: Enable/disable automatic model downloads
- `CHIRPKIT_MODEL_DIR`: Legacy override for model storage location
- `CHIRPKIT_HOME`: Legacy alternative override

**Configuration File Support:**
```yaml
# ~/.chirpkit/config.yaml
models:
  root_directory: "/models/chirpkit"
  birdnet:
    model_path: "birdnet/BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite"
  ensemble:
    path: "trained/chirpkit-ensemble"
  download:
    auto_download: false  # Don't auto-download in production
```

**Docker Example:**
```dockerfile
FROM python:3.11-slim

# Set model configuration - no auto-download for containers
ENV CHIRPKIT_ROOT_DIR=/models/chirpkit
ENV CHIRPKIT_AUTO_DOWNLOAD=false

# Create volume for persistent model storage
VOLUME /models/chirpkit

# Install ChirpKit
RUN pip install git+https://github.com/prossm/chirpkit.git

# Pre-download models (optional, can also mount existing models)
# CMD ["python", "-m", "chirpkit.model_downloader", "download"]
```

**Docker Compose Example:**
```yaml
services:
  chirpkit:
    image: chirpkit:latest
    environment:
      - CHIRPKIT_ROOT_DIR=/models/chirpkit
      - CHIRPKIT_AUTO_DOWNLOAD=false
    volumes:
      - chirpkit-models:/models/chirpkit

volumes:
  chirpkit-models:
```

**Key Benefits:**
- ✅ **No unexpected downloads** - Models don't auto-download by default
- ✅ **Use existing models** - Point to pre-downloaded model locations  
- ✅ **Container-friendly** - Perfect for Docker deployments
- ✅ **Server-optimized** - Ideal for production environments with pre-installed models
- ✅ **Backwards compatible** - All existing code continues to work

**Perfect for SoundCurious and similar projects:**
```python
# Use your existing models without re-downloading
classifier = InsectClassifier(
    model_root="/your/existing/models/chirpkit",
    auto_download=False
)
```

**Model Management Commands:**
```bash
# List available models and their status
python -m chirpkit.model_downloader list

# Download specific model
python -m chirpkit.model_downloader download chirpkit-ensemble
python -m chirpkit.model_downloader download birdnet

# Download all models to custom location
python -m chirpkit.model_downloader download --cache-dir /models/chirpkit

# Check installation health
chirpkit-doctor
```

### Verify Installation

```bash
# Check installation health
chirpkit-doctor

# List available models and download status
python -m chirpkit.model_downloader list

# Manually download all models
python -m chirpkit.model_downloader download
```

### Option 1: Use the Web Interface

```bash
# Launch the web interface with v6.0 ensemble
python simple_ui.py
```

The UI will automatically load the v6.0 ensemble from `models/trained/chirpkit-ensemble/`.

Access the web UI at `http://localhost:7860` to:
- 🎤 Record insect sounds directly in your browser
- 📁 Upload audio files (.wav, .mp3, .m4a, .flac)
- 🔍 Browse the supported species
- 📖 View species information and Wikipedia photos
- 🎯 Get predictions from the 7-model ensemble

### Option 2: Train v6.0 Ensemble (Fast & Accurate)

Train your own v6.0 ensemble on Kaggle GPU (free):

```bash
# Step 1: Extract BirdNET embeddings locally (one-time, 2-4 hours)
python scripts/extract_embeddings_final.py \
    --insectset459-dir data/raw/insectset459/Train \
    --xenocanto-dir data/raw/xenocanto/audio \
    --min-samples 30 \
    --output data/embeddings/combined

# Step 2: Create Kaggle package
python -c "from scripts.extract_embeddings_for_kaggle import create_kaggle_package; \
    create_kaggle_package('data/embeddings/combined', 'data/embeddings_kaggle')"

# Step 3: Upload to Kaggle (via web interface)
# Go to https://kaggle.com/datasets → New Dataset
# Upload: data/embeddings_kaggle/chirpkit-birdnet-embeddings.tar.gz

# Step 4: Train on Kaggle GPU (7 minutes, free!)
# Create new notebook, add your dataset, enable GPU, run:
# !tar -xzf /kaggle/input/chirpkit-birdnet-embeddings/chirpkit-birdnet-embeddings.tar.gz
# !python chirpkit-birdnet-embeddings/train_ensemble_on_kaggle.py

# Step 5: Download trained models
# Download the 7 .pth files to models/trained/chirpkit-ensemble/
```

**Expected results:**
- Individual models: 76-77% accuracy
- Ensemble: 79.6% accuracy
- Ensemble + TTA: 79.7% accuracy (model 6.0, measured on the old, uncorrected labels)

See [KAGGLE_WORKFLOW.md](KAGGLE_WORKFLOW.md) for detailed step-by-step instructions.

### Option 3: Train CNN-LSTM from Scratch (Legacy)

Train the older CNN-LSTM model (not recommended, much slower):

```bash
# Download datasets
python scripts/download_insectset459.py
python scripts/download_xenocanto.py    # Requires Xeno-canto account (see below)

# Preprocess and combine datasets
python scripts/preprocess_unified.py --dataset all --min-samples 30 --val-ratio 0.30

# Train with strong regularization (12+ hours)
python scripts/train_enhanced_regularized.py --dataset combined --epochs 500
```

### Xeno-canto Dataset Setup

The Xeno-canto dataset requires a free account and API token:

1. **Create Account**: Register at https://xeno-canto.org/auth/register
2. **Verify Email**: Check your email and verify your account
3. **Get API Token**: Once verified, you'll receive an API token for downloads
4. **Update Script**: Add your API token to `scripts/download_xenocanto.py`

Note: Download speeds will be limited based on the Xeno-canto servers, so you should plan for the full dataset to take several days to download. The files are of variable sizes, so some take longer than others. Currently, the code is set up to download only files that include an insect name in the filename (some that are not included have simply an ID with no name, or are generic "soundscapes").

**Species Name Mapping**: After downloading Xeno-canto, run the species mapping script to standardize common names to scientific names:
```bash
# Map Xeno-canto common names to scientific names (required for preprocessing)
python scripts/map_xenocanto_names.py
```
This creates `data/xenocanto_species_mapping.json` which enables cross-dataset training with standardized species names.

**Resume Downloads**: If downloads are interrupted, you can resume from where you left off:
```bash
# Check how many files are already downloaded
find data/raw/xenocanto/audio -name "*.mp3" | wc -l

# Resume from specific page (each page = 100 files)
# If you have 6,700 files, start from page 68: (6700/100 = 67, so start page 68)
python scripts/download_xenocanto.py --start-page 68
```

## 🎯 Model Performance

### Model 7.0: Perch 2.0 ensemble (252 species), current
Scored on 7,128 validation recordings not also in training, against the corrected labels. Full results: [experiments/perch/comparison_results.json](experiments/perch/comparison_results.json).

| Model | Species | Top 5 | Genus | Family | Exact species, wrong ≤ 5% |
|---|---|---|---|---|---|
| **Perch 2.0, 7-model ensemble (7.0)** | **89.3%** | **97.0%** | **92.4%** | **98.2%** | **81.4%** |
| Perch 2.0, single linear layer | 87.9% | 96.3% | 90.8% | 97.4% | 75.1% |
| BirdNET, 7-model ensemble, corrected labels | 80.9% | 93.0% | 85.2% | 95.9% | 65.8% |
| Perch 2.0 alone, no training (248 species it knows) | 80.0% | | 84.9% | 95.5% | 60.9% |

- Architecture: 7 networks, 1,536 → 512 → 256 → 128 → 252, on the mean Perch embedding of 5-second windows at 32 kHz. Models are combined by averaging log-probabilities.
- Model files: 7 × about 3.9 MB, plus the 41 MB Perch encoder (FP32).
- Old model 6.0 answers, read against corrected labels: 65.8% (see [Corrected labels](#corrected-labels-december-2026)).

### Model 6.0: BirdNET ensemble (231 labels), previous
Model 6.0 was reported at 79.7% (79.6% without test-time augmentation), measured against its own uncorrected labels, with validation recordings that are also in training included. Against corrected labels it scores 65.8%. The figures below are its original, uncorrected history.

| Version | Labels | Reported accuracy (uncorrected labels) | Method |
|---------|---------|----------|--------|
| v4.0 | 255 | 37% | CNN-LSTM from scratch |
| v5.0 | 231 | 77.0% | BirdNET single model |
| v5.1 | 231 | 79.4% | BirdNET 5-model ensemble |
| v6.0 | 231 | 79.7% | BirdNET 7-model ensemble + TTA |

### Confidence Interpretation (model 6.0, 231 labels):
- **⭐⭐⭐ Very High** (>10%): Highly reliable identification
- **⭐⭐☆ High** (5-10%): Good confidence, likely correct
- **⭐☆☆ Moderate** (2-5%): Reasonable guess, consider alternatives
- **☆☆☆ Low** (<2%): Uncertain, verify with expert

## 🖥️ Web Interface Features

### Audio Input
- **Live Recording**: Record insect sounds directly in your browser
- **File Upload**: Support for common audio formats
- **Recording Tips**: Built-in guidance for optimal audio capture

### Species Identification
- **7-model ensemble**: Perch 2.0 (model 7.0) or BirdNET (model 6.0) backbone
- **Real-time Processing**: Get results in ~1 second
- **Rich Results**: Shows common name, scientific name, confidence, and model info
- **Wikipedia Integration**: Automatic species photos and descriptions
- **Top 5 Predictions**: See alternative identifications with confidence scores

### Species Browser
- **Complete Catalog**: Browse every supported species
- **Fast Search**: Real-time filtering by scientific name
- **Mobile Friendly**: Touch-optimized interface

## 🏗️ Project Structure

```
chirpkit/
├── simple_ui.py                       # Web interface (v6.0 ensemble)
├── src/
│   ├── models/
│   │   ├── chirpkit_ensemble.py       # v6.0 Ensemble classifier
│   │   ├── birdnet_classifier.py      # DeepMLP architectures
│   │   └── simple_cnn_lstm.py         # Legacy CNN-LSTM
│   ├── transfer_learning/
│   │   └── birdnet_embeddings.py      # BirdNET embedding extractor
│   └── data/
│       ├── preprocessing.py           # Audio preprocessing utilities
│       └── augmentation.py            # Data augmentation pipeline
├── scripts/
│   ├── extract_embeddings_final.py    # Extract BirdNET embeddings
│   ├── extract_embeddings_for_kaggle.py  # Package for Kaggle upload
│   └── download_*.py                  # Dataset download scripts
├── models/
│   └── trained/
│       └── chirpkit-ensemble/         # v6.0 Production model (231 species)
│           ├── ensemble_model_1.pth through ensemble_model_7.pth
│           └── ensemble_info.json
├── data/
│   ├── embeddings_kaggle/            # Kaggle training packages
│   │   └── chirpkit-birdnet-embeddings/
│   │       ├── train_ensemble_on_kaggle.py
│   │       ├── X_train_embeddings.npy
│   │       └── X_val_embeddings.npy
│   └── raw/                          # Original audio files
│       ├── insectset459/
│       └── xenocanto/
└── BirdNET-Analyzer/                 # BirdNET submodule (for embeddings)
```

## 🔧 Technical Details

### v6.0 Ensemble Architecture (Current)
- **Base Model**: DeepMLP classifier trained on BirdNET embeddings
- **Architecture per model**: 1024 (embedding) → 512 → 256 → 128 → 231 (species)
- **Ensemble size**: 7 models with different random seeds [42, 123, 456, 789, 2024, 3141, 5678]
- **Dropout**: 0.4 throughout
- **Test-Time Augmentation**: 10 rounds with 1% Gaussian noise
- **Features**: BirdNET 1024-dimensional embeddings (pre-trained on millions of bird/animal sounds)
- **Training**:
  - Optimizer: AdamW with weight decay 1e-4
  - Loss: CrossEntropyLoss with label smoothing 0.1
  - Learning rate: 1e-3 with ReduceLROnPlateau
  - Early stopping: patience 50, max epochs 300
- **Inference Modes**:
  - Single model: Single forward pass (~10ms)
  - Ensemble: Average 7 model predictions (~35ms)
  - Ensemble + TTA: Average across 7 models × 10 TTA rounds (~70ms)

### Legacy CNN-LSTM Architecture (v4.0 and earlier)
- **Multi-Scale CNN**: 3 parallel paths (3×3, 5×5, 7×7 kernels) for different temporal scales
- **CNN Depth**: 5 convolutional blocks with batch normalization and 50% dropout
- **LSTM**: 3-layer bidirectional LSTM (256 hidden units per direction, dropout enabled)
- **Attention**: Multi-head attention (8 heads) + species-specific attention
- **Classifier**: 3-layer MLP (1024→512→231) with 50% dropout and batch normalization
- **Features**: High-resolution mel spectrograms (256 mel bins, 2.5-second segments, 22kHz)
- **Note**: Slower training (12 hours) and lower accuracy (37%) - use v6.0 instead

### Training Configuration (Enhanced Regularized)
- **Optimizer**: AdamW with strong weight decay (2e-4) and differential learning rates
- **Learning Rate**: Cosine annealing with warm restarts (T_0=15, T_mult=2)
- **Batch Size**: 16 with gradient accumulation (4 steps = effective batch 64)
- **Early Stopping**: Patience of 50 epochs
- **Regularization**:
  - 50% dropout throughout
  - MixUp augmentation (α=0.3, 60% probability)
  - Label smoothing (0.15)
  - Stochastic Weight Averaging (starts epoch 150)
  - Aggressive data augmentation (80% probability)

### Audio Processing
- **Sample Rate**: 22,050 Hz (captures insect sounds up to 11kHz)
- **Segment Length**: 2.5 seconds (padded/cropped as needed)
- **FFT Size**: 4096 (5.4 Hz frequency resolution)
- **Hop Length**: 256 (11.6ms temporal resolution)
- **Features**: 256-bin mel spectrograms (2× standard resolution)
- **MFCCs**: 40 coefficients with deltas and delta-deltas
- **Normalization**: Log-scale power spectrograms

## 🔧 Troubleshooting

### Common Installation Issues

#### TensorFlow Issues

**Problem**: `AttributeError: module 'tensorflow' has no attribute '__version__'`
```bash
# Corrupted TensorFlow installation
pip uninstall tensorflow tensorflow-macos keras -y
pip cache purge
pip install tensorflow-macos  # macOS
# OR
pip install tensorflow        # Linux/Windows
```

**Problem**: Dependency solver failures, version conflicts
```bash
# Don't mix conda and pip for ML packages
# Use virtual environments with pip exclusively:
python -m venv chirpkit_env
source chirpkit_env/bin/activate  # Linux/macOS
chirpkit_env\Scripts\activate     # Windows
pip install chirpkit[full]
```

#### Platform-Specific Solutions

**macOS Users:**
- ✅ Use `tensorflow-macos` (includes Metal GPU support)
- ✅ Don't install `tensorflow-metal` separately (built-in for TF 2.16+)
- ✅ CPU-only operation is normal and sufficient for most use cases

**Linux Users:**
- ✅ Use standard `tensorflow` package  
- ✅ For GPU: Ensure CUDA drivers installed first
- ✅ Check GPU availability: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`

**Windows Users:**
- ✅ Use standard `tensorflow` package
- ✅ For GPU: Install CUDA toolkit and cuDNN
- ✅ Consider using WSL2 for better compatibility

#### NumPy Version Conflicts

**Problem**: NumPy 2.x compatibility issues
```bash
# Downgrade to compatible version
pip install "numpy>=1.21.0,<2.0.0"
```

### Environment Detection

ChirpKit automatically detects your environment and suggests optimal installation:

```bash
chirpkit install-guide
```

Example output:
```
ChirpKit Installation Recommendations
====================================
Platform: Darwin arm64
Python: 3.11

Recommended Installation:
  pip install chirpkit[tensorflow-macos]

Notes:
  • Apple Silicon detected - using tensorflow-macos
  • GPU acceleration available via Metal Performance Shaders
  • Consider installing with: pip install chirpkit[full]
```

### Diagnostic Tools

```bash
# Comprehensive health check
chirpkit-doctor

# Auto-fix critical issues
chirpkit-fix

# Manual dependency check
python -c "import chirpkit; chirpkit.DependencyManager.validate_installation()"
```

### Virtual Environment Best Practices

**Recommended Setup:**
```bash
# Create isolated environment
python -m venv chirpkit_env
source chirpkit_env/bin/activate

# Install chirpkit with appropriate extras
pip install chirpkit[full]  # Complete installation

# Verify installation
chirpkit-doctor
```

**Avoid These Patterns:**
```bash
# ❌ Don't mix package managers
conda install tensorflow-deps
pip install chirpkit

# ❌ Don't use system Python
sudo pip install chirpkit

# ❌ Don't ignore version constraints  
pip install tensorflow==2.6.0 chirpkit  # May conflict
```

## 📋 Requirements

ChirpKit uses flexible dependency management with platform-specific optimizations:

**Core Dependencies:**
```
numpy>=1.21.0,<2.0.0
librosa>=0.9.0
scikit-learn>=1.0.0
pandas>=1.3.0
soundfile>=0.10.0
```

**Backend Options (choose one):**
```bash
# TensorFlow (recommended)
pip install chirpkit[tensorflow-macos]  # macOS
pip install chirpkit[tensorflow]        # Linux/Windows
pip install chirpkit[tensorflow-gpu]    # With CUDA

# PyTorch (optional)
pip install chirpkit[torch]

# Complete installation
pip install chirpkit[full]
```

## 🎨 Usage Examples

### Command Line Training
```bash
# Recommended: Train with strong regularization (best for 255 species)
python scripts/train_enhanced_regularized.py --dataset combined --epochs 500 --patience 50

# Alternative: Standard training (may overfit)
python scripts/train_unified.py --dataset combined --epochs 500 --patience 50

# Custom min_samples threshold (more/less species)
python scripts/preprocess_unified.py --dataset all --min-samples 40  # Fewer species, higher quality
python scripts/preprocess_unified.py --dataset all --min-samples 20  # More species, lower quality

# Train on single dataset only
python scripts/train_enhanced_regularized.py --dataset xenocanto --epochs 500
```

### Python API (Advanced)
```python
from src.models.enhanced_cnn_lstm_regularized import RegularizedEnhancedCNNLSTMClassifier
import torch
import joblib

# Load pre-trained model (255 species)
model = RegularizedEnhancedCNNLSTMClassifier(n_classes=255, dropout=0.5)
model.load_state_dict(torch.load('models/trained/insect_classifier_enhanced_255species.pth'))
label_encoder = joblib.load('models/trained/insect_classifier_enhanced_255species_label_encoder.joblib')

# Make predictions
model.eval()
with torch.no_grad():
    predictions = model(audio_tensor)
    top_k_probs, top_k_indices = torch.topk(torch.softmax(predictions[0], dim=0), k=5)

# Get species names
for prob, idx in zip(top_k_probs, top_k_indices):
    species = label_encoder.inverse_transform([idx.item()])[0]
    print(f"{species}: {prob.item()*100:.2f}% confidence")
```

## 📈 Performance Benchmarks

### Current Model (255 Species, Quality-Filtered)
| Metric | Value |
|--------|-------|
| **Species Coverage** | 255 unique species (all with ≥30 samples) |
| **Training Samples** | 20,806 audio recordings |
| **Validation Samples** | 8,917 audio recordings |
| **Target Val Accuracy** | 50-60% |
| **Overfitting Gap** | Target <15% (was 50% with rare classes) |
| **Random Baseline** | 0.39% (1/255) |
| **Expected Improvement** | 130-155× better than random |
| **Inference Speed** | ~0.5-1.0 seconds per sample (larger model) |
| **Model Size** | ~25MB (.pth file, enhanced architecture) |

### Comparison to Previous Model
| Metric | Previous (471 species) | Current (255 species) |
|--------|------------------------|----------------------|
| Species Count | 471 | 255 |
| Min Samples/Species | 1 | 30 |
| Training Accuracy | 87% | Target 60-70% |
| Validation Accuracy | 37% | Target 50-60% |
| Overfitting Gap | 50% ❌ | Target <15% ✅ |
| Data Quality | Mixed | High |

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional insect species datasets
- Model architecture optimizations  
- Web interface enhancements
- Mobile app development
- Performance optimizations

## 📄 License

ChirpKit's code is licensed under the MIT License. See [LICENSE](LICENSE).

The MIT License doesn't cover third-party material, which keeps its own terms: Perch 2.0 (Apache License 2.0), BirdNET's model files (non-commercial use), and the training recordings. See [Attribution and licences](#attribution-and-licences).

## 📦 Repository Contents

### Included in Git (via Git LFS)
- ✅ **Production Models**: `models/trained/chirpkit-ensemble/` (v6.0, 7 models, 19MB total)
- ✅ **Model Archive**: `models/trained/archive/` (historical models and documentation)
- ✅ **BirdNET Model**: `BirdNET-Analyzer/.../BirdNET_GLOBAL_6K_V2.4_Model_FP16.tflite` (25MB)
- ✅ **BirdNET Core**: Essential Python modules for embedding extraction
- ✅ **Label Encoders**: Species mappings for 231 species
- ✅ **Kaggle Package**: Ready-to-upload training package in `data/embeddings_kaggle/`

### Excluded from Git (Too Large)
- ❌ **Raw Audio**: `data/raw/` (685GB - download separately if training)
- ❌ **Embeddings**: `data/embeddings/combined/` (regeneratable from raw audio)
- ❌ **Preprocessed Data**: `data/processed/` and `data/splits/` (regeneratable)
- ❌ **Training Checkpoints**: Temporary files from training runs

### Total Repository Size
- **With LFS**: ~50MB (all models included)
- **Without LFS pointers**: ~5MB (just code)

## 📚 Additional Documentation

- **[KAGGLE_WORKFLOW.md](KAGGLE_WORKFLOW.md)**: Complete guide to training v6.0 ensemble
- **[DATASET_SUMMARY.md](DATASET_SUMMARY.md)**: Complete dataset statistics and quality analysis
- **[MODEL_HISTORY.md](models/trained/archive/MODEL_HISTORY.md)**: Evolution from v1.0 to v6.0
- **[SUPPORTING_RESEARCH.md](SUPPORTING_RESEARCH.md)**: Scientific justification with 76 references

## 🙏 Acknowledgments

- **InsectSet459 Dataset**: 16,594 samples (149 species retained) - Global coverage
- **Xeno-canto Dataset**: 13,129 samples (130 species retained) - Community contributions
- **SINA Dataset**: 265 samples (excluded due to limited samples per species)
- **Research Papers**: 57 peer-reviewed papers supporting our techniques (see SUPPORTING_RESEARCH.md)
- **Wikipedia API**: Species information and images
- **Gradio**: Web interface framework
- **PyTorch**: Deep learning framework

---

**Ready to identify insects from their sounds!** 🌟

Launch the web interface with `python simple_ui.py` and start classifying!