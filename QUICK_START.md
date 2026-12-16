# Quick Start Guide - 5 Day Sprint

This guide will help you complete the Nigehbaan Ear project in 5 days using public datasets.

## Day 1: Setup & Data Download (TODAY)

### Step 1: Create Virtual Environment
```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Download Datasets
```bash
python src/data/download_datasets.py
```

**What this downloads:**
- HuggingFace Drone Dataset: 180K+ audio clips (6.81 GB) ✅
- ESC-50: Environmental sounds (600 MB) ✅

**Estimated time:** 20-40 minutes depending on internet speed

### Step 3: Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import librosa; print(f'Librosa: {librosa.__version__}')"
```

---

## Day 2: Preprocessing & Baseline Model

### Step 1: Preprocess Data (Morning)
```bash
python src/data/preprocess.py
```

**What this does:**
- Labels all audio files
- Filters corrupted files
- Balances classes
- Creates train/val/test splits (70/15/15)

**Output:** `data/metadata/dataset_splits.json`

**Estimated time:** 30-60 minutes

### Step 2: Train Baseline CNN (Afternoon - Use Colab GPU!)
```bash
# Option A: Local (CPU - slower)
python src/training/train_cnn.py

# Option B: Google Colab (GPU - RECOMMENDED)
# Upload notebooks/Training_on_Colab.ipynb to Colab
# Follow notebook instructions
```

**Expected results:**
- Accuracy: ~85-92%
- Training time: 1-2 hours on GPU, 6-8 hours on CPU

---

## Day 3: Advanced Models & Augmentation

### Step 1: Train with Augmentation
Edit `configs/config.yaml`:
```yaml
augmentation:
  enabled: true  # Set to true
```

Then train again:
```bash
python src/training/train_cnn.py
```

### Step 2: Train CRNN (Optional)
```bash
python src/training/train_crnn.py
```

---

## Day 4: Evaluation & Analysis

### Step 1: Evaluate Models
```bash
python src/evaluation/evaluate.py --model weights/best_cnn_model.pth
```

### Step 2: Generate Plots
Run evaluation notebook: `notebooks/02_model_training.ipynb`

### Step 3: Test Real-time Demo
```bash
python demo/realtime_demo.py --model weights/best_cnn_model.pth
```

---

## Day 5: Documentation & Submission

### Step 1: Update README
- Add your results to README.md
- Update team information
- Add screenshots/demo video

### Step 2: Write Report
Create `docs/REPORT.md` with:
- Methodology
- Results (accuracy, precision, recall, F1)
- Plots (confusion matrix, training curves)
- Discussion

### Step 3: Prepare Submission
```bash
# Check what's included
git status

# Add all code files
git add .

# Commit
git commit -m "Complete drone detection system implementation"

# Push to GitHub
git push origin main
```

---

## GitHub Setup (Do This First!)

### Initialize Git Repository
```bash
# Initialize repository
git init

# Add all files
git add .

# Initial commit
git commit -m "Initial commit: Nigehbaan Ear project structure"

# Create GitHub repo (via GitHub website)
# Then connect:
git remote add origin https://github.com/YOUR-USERNAME/nigehbaan-ear.git
git branch -M main
git push -u origin main
```

---

## Google Colab Workflow

### Option 1: GitHub Integration
1. Upload code to GitHub (above)
2. In Colab: Clone repo
3. Train model
4. Save results back to Drive
5. Download weights

### Option 2: Direct Upload
1. Upload `src/` folder to Colab
2. Upload config file
3. Link datasets from Drive
4. Train
5. Download results

---

## Troubleshooting

### Issue: Dataset download fails
**Solution:** Download manually from [HuggingFace](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples)

### Issue: Out of memory during training
**Solution:**
- Reduce batch size in `configs/config.yaml`
- Use Google Colab with GPU
- Use lightweight model

### Issue: Training too slow
**Solution:**
- Use Google Colab GPU (10-50x faster)
- Reduce num_epochs
- Use smaller dataset subset for testing

### Issue: Audio device not found (demo)
**Solution:**
- Install PyAudio: `pip install pyaudio`
- Or use sounddevice: `pip install sounddevice`

---

## Expected Timeline

| Day | Task | Time | Deliverable |
|-----|------|------|-------------|
| 1 | Setup + Download | 2-3h | Environment ready, datasets downloaded |
| 2 | Preprocessing + Training | 6-8h | Trained baseline CNN model |
| 3 | Advanced models | 6-8h | CRNN model, augmentation experiments |
| 4 | Evaluation + Demo | 4-6h | Results, plots, working demo |
| 5 | Documentation | 4-6h | Report, README, submission package |

---

## Minimum Viable Submission

If you're short on time, focus on:

✅ **Must Have:**
1. Trained CNN model (>85% accuracy)
2. Evaluation metrics (accuracy, precision, recall, F1)
3. Training plots (loss, accuracy)
4. Basic demo script
5. README with results
6. Code on GitHub

⚠️ **Can Skip:**
- CRNN model
- Transfer learning
- SNR robustness tests
- Raspberry Pi deployment
- Real-time microphone demo

---

## Need Help?

Check:
- `README.md` - Full documentation
- `configs/config.yaml` - All settings
- Notebooks in `notebooks/` - Examples
- Error logs in `experiments/logs/`

---

## Success Checklist

- [ ] Environment set up
- [ ] Datasets downloaded
- [ ] Data preprocessed
- [ ] CNN trained (>85% accuracy)
- [ ] Evaluation complete
- [ ] Plots generated
- [ ] Code on GitHub
- [ ] README updated with results
- [ ] Report written
- [ ] Demo video recorded (optional)
- [ ] Submission ready

**Good luck! 🚀**
