# Modal GPU Training Setup Guide

This guide will help you run your Nigehbaan Ear training on Modal's cloud GPUs for **2-3x faster training** compared to Google Colab.

---

## Why Use Modal?

| Feature | Google Colab Free | Modal with A10G |
|---------|------------------|-----------------|
| GPU | T4 (16GB) | A10G (24GB) |
| Speed | 1-2 hours | **20-40 minutes** |
| Disconnections | Yes (after 12h) | No |
| Cost | Free | **~$0.50-$1.00 total** |
| Reliability | Variable | Dedicated |

---

## Setup Steps (5 minutes)

### 1. Install Modal

```powershell
pip install modal
```

### 2. Create Modal Account & Get Token

```powershell
modal setup
```

This will:
- Open your browser to create a free Modal account
- Generate an authentication token
- Save it to your computer

**Free credits:** Modal gives you $30 free credits when you sign up!

### 3. Run Training

```powershell
modal run modal_train.py
```

That's it! The script will:
1. ✓ Clone your GitHub repo
2. ✓ Download the HuggingFace dataset
3. ✓ Process audio files
4. ✓ Train the CNN model on A10G GPU
5. ✓ Save the best model automatically

---

## What Happens During Training

```
Starting Modal Training
├── GPU: A10G (24GB VRAM)
├── Estimated time: 20-40 minutes
├── Cost: ~$0.50-$1.00
├── 
├── [1/10] Downloading dataset from HuggingFace... ✓
├── [2/10] Processing 180K audio files... ✓
├── [3/10] Creating train/val/test splits... ✓
├── [4/10] Training Epoch 1/10... [████████░░] 80%
├── [5/10] Training Epoch 2/10... [████░░░░░░] 40%
│   ...
├── [9/10] Training Epoch 10/10... ✓
└── [10/10] Saving best model... ✓

Training Completed!
Best Validation F1: 0.9956
Model saved to Modal volume
```

---

## GPU Options

You can change the GPU in `modal_train.py` line 36:

```python
gpu="A10G",  # Options: "T4", "A10G", "A100"
```

| GPU | Speed vs Colab | Cost/hour | Total Cost | Recommended |
|-----|----------------|-----------|------------|-------------|
| T4 | 1x | $0.60 | $0.60-$1.20 | ❌ Same as Colab |
| A10G | **2-3x faster** | $1.10 | $0.40-$0.80 | ✅ **Best choice** |
| A100 | 5-7x faster | $4.00 | $0.70-$1.40 | ⚠️ Overkill |

**Recommendation:** Use **A10G** - best balance of speed and cost.

---

## After Training

### Download Model

```powershell
# Download from Modal volume to local
modal volume get nigehbaan-data nigehbaan-ear/checkpoints/best_model_modal.pth
```

### View Training Logs

Modal provides a web dashboard to monitor training in real-time:
- Go to https://modal.com/apps
- Click on "nigehbaan-ear-training"
- View live logs, GPU usage, and progress

---

## Parallel Training Strategy

Since you're already running training on Colab (Epoch 8/10, almost done), here's the smart approach:

### Option A: Wait for Colab to Finish (Recommended if at Epoch 8+)
- Colab is 80% done (~20-30 min remaining)
- Let it finish, evaluate results
- If results are good → Done!
- If need to retrain with ESC-50 → Use Modal for round 2

### Option B: Run Both in Parallel (If Colab is early)
- Keep Colab running as backup
- Start Modal training simultaneously  
- Whichever finishes first with good results, use that
- Modal will likely finish 2-3x faster

### Option C: Stop Colab, Use Modal Only
- Stop Colab training
- Start fresh on Modal with A10G
- Faster completion, but loses Colab progress

---

## Troubleshooting

### "modal: command not found"
```powershell
pip install modal
```

### "Authentication failed"
```powershell
modal setup
# Follow the browser prompts to log in
```

### "HuggingFace dataset download failed"
Add HuggingFace token (if dataset requires auth):
```powershell
modal secret create huggingface-secret HF_TOKEN=your_token_here
```

### Training too slow on T4?
Change line 36 in `modal_train.py`:
```python
gpu="A10G",  # Instead of "T4"
```

---

## Cost Breakdown

**A10G GPU Training:**
- GPU cost: $1.10/hour
- Training time: 20-40 minutes
- **Total: $0.40-$0.80**

**Free credits:** Modal gives $30 free on signup, so your first ~30 training runs are FREE!

---

## Commands Cheat Sheet

```powershell
# Setup (one time)
pip install modal
modal setup

# Start training
modal run modal_train.py

# Download trained model
modal volume get nigehbaan-data nigehbaan-ear/checkpoints/best_model_modal.pth

# View Modal dashboard
# Go to: https://modal.com/apps

# Stop training (if needed)
# Press Ctrl+C in terminal, or stop from dashboard
```

---

## Next Steps After Training

1. **Download model** from Modal
2. **Run evaluation** with confusion matrix
3. **Compare** with Colab results (if both completed)
4. **Choose best model** based on F1 score
5. **Submit project** 🎉

---

## Questions?

- Modal Docs: https://modal.com/docs
- Modal Support: support@modal.com
- Your training is at: https://modal.com/apps

Good luck! 🚀
