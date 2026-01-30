# CreditNLP v2 Training on Google Colab

## Quick Start

**File:** `CreditNLP_v2_Constrained_Training.ipynb`

**Time:** ~45 minutes on free T4 GPU  
**Cost:** $0

### Steps to Train

1. **Upload to Colab**
   - https://colab.research.google.com
   - File → Upload notebook
   - Select `CreditNLP_v2_Constrained_Training.ipynb`

2. **Enable GPU**
   - Runtime → Change runtime type
   - Hardware accelerator: **T4 GPU**
   - Save

3. **Upload Files** (when notebook prompts)
   - `data/preference_pairs.jsonl`
   - `src/pytorch/*.py` (5 files)
   - `src/observability/*.py` (5 files)

4. **Run All Cells**
   - Runtime → Run all
   - **IMPORTANT:** After cell 1 installs packages, Runtime → Restart runtime
   - Then continue running from cell 2

5. **Download Results**
   - Auto-downloads `results.zip`

---

## What You Need to Upload

```
data/preference_pairs.jsonl          (1.04 MB)
src/pytorch/dpo_loss.py
src/pytorch/log_probs.py
src/pytorch/data_collator.py
src/pytorch/eval_loop.py
src/pytorch/__init__.py
src/observability/training_logger.py
src/observability/parseability_tracker.py
src/observability/metrics.py
src/observability/sample_logger.py
src/observability/__init__.py
```

---

## Troubleshooting

### "bitsandbytes CUDA Setup Failed"
1. After cell 1 (package install) completes
2. Go to: **Runtime → Restart runtime**
3. Skip cell 1, run from cell 2 onwards

### "No GPU detected"
→ Runtime → Change runtime type → T4 GPU → Save

### "Import error"
→ Make sure you uploaded all files from `src/pytorch/` and `src/observability/`

---

## What You Get

**Checkpoints:** Best model + final model  
**Logs:** Training metrics, parseability progression, sample predictions

**Target:**
- Parseability: 33% → 85%+
- Accuracy: 90%+
