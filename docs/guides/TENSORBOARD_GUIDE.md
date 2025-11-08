# TensorBoard Monitoring Guide

## Quick Start

### 1. Start Training
```bash
python project1_whisper_train.py
```

### 2. Launch TensorBoard (in separate terminal)
```bash
tensorboard --logdir=./logs
```

### 3. Open in Browser
Navigate to: **http://localhost:6006**

## What to Monitor

### 📉 Loss Curves (SCALARS Tab)

#### Training Loss (`train/loss`)
- **What it shows**: How well model fits training data
- **Expected**: Steady decrease over epochs
- **Good**: Smooth downward curve
- **Bad**: Flat line or increasing

#### Evaluation Loss (`eval/loss`)
- **What it shows**: How well model generalizes
- **Expected**: Decreases with training loss
- **Good**: Follows training loss closely
- **Bad**: Increases while training loss decreases (overfitting)

### 📊 WER - Word Error Rate (`eval/wer`)
- **What it shows**: Transcription accuracy (0.0 = perfect, 1.0 = all wrong)
- **Expected**: Decreases over epochs
- **Target**: 
  - < 0.3 (30%) = Good for small datasets
  - < 0.2 (20%) = Very good
  - < 0.1 (10%) = Excellent

### 📈 Learning Rate (`train/learning_rate`)
- **What it shows**: Current learning rate
- **Expected**: 
  - Warmup: Increases from 0 to max LR (first 3-5% of training)
  - Main: Gradually decreases (linear decay)
- **Check**: Should start low, ramp up, then decay

### 🎯 Gradient Norm (`train/grad_norm`)
- **What it shows**: Size of gradients during training
- **Expected**: Stable, not exploding
- **Good**: Values between 0.1 - 10
- **Bad**: 
  - > 100 (exploding gradients)
  - Near 0 (vanishing gradients)

### ⚡ Training Speed
- **`train/samples_per_second`**: Training throughput
- **`train/steps_per_second`**: Step speed
- **Expected**: Consistent across training

## Interpreting Results

### ✅ Good Training Pattern
```
Epoch 1: train_loss=5.2, eval_loss=4.8, wer=0.65
Epoch 2: train_loss=4.1, eval_loss=3.9, wer=0.52
Epoch 3: train_loss=3.3, eval_loss=3.2, wer=0.41
Epoch 4: train_loss=2.8, eval_loss=2.7, wer=0.35
Epoch 5: train_loss=2.4, eval_loss=2.5, wer=0.28
```
**Signs**: Steady decrease in all metrics, eval follows train closely

### ⚠️ Overfitting Pattern
```
Epoch 1: train_loss=5.2, eval_loss=4.8, wer=0.65
Epoch 2: train_loss=3.8, eval_loss=4.1, wer=0.58
Epoch 3: train_loss=2.5, eval_loss=4.5, wer=0.62
Epoch 4: train_loss=1.8, eval_loss=5.2, wer=0.71
```
**Signs**: Train loss decreases but eval loss increases
**Solution**: 
- Use larger dataset
- Reduce epochs
- Add regularization (increase weight_decay)

### ❌ No Learning Pattern
```
Epoch 1: train_loss=5.2, eval_loss=4.8, wer=0.85
Epoch 2: train_loss=5.1, eval_loss=4.9, wer=0.84
Epoch 3: train_loss=5.0, eval_loss=4.8, wer=0.86
Epoch 4: train_loss=5.1, eval_loss=4.9, wer=0.85
```
**Signs**: Metrics barely change
**Possible Causes** (should be fixed now):
- Learning rate too low ✅ Fixed: Increased to 1e-5 - 2e-5
- No language conditioning ✅ Fixed: Added German conditioning
- Bad data ✅ Fixed: Added filtering

## TensorBoard Features

### Compare Runs
1. Train with different hyperparameters
2. Each run creates new log folder
3. TensorBoard shows all runs together
4. Compare WER/loss across experiments

### Smoothing
- Slider in top-left (default: 0.6)
- Increase for noisy curves
- Decrease to see raw values

### Download Data
- Click download icon on any plot
- Get CSV/JSON of metrics
- Use for papers/reports

## Advanced Usage

### Multiple Experiments
```bash
# Run 1: Small LR
python project1_whisper_train.py  # Logs to ./logs/run_1

# Run 2: Large LR  
python project1_whisper_train.py  # Logs to ./logs/run_2

# View both
tensorboard --logdir=./logs
```

### Remote Access
```bash
# On server
tensorboard --logdir=./logs --host=0.0.0.0 --port=6006

# On local machine
ssh -L 6006:localhost:6006 user@server
# Then open http://localhost:6006
```

### Custom Port
```bash
tensorboard --logdir=./logs --port=6007
```

## Troubleshooting

### "No dashboards are active"
- **Cause**: No logs yet or wrong directory
- **Fix**: 
  - Check logs exist: `ls -la ./logs`
  - Verify training started
  - Wait a few seconds for first log

### Plots not updating
- **Cause**: Browser cache
- **Fix**: 
  - Refresh page (Ctrl+R)
  - Clear browser cache
  - Restart TensorBoard

### Port already in use
- **Cause**: TensorBoard already running
- **Fix**: 
  - Kill existing: `pkill tensorboard`
  - Or use different port: `--port=6007`

## Best Practices

1. **Start TensorBoard before training** - Don't miss early metrics
2. **Keep it running** - Real-time monitoring is powerful
3. **Check every epoch** - Catch issues early
4. **Save screenshots** - Document good/bad runs
5. **Compare experiments** - Learn what works

## Key Metrics Summary

| Metric | Good | Concerning | Critical |
|--------|------|------------|----------|
| **WER** | < 0.3 | 0.3 - 0.6 | > 0.6 |
| **Eval Loss** | Decreasing | Flat | Increasing |
| **Grad Norm** | 0.1 - 10 | 10 - 100 | > 100 |
| **LR** | Smooth curve | Jumpy | Constant |

## Example Session

```bash
# Terminal 1: Start training
cd /home/saad/dev/ai-career-project
python project1_whisper_train.py

# Terminal 2: Start TensorBoard
tensorboard --logdir=./logs

# Terminal 3: Monitor GPU
watch -n 1 nvidia-smi

# Browser: Open http://localhost:6006
# Watch WER decrease over epochs!
```

## What Success Looks Like

After 8-10 epochs with medium dataset:
- ✅ WER: 0.15 - 0.30 (15-30% error)
- ✅ Eval loss: 1.5 - 2.5
- ✅ Smooth loss curves
- ✅ No overfitting (eval follows train)
- ✅ Stable gradients

**Then**: Test on real German audio and celebrate! 🎉
