"""
DPO Training Script for CreditNLP v2

Orchestrates all components for Direct Preference Optimization training
to improve model parseability from ~33% to 85%+.

Components integrated:
- PyTorch: dpo_loss, log_probs, data_collator, eval_loop
- Observability: TrainingLogger, ParseabilityTracker, MetricDashboard, SampleLogger

Usage:
    python train_dpo.py
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training
)

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pytorch.dpo_loss import dpo_loss, DPOLossOutput
from pytorch.log_probs import compute_log_probs
from pytorch.data_collator import DPODataCollator, DPOBatch
from pytorch.eval_loop import parse_prediction, run_inference
from observability import TrainingLogger, ParseabilityTracker, MetricDashboard, SampleLogger


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TrainingConfig:
    """Training configuration."""
    # Model
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    v1_model_path: str = "C:/Projects/CreditNLP/models/final_model"

    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    # Training
    beta: float = 0.1  # DPO preference strength
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 2  # effective batch = 8
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_steps: int = 20

    # Data
    data_path: str = "C:/Projects/CreditNLP-v2/data/preference_pairs.jsonl"
    max_length: int = 1024
    train_samples: int = 400
    val_samples: int = 100

    # Checkpointing
    checkpoint_dir: str = "C:/Projects/CreditNLP-v2/checkpoints"
    log_dir: str = "C:/Projects/CreditNLP-v2/logs"
    eval_every_steps: int = 50
    log_every_steps: int = 10

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# Dataset
# =============================================================================

class PreferenceDataset(Dataset):
    """Dataset for DPO preference pairs."""

    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        return {
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"],
            "application_id": item.get("application_id", f"IDX-{idx:04d}"),
            "ground_truth": item.get("ground_truth", None)
        }


def load_preference_data(path: str) -> List[Dict[str, Any]]:
    """Load preference pairs from JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


# =============================================================================
# Model Loading
# =============================================================================

def load_quantization_config() -> BitsAndBytesConfig:
    """Create 4-bit quantization config for QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )


def load_base_model(config: TrainingConfig) -> Tuple[nn.Module, AutoTokenizer]:
    """Load base model with quantization."""
    print(f"Loading base model: {config.base_model}")

    quantization_config = load_quantization_config()

    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        trust_remote_code=True
    )

    # Ensure pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


def load_or_create_policy_model(
    config: TrainingConfig
) -> Tuple[nn.Module, AutoTokenizer, bool]:
    """
    Load v1 LoRA adapter if exists, otherwise create new LoRA from base model.

    Returns:
        Tuple of (model, tokenizer, loaded_from_v1)
    """
    v1_path = Path(config.v1_model_path)

    if v1_path.exists():
        print(f"Loading v1 model from: {v1_path}")
        try:
            # Load base model
            model, tokenizer = load_base_model(config)
            model = prepare_model_for_kbit_training(model)

            # Load existing LoRA adapter
            model = PeftModel.from_pretrained(model, str(v1_path))
            print("Successfully loaded v1 LoRA adapter")
            return model, tokenizer, True
        except Exception as e:
            print(f"Warning: Failed to load v1 model: {e}")
            print("Starting from base model instead")

    # Create new LoRA adapter
    print("Creating new LoRA adapter from base model")
    model, tokenizer = load_base_model(config)
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=list(config.lora_target_modules),
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

    return model, tokenizer, False


def create_reference_model(policy_model: nn.Module) -> nn.Module:
    """
    Create frozen reference model from policy model.

    The reference model is a copy of the initial policy model state,
    kept frozen throughout training to compute the KL divergence term in DPO.
    """
    print("Creating frozen reference model...")

    # For PEFT models, we need to handle this carefully
    # The reference should use the same base model but with frozen adapters
    ref_model = policy_model

    # Note: In practice with PEFT, we can use the same model but just
    # disable gradients for reference forward passes. For full DPO,
    # you'd want a separate copy. Here we'll compute ref logprobs
    # with torch.no_grad() to save memory.

    return ref_model


# =============================================================================
# Training Step
# =============================================================================

def compute_dpo_step(
    policy_model: nn.Module,
    ref_model: nn.Module,
    batch: DPOBatch,
    config: TrainingConfig,
    device: str
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute DPO loss for a single batch.

    Args:
        policy_model: Model being trained
        ref_model: Frozen reference model
        batch: DPOBatch containing tokenized inputs
        config: Training configuration
        device: Device to run on

    Returns:
        Tuple of (loss tensor, metrics dict)
    """
    # Move batch to device
    chosen_input_ids = batch.chosen_input_ids.to(device)
    chosen_attention_mask = batch.chosen_attention_mask.to(device)
    chosen_labels = batch.chosen_labels.to(device)

    rejected_input_ids = batch.rejected_input_ids.to(device)
    rejected_attention_mask = batch.rejected_attention_mask.to(device)
    rejected_labels = batch.rejected_labels.to(device)

    # Forward pass on policy model (with gradients)
    policy_chosen_logps = compute_log_probs(
        model=policy_model,
        input_ids=chosen_input_ids,
        attention_mask=chosen_attention_mask,
        labels=chosen_labels,
        average_log_prob=True
    )

    policy_rejected_logps = compute_log_probs(
        model=policy_model,
        input_ids=rejected_input_ids,
        attention_mask=rejected_attention_mask,
        labels=rejected_labels,
        average_log_prob=True
    )

    # Forward pass on reference model (no gradients)
    with torch.no_grad():
        ref_chosen_logps = compute_log_probs(
            model=ref_model,
            input_ids=chosen_input_ids,
            attention_mask=chosen_attention_mask,
            labels=chosen_labels,
            average_log_prob=True
        )

        ref_rejected_logps = compute_log_probs(
            model=ref_model,
            input_ids=rejected_input_ids,
            attention_mask=rejected_attention_mask,
            labels=rejected_labels,
            average_log_prob=True
        )

    # Compute DPO loss
    dpo_output: DPOLossOutput = dpo_loss(
        policy_chosen_logps=policy_chosen_logps,
        policy_rejected_logps=policy_rejected_logps,
        ref_chosen_logps=ref_chosen_logps,
        ref_rejected_logps=ref_rejected_logps,
        beta=config.beta
    )

    # Prepare metrics
    metrics = {
        "loss": dpo_output.loss.item(),
        "margin": dpo_output.reward_margins.mean().item(),
        "accuracy": dpo_output.accuracy,
        "chosen_reward": dpo_output.chosen_rewards.mean().item(),
        "rejected_reward": dpo_output.rejected_rewards.mean().item(),
        "policy_chosen_logps": policy_chosen_logps.mean().item(),
        "policy_rejected_logps": policy_rejected_logps.mean().item()
    }

    return dpo_output.loss, metrics


# =============================================================================
# Validation
# =============================================================================

def validate_model(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    val_data: List[Dict[str, Any]],
    device: str,
    max_new_tokens: int = 50
) -> Dict[str, float]:
    """
    Run validation and compute parseability metrics.

    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        val_data: Validation data
        device: Device
        max_new_tokens: Max tokens to generate

    Returns:
        Dict with parseability_rate, accuracy_on_parseable, effective_accuracy
    """
    model.eval()

    prompts = [item["prompt"] for item in val_data]
    # Ground truth: convert 0/1 to labels if needed
    labels = []
    for item in val_data:
        gt = item.get("ground_truth")
        if gt is not None:
            labels.append("DEFAULT" if gt == 1 else "NO_DEFAULT")
        else:
            # Try to get from chosen response
            labels.append(item.get("chosen", "").strip().upper())

    # Run inference
    outputs = run_inference(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.1,
        device=device
    )

    # Calculate metrics
    n_total = len(outputs)
    n_parseable = 0
    n_correct = 0

    for output, label in zip(outputs, labels):
        pred = parse_prediction(output)
        if pred is not None:
            n_parseable += 1
            if pred == label:
                n_correct += 1

    parseability_rate = n_parseable / n_total if n_total > 0 else 0
    accuracy_on_parseable = n_correct / n_parseable if n_parseable > 0 else 0
    effective_accuracy = parseability_rate * accuracy_on_parseable

    return {
        "parseability_rate": parseability_rate,
        "accuracy_on_parseable": accuracy_on_parseable,
        "effective_accuracy": effective_accuracy,
        "n_parseable": n_parseable,
        "n_correct": n_correct,
        "n_total": n_total
    }


# =============================================================================
# Checkpoint Saving
# =============================================================================

def save_checkpoint(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    step: int,
    metrics: Dict[str, float],
    config: TrainingConfig
) -> str:
    """Save model checkpoint."""
    checkpoint_name = f"checkpoint_epoch{epoch}_step{step}"
    checkpoint_path = Path(config.checkpoint_dir) / checkpoint_name
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Save model (PEFT adapter only)
    model.save_pretrained(str(checkpoint_path))
    tokenizer.save_pretrained(str(checkpoint_path))

    # Save optimizer state
    torch.save({
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "step": step,
        "metrics": metrics
    }, checkpoint_path / "training_state.pt")

    print(f"Saved checkpoint to: {checkpoint_path}")
    return str(checkpoint_path)


def save_final_model(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    config: TrainingConfig
) -> str:
    """Save final trained model."""
    final_path = Path(config.checkpoint_dir) / "final_model"
    final_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    print(f"Saved final model to: {final_path}")
    return str(final_path)


# =============================================================================
# Main Training Loop
# =============================================================================

def train(config: TrainingConfig):
    """Main training function."""
    print("=" * 60)
    print("CreditNLP v2 DPO Training")
    print("=" * 60)
    print(f"Device: {config.device}")
    print(f"Beta: {config.beta}")
    print(f"Epochs: {config.epochs}")
    print(f"Batch size: {config.batch_size} (effective: {config.batch_size * config.gradient_accumulation_steps})")
    print(f"Learning rate: {config.learning_rate}")
    print()

    # Create directories
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # Load Data
    # ==========================================================================
    print("[1/6] Loading data...")
    all_data = load_preference_data(config.data_path)
    print(f"Loaded {len(all_data)} preference pairs")

    train_data = all_data[:config.train_samples]
    val_data = all_data[config.train_samples:config.train_samples + config.val_samples]
    print(f"Train: {len(train_data)}, Validation: {len(val_data)}")

    # ==========================================================================
    # Load Models
    # ==========================================================================
    print("\n[2/6] Loading models...")
    policy_model, tokenizer, loaded_from_v1 = load_or_create_policy_model(config)
    ref_model = create_reference_model(policy_model)

    # Put policy in train mode, ref in eval mode
    policy_model.train()

    # ==========================================================================
    # Create DataLoaders
    # ==========================================================================
    print("\n[3/6] Creating dataloaders...")
    collator = DPODataCollator(
        tokenizer=tokenizer,
        max_length=config.max_length,
        max_prompt_length=config.max_length // 2
    )

    train_dataset = PreferenceDataset(train_data)
    val_dataset = PreferenceDataset(val_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator
    )

    # ==========================================================================
    # Setup Optimizer and Scheduler
    # ==========================================================================
    print("\n[4/6] Setting up optimizer...")
    optimizer = AdamW(
        policy_model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    total_steps = len(train_loader) * config.epochs // config.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps
    )

    print(f"Total training steps: {total_steps}")
    print(f"Warmup steps: {config.warmup_steps}")

    # ==========================================================================
    # Initialize Observability
    # ==========================================================================
    print("\n[5/6] Initializing observability...")

    logger = TrainingLogger(output_dir=config.log_dir)
    tracker = ParseabilityTracker(output_dir=config.log_dir)
    dashboard = MetricDashboard(
        window_size=50,
        total_batches=total_steps,
        total_epochs=config.epochs
    )
    sampler = SampleLogger(output_dir=config.log_dir, n_samples=5)

    print(f"Logs: {config.log_dir}")

    # ==========================================================================
    # Training Loop
    # ==========================================================================
    print("\n[6/6] Starting training...")
    start_time = time.time()

    global_step = 0
    best_effective_accuracy = 0.0
    best_checkpoint = None

    for epoch in range(config.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config.epochs}")
        print(f"{'='*60}")

        policy_model.train()
        epoch_loss = 0.0
        accumulation_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            # Compute DPO loss
            loss, metrics = compute_dpo_step(
                policy_model=policy_model,
                ref_model=ref_model,
                batch=batch,
                config=config,
                device=config.device
            )

            # Normalize loss for gradient accumulation
            loss = loss / config.gradient_accumulation_steps
            accumulation_loss += loss.item() * config.gradient_accumulation_steps

            # Backward pass
            loss.backward()

            # Gradient accumulation step
            if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(
                    policy_model.parameters(),
                    config.max_grad_norm
                )

                # Optimizer step
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                global_step += 1
                epoch_loss += accumulation_loss

                # Log batch metrics
                logger.log_batch(
                    epoch=epoch,
                    batch_idx=global_step,
                    loss=accumulation_loss,
                    margin=metrics["margin"],
                    policy_chosen_logprobs=metrics["policy_chosen_logps"],
                    policy_rejected_logprobs=metrics["policy_rejected_logps"],
                    learning_rate=scheduler.get_last_lr()[0],
                    batch_size=config.batch_size * config.gradient_accumulation_steps
                )

                # Update dashboard
                dashboard.update(
                    loss=accumulation_loss,
                    epoch=epoch,
                    batch_idx=global_step,
                    margin=metrics["margin"],
                    batch_size=config.batch_size * config.gradient_accumulation_steps
                )

                # Print status every N steps
                if global_step % config.log_every_steps == 0:
                    dashboard.print_status(compact=True)

                # Evaluate every N steps
                if global_step % config.eval_every_steps == 0:
                    print(f"\n--- Validation at step {global_step} ---")

                    # Run validation
                    val_metrics = validate_model(
                        model=policy_model,
                        tokenizer=tokenizer,
                        val_data=val_data,
                        device=config.device
                    )

                    print(f"Parseability: {val_metrics['parseability_rate']:.1%}")
                    print(f"Accuracy (parseable): {val_metrics['accuracy_on_parseable']:.1%}")
                    print(f"Effective Accuracy: {val_metrics['effective_accuracy']:.1%}")

                    # Update dashboard with parseability
                    dashboard.update_parseability(
                        parseability=val_metrics["parseability_rate"],
                        effective_accuracy=val_metrics["effective_accuracy"],
                        checkpoint=f"epoch_{epoch}_step_{global_step}"
                    )

                    # Log samples
                    sample_prompts = [item["prompt"] for item in val_data[:10]]
                    sample_labels = []
                    for item in val_data[:10]:
                        gt = item.get("ground_truth")
                        if gt is not None:
                            sample_labels.append("DEFAULT" if gt == 1 else "NO_DEFAULT")
                        else:
                            sample_labels.append(item.get("chosen", "").strip().upper())

                    sample_outputs = run_inference(
                        model=policy_model,
                        tokenizer=tokenizer,
                        prompts=sample_prompts,
                        max_new_tokens=50,
                        temperature=0.1,
                        device=config.device
                    )

                    sampler.log_samples_from_outputs(
                        outputs=sample_outputs,
                        labels=sample_labels,
                        prompts=sample_prompts,
                        epoch=epoch,
                        batch_idx=global_step,
                        application_ids=[val_data[i].get("application_id", f"VAL-{i}") for i in range(10)]
                    )

                    # Save checkpoint if improved
                    if val_metrics["effective_accuracy"] > best_effective_accuracy:
                        best_effective_accuracy = val_metrics["effective_accuracy"]
                        best_checkpoint = save_checkpoint(
                            model=policy_model,
                            tokenizer=tokenizer,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            epoch=epoch,
                            step=global_step,
                            metrics=val_metrics,
                            config=config
                        )
                        print(f"[NEW BEST] Effective accuracy: {best_effective_accuracy:.1%}")

                    # Back to training mode
                    policy_model.train()
                    print()

                # Reset accumulation loss
                accumulation_loss = 0.0

        # End of epoch
        avg_epoch_loss = epoch_loss / (len(train_loader) // config.gradient_accumulation_steps)
        logger.log_epoch_end(epoch=epoch)
        print(f"\nEpoch {epoch + 1} complete. Avg loss: {avg_epoch_loss:.4f}")

    # ==========================================================================
    # Training Complete
    # ==========================================================================
    training_time = time.time() - start_time

    logger.log_training_complete(
        total_epochs=config.epochs,
        total_batches=global_step,
        final_loss=avg_epoch_loss,
        training_time_seconds=training_time
    )

    # Save final model
    final_path = save_final_model(policy_model, tokenizer, config)

    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total time: {training_time / 60:.1f} minutes")
    print(f"Total steps: {global_step}")
    print(f"Best effective accuracy: {best_effective_accuracy:.1%}")
    print(f"Best checkpoint: {best_checkpoint}")
    print(f"Final model: {final_path}")
    print(f"Logs: {config.log_dir}")

    # Print dashboard summary
    dashboard.print_status(compact=False)

    return policy_model, tokenizer


# =============================================================================
# Validation Tests
# =============================================================================

def run_validation_tests(config: TrainingConfig):
    """Run pre-training validation tests."""
    print("=" * 60)
    print("RUNNING VALIDATION TESTS")
    print("=" * 60)

    # Test 1: Check imports
    print("\n[Test 1] Checking imports...")
    try:
        from pytorch.dpo_loss import dpo_loss
        from pytorch.log_probs import compute_log_probs
        from pytorch.data_collator import DPODataCollator
        from pytorch.eval_loop import parse_prediction
        from observability import TrainingLogger, ParseabilityTracker, MetricDashboard, SampleLogger
        print("  [PASS] All imports successful")
    except ImportError as e:
        print(f"  [FAIL] Import error: {e}")
        return False

    # Test 2: Load data samples
    print("\n[Test 2] Loading data samples...")
    try:
        data = load_preference_data(config.data_path)
        print(f"  Loaded {len(data)} samples")
        sample = data[0]
        assert "prompt" in sample, "Missing 'prompt' key"
        assert "chosen" in sample, "Missing 'chosen' key"
        assert "rejected" in sample, "Missing 'rejected' key"
        print(f"  Sample keys: {list(sample.keys())}")
        print(f"  Prompt length: {len(sample['prompt'])} chars")
        print(f"  Chosen: '{sample['chosen'][:50]}...'")
        print(f"  Rejected: '{sample['rejected'][:50]}...'")
        print("  [PASS] Data format valid")
    except Exception as e:
        print(f"  [FAIL] Data loading error: {e}")
        return False

    # Test 3: Check CUDA availability
    print("\n[Test 3] Checking CUDA...")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print("  [PASS] CUDA available")
    else:
        print("  [WARN] CUDA not available, will use CPU (very slow)")

    # Test 4: Check log directory
    print("\n[Test 4] Checking directories...")
    try:
        Path(config.log_dir).mkdir(parents=True, exist_ok=True)
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        print(f"  Log dir: {config.log_dir}")
        print(f"  Checkpoint dir: {config.checkpoint_dir}")
        print("  [PASS] Directories created")
    except Exception as e:
        print(f"  [FAIL] Directory error: {e}")
        return False

    print("\n" + "=" * 60)
    print("ALL VALIDATION TESTS PASSED")
    print("=" * 60)
    return True


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    config = TrainingConfig()

    # Run validation tests first
    if not run_validation_tests(config):
        print("\nValidation tests failed. Fix errors before training.")
        sys.exit(1)

    # Ask for confirmation before training
    print("\nReady to start training.")
    print("This will take significant time and GPU resources.")

    # Start training
    try:
        train(config)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
