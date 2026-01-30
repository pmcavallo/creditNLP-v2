# CreditNLP v2: DPO Alignment for Output Format Control

Fine-tuned LLM for startup default risk prediction with Direct Preference Optimization (DPO) to ensure parseable outputs.

## The Problem

CreditNLP v1 achieved 93.9% accuracy but only 33% of outputs were parseable. The model learned to be verbose for NO_DEFAULT predictions instead of returning clean labels.

## The Solution

DPO alignment trains the model to prefer concise outputs ("DEFAULT" / "NO_DEFAULT") over verbose explanations.

## What's New in v2

| Component | Purpose |
|-----------|---------|
| Manual DPO Loss | Implement loss function from scratch in PyTorch |
| Custom Eval Loop | No Trainer abstraction - full control |
| Observability Stack | Logging, metrics, drift detection |
| Preference Dataset | 500 synthetic pairs for alignment |

## Results

| Metric | Baseline | v1 | v2 |
|--------|----------|-----|-----|
| Accuracy | 60% | 93.9% | TBD |
| Parseable | 100% | 33% | Target: 95%+ |
| Effective Accuracy | 60% | 31% | Target: 85%+ |

## Project Structure

```
src/
├── pytorch/        # Manual DPO implementation
│   ├── dpo_loss.py
│   ├── log_probs.py
│   ├── data_collator.py
│   └── eval_loop.py
└── observability/  # Production monitoring
    ├── training_logger.py
    ├── parseability_tracker.py
    ├── metrics.py
    └── sample_logger.py

notebooks/          # Training notebook
data/               # Preference dataset
docs/               # Design decisions, governance
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run training
python train_dpo.py
```

## Key Design Decisions

- **DPO over prompting**: Permanent fix in weights, not ongoing prompt mitigation
- **Manual PyTorch**: Debug at framework level, not API level
- **Bank-grade observability**: Timestamped JSONL logs for audit trails

See `docs/DESIGN_DECISIONS.md` for full rationale.

## Author

**Paulo Cavallo**  
Senior Credit Risk Model Developer | AI Orchestration  
Building AI systems for regulated industries with SR 11-7 rigor

## Related Projects

- [CreditNLP v1](https://github.com/pmcavallo/CreditNLP) - Original fine-tuning
- [AutoDoc AI](https://github.com/pmcavallo/autodoc-ai) - Multi-agent RAG
- [MCP Banking](https://github.com/pmcavallo/mcp_banking_workflows) - Model risk tools
