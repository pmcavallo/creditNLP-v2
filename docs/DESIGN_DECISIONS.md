# Design Decisions Log

**Project:** CreditNLP v2 - DPO Alignment for Output Formatting  
**Developer:** Paulo Cavallo, Senior Credit Risk Model Developer  
**Last Updated:** January 26, 2026

---

## Purpose

This document records key technical and architectural decisions made during CreditNLP v2 development. Each decision includes rationale, alternatives considered, and the reason for selection. This supports SR 11-7 model validation requirements by providing "developmental evidence" and demonstrating conceptual soundness.

**Regulatory Context:** SR 11-7 requires documentation detailed enough that "parties unfamiliar with a model can understand how the model operates, its limitations, and its key assumptions."

---

## Model Architecture Decisions

### Decision: Base Model Selection (Dec 2024)

**Decision:** Use Mistral-7B-Instruct-v0.3 as foundation model  
**Date:** December 2024  
**Decided by:** Paulo Cavallo

**Rationale:**
- Proven performance on instruction-following tasks
- 7B parameter size balances capability with computational efficiency
- Strong instruction-following reduces need for heavy fine-tuning
- Accessible for local development and deployment
- Active community support and documentation

**Alternatives Considered:**
- Llama-2-7B: Good performance but older architecture
- Gemma-7B: Strong option but less established at decision time
- Phi-2/Phi-3: Smaller but potentially insufficient for credit reasoning

**Why Rejected:**
- Llama-2: Mistral showed better instruction-following in initial tests
- Gemma: Less community knowledge/examples for credit tasks
- Phi models: Risk of insufficient capacity for complex credit narratives

**Validation:** v1 results (93.9% accuracy) confirmed base model selection was sound

---

### Decision: LoRA vs Full Fine-Tuning (Dec 2024)

**Decision:** Use LoRA (Low-Rank Adaptation) with QLoRA quantization  
**Date:** December 2024  
**Decided by:** Paulo Cavallo

**Rationale:**
- Parameter efficient: trains <1% of model parameters
- Maintains base model knowledge while adapting to task
- Computationally feasible on consumer hardware
- Industry standard for LLM adaptation
- Easier to iterate and experiment

**Configuration:**
- r=8 (rank)
- alpha=16 (scaling factor)
- Target modules: q_proj, k_proj, v_proj, o_proj (attention layers)
- dropout=0.1

**Alternatives Considered:**
- Full fine-tuning: Update all 7B parameters
- Adapter layers: Additional trainable modules
- Prompt-tuning: Learn soft prompts only

**Why Rejected:**
- Full fine-tuning: Computationally expensive, risks catastrophic forgetting
- Adapters: LoRA provides better performance-to-parameter ratio
- Prompt-tuning: Insufficient for credit classification task complexity

---

## v2 Training Approach Decisions

### Decision: DPO Over Prompting for Parseability Fix (Jan 2026)

**Decision:** Use Direct Preference Optimization (DPO) to fix output formatting  
**Date:** January 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Permanent fix in weights**: DPO removes bad behavior, prompting fights it every inference
- **No ongoing mitigation**: Once trained, outputs are naturally well-formatted
- **Simpler deployment**: No complex prompt engineering in production
- **Demonstrates advanced technique**: Shows understanding beyond basic fine-tuning
- **Interview-relevant**: DPO is cutting-edge alignment technique

**Problem Being Solved:**
- v1 model: 93.9% accurate but only 33% parseable outputs
- Model learned to explain NO_DEFAULT predictions verbosely
- Needed: "DEFAULT" or "NO_DEFAULT" only, no explanations

**Alternatives Considered:**
1. **Prompt engineering**: Add formatting instructions to every prompt
2. **RLHF**: Full reinforcement learning from human feedback
3. **Few-shot examples**: Show desired format in prompt
4. **Post-processing**: Parse/fix outputs programmatically

**Why Rejected:**
1. Prompt engineering: Ongoing fragility, doesn't fix root cause, adds latency
2. RLHF: Requires reward model training, more complex, not necessary for binary preference
3. Few-shot: Increases token costs, still ongoing mitigation not permanent fix
4. Post-processing: Brittle, can't fix unparseable outputs, hides real problem

**Expected Outcome:** 33% → 85%+ parseability while maintaining 90%+ accuracy

---

### Decision: Beta Parameter = 0.1 (Jan 2026)

**Decision:** Set DPO beta hyperparameter to 0.1 (aggressive alignment)  
**Date:** January 26, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- Beta controls preference strength: lower = stronger alignment
- v1's parseability issue needs strong correction (33% → 85%+)
- Cost of wrong beta: conservative (high beta) = insufficient correction
- Benefit of aggressive beta: ensures behavior shift in weights

**Trade-offs:**
- Higher beta (0.5): More conservative, gradual shift, may not fix problem
- Lower beta (0.1): Aggressive correction, faster alignment, potential over-correction
- Decision: Prefer over-correction (easy to detect) over under-correction (silent failure)

**Validation Approach:**
- Monitor parseability rate during training
- If over-correction detected (>95% parseable), can adjust
- If under-correction (< 85% parseable), have data to retrain with lower beta

**Alternatives Considered:**
- Beta = 0.5 (conservative, standard default)
- Beta = 0.2 (moderate)
- Beta = 0.05 (very aggressive)

**Why Rejected:**
- 0.5: Risk insufficient correction given severity of v1 issue
- 0.05: Too aggressive, high risk of mode collapse

---

### Decision: Manual PyTorch Implementation Over Trainer (Jan 2026)

**Decision:** Build DPO training loop in raw PyTorch, not using HuggingFace Trainer  
**Date:** January 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Production debugging**: When things break in production, debug at PyTorch level
- **Interview demonstration**: Shows understanding beyond using abstractions
- **Learning objective**: Understand mechanics deeply, not just API calls
- **Custom requirements**: Observability module needs custom training loop integration
- **Flexibility**: Can modify any part of training without framework constraints

**Components Built Manually:**
- DPO loss computation (logsigmoid for numerical stability)
- Sequence log probability calculation
- Data collator with proper padding and masking
- Evaluation loop with parseability tracking
- Training loop with observability integration

**Alternatives Considered:**
- HuggingFace TRL (Transformer Reinforcement Learning) Trainer
- Custom trainer extending HuggingFace base
- Axolotl framework for fine-tuning

**Why Rejected:**
- TRL Trainer: Abstracts away learning, harder to debug, black box behavior
- Custom extension: Still constrained by framework design
- Axolotl: Configuration-based, less control, harder to modify

**Trade-off Accepted:** More implementation work for deeper understanding and control

---

## Technical Implementation Decisions

### Decision: Logsigmoid Over Log(Sigmoid(x)) (Jan 2026)

**Decision:** Use PyTorch's logsigmoid function instead of computing log(sigmoid(x))  
**Date:** January 19, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Numerical stability**: Prevents underflow for extreme negative values
- **Built-in optimization**: PyTorch implementation is numerically stable
- **Standard practice**: Industry best practice for log-sigmoid computation

**Mathematical Explanation:**
- Direct computation: log(sigmoid(x)) = log(1 / (1 + exp(-x)))
- For large negative x: exp(-x) → very large → 1/(...) → very small → log(...) → -inf (underflow)
- Logsigmoid avoids this by computing log-space directly

**Alternatives Considered:**
- Direct computation: log(torch.sigmoid(x))
- Manual implementation with clipping
- Softplus-based computation: -softplus(-x)

**Why Rejected:**
- Direct: Numerical instability risk
- Manual clipping: Unnecessary when built-in function exists
- Softplus: Equivalent but less explicit

**Validation:** Tested with extreme values, logsigmoid remains stable

---

### Decision: Observability Module - Four Component Design (Jan 2026)

**Decision:** Build observability as four separate modules instead of monolithic logger  
**Date:** January 26, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Separation of concerns**: Each module handles one responsibility
- **Bank-grade auditability**: JSONL format for programmatic analysis
- **Crash recovery**: Append-only logs never lose data
- **Interview story**: "I built observability for regulated environments where you need traceable, timestamped logs"

**Four Components:**
1. **TrainingLogger**: All training events (batch metrics, epochs, GPU usage)
2. **ParseabilityTracker**: 33% → 85%+ improvement tracking over time
3. **MetricDashboard**: Real-time console display, best checkpoint tracking
4. **SampleLogger**: Actual model predictions for manual inspection

**Design Pattern:**
- All logs append-only JSONL (one JSON per line)
- Every metric timestamped to millisecond
- Independent modules, can be used/disabled separately
- Fail-safe: logging failure doesn't crash training

**Alternatives Considered:**
- Single monolithic logging class
- CSV-based logging
- Database logging
- MLflow/Weights & Biases integration

**Why Rejected:**
- Monolithic: Harder to maintain, violates single responsibility
- CSV: Not as flexible for nested data, harder to parse programmatically
- Database: Overkill for single-node training, adds complexity
- MLflow/W&B: External dependencies, not demonstrating custom build

---

### Decision: Starting Point - Load v1 Model if Exists (Jan 2026)

**Decision:** If v1 fine-tuned model exists, start DPO from there; else start from base Mistral  
**Date:** January 26, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Continuity**: v1 already learned credit classification (93.9% accuracy)
- **Efficiency**: DPO only needs to fix formatting, not relearn classification
- **Flexibility**: Can still start from base if v1 unavailable
- **Comparison**: Enables clean v1 vs v2 performance comparison

**Implementation:**
```python
v1_path = "C:\\Projects\\CreditNLP\\models\\final_model\\"
if os.path.exists(v1_path):
    model = load_v1_with_lora(v1_path)
else:
    model = load_base_mistral()
```

**Alternatives Considered:**
- Always start from base Mistral
- Require v1 model to exist
- Train v2 from scratch with combined dataset

**Why Rejected:**
- Always base: Wastes v1 learning, longer training
- Require v1: Less flexible, harder to reproduce
- Combined dataset: Can't isolate DPO effect

---

## Development Tools and Governance

### Decision: AI-Assisted Development with Claude Code (Jan 2026)

**Decision:** Use Claude Code as AI coding assistant for productivity acceleration  
**Date:** January 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Industry standard practice**: 90% of Fortune 100 use AI coding tools
- **Banking adoption**: JPMorgan (10-20% SDLC productivity), BofA (20% coding efficiency)
- **Productivity multiplier**: Accelerates implementation without changing design ownership
- **Regulatory alignment**: Banks treat AI coding tools as SDLC productivity tools under operational risk management

**AI Used For:**
- Boilerplate code generation (data loaders, training scaffolding)
- Implementation of validated design specifications
- Unit test creation
- Documentation drafting

**AI NOT Used For:**
- Model architecture decisions (human)
- Loss function design (human)
- Hyperparameter selection (human)
- Business logic (human)
- Design rationale (human)

**Governance Controls:**
- All AI-generated code reviewed by Paulo Cavallo
- Comprehensive testing required
- No proprietary data exposed to AI tools
- Version control captures all changes
- Design decisions documented separately in this file

**Alternatives Considered:**
- Manual coding only
- GitHub Copilot
- Cursor IDE
- Other AI coding assistants

**Why This Approach:**
- Claude Code: Strong reasoning, good at explaining code
- Manual only: Slower, no competitive advantage in interview discussions
- Other tools: Claude Code worked well for development environment

**Regulatory Context:**
- SR 11-7 extended to cover AI systems including code assistants
- Banks treat as operational risk, not model risk
- Zero enforcement actions targeting AI-generated code
- Focus on model outputs, not development tools

**Documentation:**
- Full governance framework in `AI_DEVELOPMENT_GOVERNANCE.md`
- Interview talking points prepared
- Evidence of banking industry practice collected

---

## Data Decisions

### Decision: Preference Pairs from v1 Outputs (Jan 2026)

**Decision:** Generate DPO preference pairs by contrasting v1's good vs bad outputs  
**Date:** January 26, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Realistic examples**: v1 actually produced these patterns
- **Targeted correction**: Chosen = concise labels, Rejected = verbose explanations
- **Efficient**: No need for human preference annotation
- **Validated pattern**: Analyzing v1's 67/100 unparseable outputs showed clear pattern

**Data Generation:**
- 500 preference pairs total
- Each pair: prompt (system + application), chosen (clean label), rejected (verbose)
- Chosen responses: "DEFAULT" or "NO_DEFAULT" matching ground truth
- Rejected responses: 50-150 word explanations mimicking v1 bad behavior
- Preserved 65/35 DEFAULT/NO_DEFAULT class distribution

**Alternatives Considered:**
- Human-written preference pairs
- Synthetic paired data from GPT-4
- Active learning with human feedback
- Using v1 outputs directly without modification

**Why Rejected:**
- Human annotation: Expensive, slow, not necessary for binary formatting preference
- GPT-4 generation: May not capture v1's actual failure modes
- Active learning: Overkill for known failure pattern
- Direct v1 outputs: Want clean preferred responses, not v1's unparseable ones

---

## Risk Management Decisions

### Decision: Bank-Grade Audit Trail Architecture (Jan 2026)

**Decision:** Design observability system to meet SR 11-7 auditability requirements  
**Date:** January 26, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Regulatory context**: 8+ years SR 11-7 validation experience in banking
- **Audit requirements**: Must answer "show me what model predicted for sample X at batch Y"
- **Interview story**: Differentiate from AI engineers who don't understand banking requirements
- **Future-proofing**: Built to regulatory standards from start, not retrofitted

**Requirements Met:**
- Timestamped to millisecond: Every event traceable
- JSONL format: Programmatically analyzable, crash-resistant
- Sample outputs: Can show actual predictions on command
- Version tracking: Know which checkpoint produced which output
- Comprehensive: Training, validation, monitoring all logged

**Design Principles:**
1. Append-only logs (never overwrite)
2. Structured data (JSON, not free text)
3. Minimal overhead (<5% training time)
4. Fail-safe (log errors, don't crash training)
5. Auditability (every metric timestamped and traceable)

**Interview Story:**
> "I built observability for regulated environments where you can't just say 'accuracy improved.' You need traceable, timestamped logs that prove the model is learning what you want it to learn. If a regulator asks 'show me what the model predicted for validation sample 47 at epoch 2 batch 100,' I have that exact prediction logged with timestamp."

---

## Validation Strategy Decisions

### Decision: Proof of Concept Before Production (Jan 2026)

**Decision:** Validate v2 against v1's test set before claiming success  
**Date:** January 26, 2026  
**Decided by:** Paulo Cavallo

**Rationale:**
- **Fair comparison**: Same test data for v1 and v2
- **Clear metrics**: v1 baseline established (33% parseable, 93.9% accurate)
- **Proof of improvement**: Can show 33% → 85%+ parseability with maintained accuracy
- **Interview story**: Have concrete numbers showing improvement

**Success Criteria:**
- Parseability: ≥85% (vs v1's 33%)
- Accuracy on parseable: ≥90% (vs v1's 93.9%)
- Effective accuracy: ≥76% (vs v1's 31%)

**Test Approach:**
1. Run v2 on same 100 test samples v1 used
2. Parse outputs with same logic
3. Compare accuracy on parseable subset
4. Calculate effective accuracy (parseable_rate × accuracy)
5. Document improvement

**Alternative Considered:**
- New test set for v2
- Combined v1+v2 evaluation on larger set
- A/B testing in production

**Why This Approach:**
- Same test set: Fair apples-to-apples comparison
- Established baseline: v1 results already documented
- Clear story: "I improved effective accuracy from 31% to 76%+"

---

## Key Files Referenced

- `PROJECT_PLAN.md` - Overall project objectives and scope
- `SESSION_HANDOFF.md` - Development progress and learnings
- `AI_DEVELOPMENT_GOVERNANCE.md` - AI tool usage and governance
- `../src/observability/` - Observability module implementation
- `../src/pytorch/dpo_loss.py` - DPO loss implementation
- `C:\\Projects\\CreditNLP\\2025-12-23-creditnlp.md` - v1 documentation

---

## Review and Updates

**Document Owner:** Paulo Cavallo  
**Review Frequency:** Updated as major design decisions are made  
**Last Review:** January 26, 2026

**Change Log:**
- Jan 26, 2026: Initial version documenting v2 development decisions
- Jan 26, 2026: Added development tools and governance section
- Jan 26, 2026: Added AI-assisted development decision

---

## For Model Validators

This document provides the "developmental evidence" required by SR 11-7 model validation. Each decision includes:
- What was decided
- Why it was chosen
- What alternatives were considered
- Why alternatives were rejected
- Expected outcomes and validation approach

**For questions about design decisions, contact:**  
Paulo Cavallo  
paulo.cavallo@example.com  
Senior Credit Risk Model Developer
