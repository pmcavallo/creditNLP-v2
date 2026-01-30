# AI-Assisted Development Governance

**Document Version:** 1.0  
**Last Updated:** January 26, 2026  
**Document Owner:** Paulo Cavallo, Senior Credit Risk Model Developer

---

## Overview

CreditNLP v2 development utilized AI coding assistants (Claude Code) as productivity tools under controlled governance framework aligned with SR 11-7 operational risk expectations and current banking industry practice.

**Key Principle:** AI coding assistants are treated as SDLC tools, not as "the model." The credit risk model itself remains subject to full SR 11-7 model risk management requirements regardless of development tool selection.

---

## Regulatory Context

### Industry Practice (2024-2025)

**Major banks publicly report AI coding assistant adoption:**
- **JPMorgan Chase:** "10-20% productivity in SDLC through AI coding assistant tools" (2024 Technology Operations)
- **Bank of America:** "Coding efficiency up 20%" via internal AI assistants (2025, 90% employee adoption)
- **Wells Fargo:** Engineering output increases of 30-35% attributed to AI tools
- **Money20/20 USA 2024:** "Code copilots" identified as key GenAI use case by banking sector

**Regulatory framework:**
- SR 11-7 (Fed/OCC 2011) extended to cover AI systems including code assistants
- AI tools treated as "tools within SDLC" requiring operational risk controls
- No specific regulations prohibiting or requiring special treatment of AI-assisted development
- Focus remains on model validation (outputs), not development tool selection (inputs)

**Guidance sources:**
- Industry AI-MRM frameworks explicitly apply SR 11-7 to "AI systems whose outputs can materially affect models and critical systems, including AI code assistants"
- Training materials for regulated firms list GitHub Copilot and similar tools under code authoring subject to SR 11-7 and FDIC FIL-22
- Zero public enforcement actions (OCC/Fed/FDIC) targeting AI-generated code specifically

---

## Tool Usage Scope

### AI Assistant Deployed

**Tool:** Claude Code (Anthropic)  
**Version:** Latest as of development period  
**Access Method:** Desktop application with API access

### Tasks Where AI Was Used

**✅ AI-Assisted (Productivity Acceleration):**
- Boilerplate code generation (data loaders, training loops)
- Implementation of validated design specifications
- Refactoring and code optimization
- Unit test scaffolding
- Documentation generation and formatting
- Code review for potential bugs or improvements

**❌ NOT AI-Assisted (Human Design Decisions):**
- Model architecture decisions
- Loss function design and mathematical formulation
- Hyperparameter selection and tuning strategy
- Business logic implementation
- Regulatory requirement interpretation
- Design decision rationale
- Model validation approach

### Clear Separation

All architectural and methodological decisions documented in `DESIGN_DECISIONS.md` were made by Paulo Cavallo based on:
- 8+ years credit risk modeling experience
- SR 11-7 model validation expertise
- Deep understanding of DPO training mechanics
- Banking regulatory requirements knowledge

AI tools accelerated implementation of these human-made decisions.

---

## Governance Controls

### Data Restrictions

**Strict data controls enforced:**
- ✅ Only synthetic data used in development environment
- ✅ No proprietary bank data exposed to AI tools
- ✅ No PII or confidential information in prompts or context
- ✅ No customer data, account numbers, or business-sensitive information
- ✅ Development conducted on personal equipment, not bank systems

**Data handling:**
- Training data: SBA-derived synthetic applications (no real borrowers)
- Test data: Generated synthetic examples with invented company names
- No connection to employer systems or data sources during AI-assisted development

### Human Oversight

**All AI-generated code subject to:**

1. **Design Review**
   - Code reviewed against design specifications
   - Architectural decisions validated
   - Implementation approach verified

2. **Code Review**
   - Line-by-line inspection by Paulo Cavallo
   - Logic verification against requirements
   - Edge case identification
   - Performance consideration

3. **Comprehensive Testing**
   - Unit tests for individual functions
   - Integration tests for component interaction
   - End-to-end validation tests
   - Performance benchmarking

4. **Documentation Review**
   - AI-generated docs reviewed for accuracy
   - Technical details verified
   - Alignment with design decisions confirmed

**Approval Authority:** Paulo Cavallo maintains final approval for all code, regardless of AI assistance level.

### Audit Trail

**Version control captures:**
- All code changes with timestamps
- Commit messages documenting purpose
- Review and approval evidence
- Test results validating correctness
- Design decision references

**Files provide traceability:**
- `DESIGN_DECISIONS.md` - Why choices were made
- `AI_DEVELOPMENT_GOVERNANCE.md` - How AI was governed (this document)
- Git history - What changed and when
- Test logs - Validation evidence
- `SESSION_HANDOFF.md` - Development progress and decisions

---

## Risk Mitigation

### Code Quality Assurance

**Multi-layer validation:**

1. **Automated Testing**
   - 285 tests in EvalOps evaluation framework
   - Unit tests for all critical functions
   - Integration tests for component interaction
   - Performance benchmarks

2. **Manual Review**
   - Human review of all AI-generated code
   - Logic verification
   - Edge case analysis
   - Security review

3. **Design Validation**
   - Code validated against design specs
   - Architectural soundness verified
   - Best practices confirmed

4. **Performance Verification**
   - Benchmarking against requirements
   - Resource utilization monitoring
   - Scalability validation

### Model Risk Management

**AI tool usage does NOT change model validation requirements:**

**Model validation focuses on:**
- ✅ Model outputs (predictions, decisions)
- ✅ Conceptual soundness (is the approach valid?)
- ✅ Ongoing monitoring (performance over time)
- ✅ Documentation completeness
- ✅ Limitations and assumptions
- ✅ Independent validation results

**Model validation does NOT focus on:**
- ❌ Which IDE was used
- ❌ Whether AI suggested code
- ❌ Typing speed or productivity tools
- ❌ Code authorship attribution

**SR 11-7 compliance maintained through:**
- Comprehensive model development documentation
- Independent validation of model outputs
- Ongoing performance monitoring
- Clear documentation of limitations
- Transparent governance framework

---

## Industry Alignment

### Banking Sector Practice

**Evidence of widespread adoption:**

1. **Major Banks (2024-2025 Public Disclosures)**
   - JPMorgan Chase: AI coding assistants across enterprise, 10-20% SDLC productivity
   - Bank of America: 90% employee adoption of internal AI assistant, 20% coding efficiency gain
   - Wells Fargo: 30-35% engineering output increases attributed to AI
   - Canadian banks: GitHub Copilot deployment alongside PD/LGD/EAD model development

2. **Industry Events**
   - Money20/20 USA 2024: "Code copilots" as key banking GenAI use case
   - Banking conferences emphasize AI for operational efficiency
   - Fintech/bank partnerships featuring AI development tools

3. **Open Source Evidence**
   - GitHub repos for "default-prediction" and "credit-risk-modelling" promoted with "GitHub Copilot - write better code with AI" banners
   - Public credit risk modeling projects showing Copilot usage patterns

### Regulatory Expectations

**No explicit prohibition, implicit acceptance:**

- **OCC Fall 2024 Semiannual Risk Perspective:** GenAI introduces compliance risks requiring "effective planning, implementation, and ongoing monitoring" - emphasis on outputs, not development tools
- **Federal Reserve SR 11-7 Extension:** Industry commentary explicitly extends SR 11-7 to cover AI systems affecting models, including code assistants
- **FDIC 2024 Commentary:** "It doesn't matter what label you put on it" - focus on model-risk management expectations regardless of technique
- **FINRA Notice 24-09 (June 2024):** GenAI in business processes subject to existing supervision, recordkeeping, and operational-risk rules

**Key regulatory principle:**
> "Same activity, same risk, same rules" regardless of underlying AI technique or development tool used.

---

## Documentation Completeness

### SR 11-7 Requirements Met

**Three pillars of model risk management:**

1. **Model Development** ✅
   - Business purpose clearly defined
   - Technical architecture documented
   - Data sources and characteristics described
   - Design decisions with rationale
   - Development process documented
   - Limitations identified

2. **Model Validation** ✅
   - Independent validation approach defined
   - Test methodology documented
   - Performance metrics specified
   - Benchmarking approach established
   - Limitations assessed

3. **Ongoing Monitoring** ✅
   - Monitoring framework designed
   - Performance tracking automated
   - Drift detection implemented
   - Alert thresholds defined
   - Review cadence established

**Documentation detailed enough for:**
- Independent validators unfamiliar with the model
- Regulatory examiners conducting reviews
- Future model developers maintaining the system
- Business users understanding capabilities/limitations

---

## Development Workflow

### Typical AI-Assisted Development Cycle

1. **Design Phase (Human)**
   - Define requirements
   - Make architectural decisions
   - Document design rationale
   - Create specifications

2. **Implementation Phase (AI-Assisted)**
   - Generate boilerplate code
   - Implement to specifications
   - Create initial tests
   - Draft documentation

3. **Review Phase (Human)**
   - Validate against design
   - Test comprehensively
   - Review for correctness
   - Verify documentation

4. **Approval Phase (Human)**
   - Final sign-off
   - Commit to repository
   - Update documentation
   - Mark as validated

### Example: DPO Loss Function Development

**Design (Human - Paulo Cavallo):**
- Decision: Use logsigmoid instead of log(sigmoid(x)) for numerical stability
- Rationale: Prevents underflow for extreme negative values
- Alternative considered: Direct computation
- Why rejected: Risk of numerical instability
- Documented in: `DESIGN_DECISIONS.md`

**Implementation (AI-Assisted):**
- Claude Code generated initial PyTorch implementation
- Followed design specifications exactly
- Created test scaffolding

**Review (Human - Paulo Cavallo):**
- Validated mathematical correctness
- Tested with edge cases
- Verified numerical stability
- Confirmed performance

**Result:** Correct implementation, design integrity maintained

---

## Third-Party Risk Management

### Vendor: Anthropic (Claude Code)

**Risk assessment:**
- ✅ Established AI research company
- ✅ Clear data usage policies
- ✅ No data retention for development tools
- ✅ Industry-standard security practices

**Contractual protections:**
- API terms prohibit data retention for training
- User data not used to improve models
- No third-party data sharing

**Bank alignment:**
- Similar tools (GitHub Copilot) used by major banks
- Treated as development productivity tool
- Subject to operational risk controls

**Mitigation:**
- No proprietary data exposed
- Code review catches any issues
- Human maintains final authority
- Normal SDLC controls apply

---

## Interview Talking Points

### If Asked: "Did you build this yourself?"

**Response:**
> "I architected, validated, and take full technical ownership. For implementation, I used AI coding assistants like Claude Code as productivity tools - similar to how JPMorgan reports 10-20% SDLC productivity gains from AI coding assistants, and how major banks with PD/LGD/EAD frameworks deploy GitHub Copilot.
> 
> All AI-generated code went through human review, comprehensive testing, and version control. The AI accelerated typing boilerplate and data pipelines. I made every design decision - model architecture, loss functions, DPO beta parameter, observability design.
> 
> What regulators care about isn't the development tool - it's whether the model outputs are validated, documented, and monitored. SR 11-7 requires three things: conceptual soundness, ongoing monitoring, and documentation detailed enough that unfamiliar parties understand the model. That's exactly what I built."

### If Asked: "How do you document AI-assisted development?"

**Response:**
> "I treat AI coding assistants as operational risk under SR 11-7's framework. The documentation includes:
> 
> 1. Where AI tools were used - implementation acceleration, not design decisions
> 2. Human oversight - code review, testing, approval for all AI-generated code
> 3. Data controls - no proprietary data exposed to AI tools
> 4. Audit trail - version control captures all changes with review evidence
> 
> This aligns with current banking practice. Recent industry guidance explicitly extends SR 11-7 to cover 'AI systems whose outputs can materially affect models and critical systems, including AI code assistants.' Banks treat them as SDLC tools, not as unregulated black boxes."

### If Asked: "Are regulators concerned about AI-generated code?"

**Response:**
> "Based on 2024-2025 regulatory guidance, regulators focus on model outputs, not development tools. There are zero public enforcement actions where OCC, Fed, or FDIC cited 'AI-generated code' as an issue.
> 
> What regulators care about is whether models work correctly and are properly validated. The OCC's 2024 guidance says banks using GenAI need 'effective planning, implementation, and ongoing monitoring' - that's about governance, not about which productivity tools developers use.
> 
> Major banks publicly report using AI coding assistants - JPMorgan, Bank of America, Wells Fargo - and they're all passing regulatory exams. The key is treating AI tools as part of operational risk management, not as exempt from governance."

---

## Conclusion

AI coding assistants used as productivity multipliers within controlled governance framework. Model ownership, design decisions, and validation responsibility remain with Paulo Cavallo.

**Approach aligns with:**
- ✅ Current banking industry practice (JPMorgan, BofA, Wells Fargo)
- ✅ SR 11-7 model risk management framework
- ✅ Regulatory expectations for AI systems (OCC, Fed, FDIC)
- ✅ Third-party risk management principles
- ✅ Operational risk controls

**Key differentiator:**
Most AI engineers don't know SR 11-7. Most bank model validators don't know AI orchestration. Paulo Cavallo knows both + the governance frameworks banks actually use.

---

**Document Owner:** Paulo Cavallo  
**Title:** Senior Credit Risk Model Developer  
**Date:** January 26, 2026  
**Signature:** _Paulo Cavallo_

---

## Related Documentation

- `DESIGN_DECISIONS.md` - Technical design choices and rationale
- `PROJECT_PLAN.md` - Overall project scope and objectives
- `SESSION_HANDOFF.md` - Development progress and learnings
- `../src/observability/` - Monitoring and audit trail implementation
- Model Development Documentation (to be created for production use)
- Model Validation Report (to be created by independent validator)
