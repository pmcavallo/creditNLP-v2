"""
Direct Preference Optimization (DPO) Loss Implementation

Manual implementation of DPO loss function from scratch.
Reference: Rafailov et al., 2023 - https://arxiv.org/abs/2305.18290

Why manual implementation?
- Demonstrates understanding of the math, not just API usage
- Essential for debugging production issues at PyTorch level
- Capital One Model Risk Office requires this depth

The Math:
---------
DPO reformulates RLHF reward modeling into a direct classification objective.

DPO Loss:
    L_DPO = -E[ log sigmoid( beta * (log(pi(y_w|x)/pi_ref(y_w|x)) - log(pi(y_l|x)/pi_ref(y_l|x))) ) ]
    
    Where:
    - y_w = chosen (winning) response
    - y_l = rejected (losing) response
    - beta = temperature parameter controlling deviation from reference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class DPOLossOutput:
    """Output container for DPO loss computation."""
    loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    reward_margins: torch.Tensor
    accuracy: float  # Fraction where chosen_reward > rejected_reward


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    reference_free: bool = False
) -> DPOLossOutput:
    """
    Compute DPO loss from log probabilities.
    
    Args:
        policy_chosen_logps: Log probs of chosen responses under policy model
            Shape: (batch_size,)
        policy_rejected_logps: Log probs of rejected responses under policy model
            Shape: (batch_size,)
        ref_chosen_logps: Log probs of chosen responses under reference model
            Shape: (batch_size,)
        ref_rejected_logps: Log probs of rejected responses under reference model
            Shape: (batch_size,)
        beta: Temperature parameter. Higher beta = stay closer to reference.
            Typical values: 0.1 to 0.5
        label_smoothing: Smoothing factor for soft labels (0 = no smoothing)
        reference_free: If True, ignore reference model (simpler but less stable)
    
    Returns:
        DPOLossOutput containing loss and diagnostic metrics
    """
    # Validate inputs
    assert policy_chosen_logps.shape == policy_rejected_logps.shape
    assert policy_chosen_logps.shape == ref_chosen_logps.shape
    
    # Compute log ratios (policy vs reference)
    if reference_free:
        chosen_rewards = policy_chosen_logps
        rejected_rewards = policy_rejected_logps
    else:
        # Standard DPO: reward = beta * log(pi/pi_ref)
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    
    # Compute reward margins (want chosen > rejected)
    reward_margins = chosen_rewards - rejected_rewards
    
    # DPO loss: -log(sigmoid(margin))
    if label_smoothing > 0:
        losses = (
            -label_smoothing * F.logsigmoid(-reward_margins)
            - (1 - label_smoothing) * F.logsigmoid(reward_margins)
        )
    else:
        losses = -F.logsigmoid(reward_margins)
    
    # Compute accuracy
    with torch.no_grad():
        accuracy = (reward_margins > 0).float().mean().item()
    
    return DPOLossOutput(
        loss=losses.mean(),
        chosen_rewards=chosen_rewards.detach(),
        rejected_rewards=rejected_rewards.detach(),
        reward_margins=reward_margins.detach(),
        accuracy=accuracy
    )


class DPOLoss(nn.Module):
    """PyTorch Module wrapper for DPO loss."""
    
    def __init__(
        self,
        beta: float = 0.1,
        label_smoothing: float = 0.0,
        reference_free: bool = False
    ):
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.reference_free = reference_free
    
    def forward(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor
    ) -> DPOLossOutput:
        return dpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
            beta=self.beta,
            label_smoothing=self.label_smoothing,
            reference_free=self.reference_free
        )


# Unit Tests
def test_dpo_loss_basic():
    """Test basic DPO loss computation."""
    policy_chosen = torch.tensor([-1.0, -0.5, -0.8])
    policy_rejected = torch.tensor([-2.0, -1.5, -1.8])
    ref_chosen = torch.tensor([-1.2, -0.7, -1.0])
    ref_rejected = torch.tensor([-1.8, -1.3, -1.6])
    
    output = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
    
    assert output.loss.item() > 0
    assert torch.isfinite(output.loss)
    assert output.accuracy > 0.5
    
    print(f"Basic test passed: loss={output.loss.item():.4f}, acc={output.accuracy:.2%}")


def test_dpo_loss_gradient():
    """Test that gradients flow correctly."""
    policy_chosen = torch.tensor([-1.0, -0.5], requires_grad=True)
    policy_rejected = torch.tensor([-2.0, -1.5], requires_grad=True)
    ref_chosen = torch.tensor([-1.2, -0.7])
    ref_rejected = torch.tensor([-1.8, -1.3])
    
    output = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
    output.loss.backward()
    
    assert policy_chosen.grad is not None
    assert policy_rejected.grad is not None
    assert torch.all(torch.isfinite(policy_chosen.grad))
    
    print(f"Gradient test passed")


if __name__ == "__main__":
    print("Running DPO Loss tests...\n")
    test_dpo_loss_basic()
    test_dpo_loss_gradient()
    print("\nAll tests passed!")
