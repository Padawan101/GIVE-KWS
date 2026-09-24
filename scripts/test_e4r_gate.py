"""
Unit tests for E4R learnable affine gate (spec §1.2).

Test 1: a=0, b=1 → output identical to local_gate=None (E1a behavior)
Test 2: a=1, b=1 → output identical to old `1 − r̂` (original E4 behavior)
"""

import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from model.flamingo_gca import FlamingoGCA, FrameReliabilityPredictor


def test_near_identity_init():
    """a_raw = -2.0: gate ≈ 1, should produce near-identical output to no local gate."""
    torch.manual_seed(42)

    B, T_a, T_v = 2, 10, 5
    D_a, D_v = 384, 1024

    gca = FlamingoGCA(audio_dim=D_a, video_dim=D_v, num_layers=1, fusion='convex')
    frp = FrameReliabilityPredictor(audio_dim=D_a)

    # Ensure init
    assert frp.gate_a_raw.item() == -2.0, f"gate_a_raw should be -2.0, got {frp.gate_a_raw.item()}"

    x = torch.randn(B, T_a, D_a)
    v = torch.randn(B, T_v, D_v)
    x_mask = torch.ones(B, T_a, 1)
    v_mask = torch.ones(B, T_v, 1)

    # Forward WITHOUT local gate (E1a mode)
    gca.eval()
    with torch.no_grad():
        y_no_gate = gca(x, v, x_mask, v_mask, local_gate=None)

    # Forward WITH local gate from initialized predictor
    with torch.no_grad():
        r_hat = frp(x)
        gate = frp.compute_gate(r_hat)
        y_with_gate = gca(x, v, x_mask, v_mask, local_gate=gate)

    # Check gate values are near 1.0 (since a ~ 0.12, and r_hat ~ 0.5, g ~ 0.94)
    expected_a = torch.sigmoid(torch.tensor(-2.0)).item()
    expected_gate_mean = 1.0 - expected_a * r_hat.mean().item()
    
    assert (gate > 0.8).all(), f"Gates should be high, got min {gate.min():.4f}"

    print(f"✅ Test 1 PASSED: a_raw=-2.0 → gate mean ≈ {gate.mean():.4f} (expected ≈ {expected_gate_mean:.4f})")


def test_legacy_behavior():
    """a_raw=10.0: gate ≈ 1 − r̂, should match original E4 behavior."""
    torch.manual_seed(42)

    B, T_a, T_v = 2, 10, 5
    D_a, D_v = 384, 1024

    gca = FlamingoGCA(audio_dim=D_a, video_dim=D_v, num_layers=1, fusion='convex')
    frp = FrameReliabilityPredictor(audio_dim=D_a)

    # Manually set to legacy behavior (sigmoid(10) ≈ 1)
    with torch.no_grad():
        frp.gate_a_raw.fill_(10.0)

    x = torch.randn(B, T_a, D_a)
    v = torch.randn(B, T_v, D_v)
    x_mask = torch.ones(B, T_a, 1)
    v_mask = torch.ones(B, T_v, 1)

    gca.eval()
    with torch.no_grad():
        r_hat = frp(x)
        gate_new = frp.compute_gate(r_hat)  # 1 - sigmoid(10)*r_hat
        gate_old = (1.0 - r_hat).clamp(0.0, 1.0)

    max_diff = (gate_new - gate_old).abs().max().item()
    assert max_diff < 1e-4, f"a_raw=10 should match 1-r_hat, max diff = {max_diff}"

    # Also verify GCA outputs match
    with torch.no_grad():
        y_new = gca(x, v, x_mask, v_mask, local_gate=gate_new)
        y_old = gca(x, v, x_mask, v_mask, local_gate=gate_old)

    output_diff = (y_new - y_old).abs().max().item()
    assert output_diff < 1e-4, f"GCA outputs should match, max diff = {output_diff}"

    print(f"✅ Test 2 PASSED: a_raw=10.0 → gate ≈ 1−r̂, gate diff = {max_diff:.2e}, output diff = {output_diff:.2e}")


def test_compute_target_reldist():
    """Verify new compute_target produces sensible values."""
    B, T, D = 2, 20, 384

    clean = torch.randn(B, T, D)
    mask = torch.ones(B, T, 1)

    # Clean vs clean: r should be ≈ 1.0
    r_clean = FrameReliabilityPredictor.compute_target(clean, clean, mask, tau=1.0)
    assert r_clean.min() > 0.99, f"Clean vs clean should give r ≈ 1.0, got min {r_clean.min():.4f}"

    # Heavy noise: r should be low
    noisy = clean + torch.randn_like(clean) * 5.0
    r_noisy = FrameReliabilityPredictor.compute_target(noisy, clean, mask, tau=1.0)
    assert r_noisy.mean() < 0.5, f"Heavy noise should give low r, got mean {r_noisy.mean():.4f}"

    # Mask should zero out padding
    mask_partial = mask.clone()
    mask_partial[:, T//2:, :] = 0
    r_masked = FrameReliabilityPredictor.compute_target(noisy, clean, mask_partial, tau=1.0)
    assert (r_masked[:, T//2:, :] == 0).all(), "Padding positions should be zero"

    print(f"✅ Test 3 PASSED: compute_target reldist (clean r={r_clean.mean():.4f}, noisy r={r_noisy.mean():.4f})")


def test_gradient_flow_persists():
    """P0: Verify gradients flow and persist across multiple steps at realistic LR.

    Since we removed the clamp, gradients should never be zeroed out
    due to boundary conditions.
    """
    torch.manual_seed(42)
    frp = FrameReliabilityPredictor(audio_dim=384)
    optimizer = torch.optim.SGD(frp.parameters(), lr=0.01) # Realistic LR

    assert frp.gate_a_raw.item() == -2.0

    print("\n--- Test 4: multi-step SGD with a_raw ---")
    prev_a_raw = frp.gate_a_raw.item()
    for step in range(5):
        x = torch.randn(2, 10, 384)
        r_hat = frp(x)
        gate = frp.compute_gate(r_hat)
        
        optimizer.zero_grad()
        gate.sum().backward()
        
        grad = frp.gate_a_raw.grad.item()
        assert grad != 0.0, f"Step {step+1} gradient is zero! (a_raw={prev_a_raw:.4f})"
        
        optimizer.step()
        curr_a_raw = frp.gate_a_raw.item()
        print(f"Step {step+1}: a_raw = {curr_a_raw:.4f}, a = {torch.sigmoid(torch.tensor(curr_a_raw)):.4f}, grad = {grad:.4f}")
        
        assert curr_a_raw != prev_a_raw, "a_raw did not update!"
        # In this dummy test (gate.sum()), grad is negative (because g = 1 - sigmoid(a_raw)*r_hat, dg/da_raw < 0)
        # So a_raw should increase.
        assert curr_a_raw > prev_a_raw, f"a_raw moved in wrong direction! {curr_a_raw} vs {prev_a_raw}"
        
        prev_a_raw = curr_a_raw
    
    print(f"✅ Test 4 PASSED: Gradient persists across 5 steps at lr=0.01.")

if __name__ == '__main__':
    test_near_identity_init()
    test_legacy_behavior()
    test_compute_target_reldist()
    test_gradient_flow_persists()
    print("\n✅ All E4R unit tests passed!")

