"""Check the controls applied during Euler integration."""

import torch

from neural_clbf.training.contraction.simulation import simulate


def test_control_bounds_apply_between_controller_updates():
    # The controller returns a view of the reference. Saturating it must not
    # change the next call's input or the caller's reference trajectory.
    reference = torch.tensor(
        [[[3.0, -4.0], [0.0, 0.0], [-3.0, 0.5], [0.0, 0.0]]],
        dtype=torch.float64,
    )
    original = reference.clone()
    states, actions, _, _ = simulate(
        torch.zeros_like(reference[:, 0]),
        torch.zeros_like(reference),
        reference,
        sim_dt=0.5,
        controller_dt=1.0,
        dynamics=lambda x, u: u,
        controller=lambda x, x_ref, u_ref: u_ref,
        control_bounds=[1.0, 2.0],
    )

    expected = reference.new_tensor([[[1.0, -2.0], [1.0, -2.0], [-1.0, 0.5]]])
    assert torch.equal(actions[:, 1:], expected)
    assert torch.equal(states[:, 1:], 0.5 * expected.cumsum(dim=1))
    assert torch.equal(reference, original)


def test_control_is_unbounded_by_default():
    reference = torch.full((2, 2, 1), 3.0)
    states, actions, _, _ = simulate(
        torch.zeros_like(reference[:, 0]),
        torch.zeros_like(reference),
        reference,
        sim_dt=1.0,
        controller_dt=1.0,
        dynamics=lambda x, u: u,
        controller=lambda x, x_ref, u_ref: u_ref,
    )
    assert torch.equal(actions[:, 1], reference[:, 0])
    assert torch.equal(states[:, 1], reference[:, 0])
