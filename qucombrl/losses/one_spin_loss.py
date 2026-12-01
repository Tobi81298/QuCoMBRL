import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial

from qucombrl.utils.output_masking import mask_fns, center_mask
from qucombrl.training.alpha_curriculum import alpha_at
from qucombrl.simulation.single_spin_rf import Infidelity, Infidelity_reversible

def make_loss(model, config, state):
    """Factory that returns a pure loss function using the new functional Infidelity.

    config "ReversibleBackprop": 1 uses the analytic reversible backward pass (single_spin_rf.Infidelity_reversible;
    same forward value, phase gradient only). Default 0 = plain autodiff through the scan (previous behaviour).
    """
    infidelity_fn = Infidelity_reversible if getattr(config, "ReversibleBackprop", 0) == 1 else Infidelity

    def loss(params, input_value, dropout_key, training, alignment, epoch):
        # ----- Denormalize inputs -----
        control       = input_value[0] * (config.MaximumInputValues[0] - config.MinimumInputValues[0]) + config.MinimumInputValues[0]
        offset        = input_value[1] * (config.MaximumInputValues[1] - config.MinimumInputValues[1]) + config.MinimumInputValues[1]
        symmetric_rotation = getattr(config, "SymmetricRotationNorm", 0) == 1
        if symmetric_rotation:
            beta_min = config.MinimumInputValues[2]
            beta_max = config.MaximumInputValues[2]
            beta_mid = (beta_max + beta_min) / 2
            beta_half_range = (beta_max - beta_min) / 2
            rotationangle = input_value[2] * beta_half_range + beta_mid
        else:
            rotationangle = input_value[2] * (config.MaximumInputValues[2] - config.MinimumInputValues[2]) + config.MinimumInputValues[2]
        ampdevmax     = input_value[3] * (config.MaximumInputValues[3] - config.MinimumInputValues[3]) + config.MinimumInputValues[3]

        # ----- Model forward pass -----
        control = jnp.round(control)
        idx_tocut = control.astype(int)

        output = model.apply({"params": params}, input_value, training, rngs={"dropout": dropout_key})

        # output = model.apply({"params": params}, input_value.astype(jnp.float32), training, rngs={"dropout": dropout_key})
        # output = output.astype(jnp.float64)

        # ----- Masking -----
        mask_fn = mask_fns.get(alignment, center_mask)
        mask = mask_fn(config.MaxPulseSteps, idx_tocut)
        masked_output = output * mask

        phase, n_steps = masked_output, config.MaxPulseSteps

        # ----- Compute Infidelity using new functional form -----
        def infidelity(p):
            return infidelity_fn(
                phase=p,
                idx_tocut=idx_tocut,
                Rabi=config.RabiFrequency,
                T=n_steps * config.Timestep,
                Nt=n_steps,
                OffsetMax=offset,
                AmpDevMax=ampdevmax,
                NOff=config.OffsetPoints,
                NAmp=config.AmplitudePoints,
                RotAngle=rotationangle,
                Theta=config.Theta,
                Phi=config.Phi,
                alignment=alignment,
            )

        J = infidelity(phase)

        # if training:
        #     J = jax.lax.cond(
        #         epoch < config.ChangeLogToLossLog,
        #         lambda _: J,
        #         lambda _: jnp.log(J + 1e-15),
        #         operand=None
        #     )
        # return J

        # Fine-tuning alpha curriculum: J -> J**alpha, 1.0 ramping to
        # FineTuningAlpha at the phase-1 -> phase-2 boundary. Defined once in
        # qucombrl/training/alpha_curriculum.py so the loss and the wandb `alpha`
        # metric cannot disagree.
        if training:
            alpha = alpha_at(epoch, config.AlphaRampStart,
                             config.AlphaRampSteps, config.FineTuningAlpha)
            J = jnp.power(J + 1e-15, alpha)

        return J

    return loss
