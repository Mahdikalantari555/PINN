"""Masked uncertainty-aware objective terms for CPGNet."""
import torch

def masked_gaussian_nll(target, mean, log_scale, mask):
    valid=mask & torch.isfinite(target) & torch.isfinite(mean)
    if not torch.any(valid):
        return mean.sum()*0.0
    z=(target[valid]-mean[valid])/torch.exp(log_scale[valid]).clamp_min(1e-5)
    return (.5*z.square()+log_scale[valid]).mean()

def cpgnet_loss(output, observations, feature_mask, *, lambda_phys=.1,
                lambda_dyn=.01, lambda_phen=.001, lambda_reg=1e-4):
    obs=masked_gaussian_nll(observations,output.observation_mean,output.observation_log_scale,feature_mask)
    phys=output.physics_residual.square().mean()
    if output.state.shape[1]>1:
        dyn=(output.state[:,1:,1]-output.state[:,:-1,1]).square().mean()
        phen=(output.phenology[:,1:,0]-output.phenology[:,:-1,0]).square().mean()
    else:
        dyn=output.state.sum()*0.; phen=output.state.sum()*0.
    reg=torch.log(output.state_uncertainty.clamp_min(1e-5)).square().mean()
    total=obs+lambda_phys*phys+lambda_dyn*dyn+lambda_phen*phen+lambda_reg*reg
    return total,{"observation":obs,"physics":phys,"dynamics":dyn,"phenology":phen,"regularization":reg}
