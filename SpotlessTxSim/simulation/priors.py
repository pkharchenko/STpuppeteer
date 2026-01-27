import torch

def get_marker_gamma_prior(mu=0.75, cv=0.6):
    """
    Returns a Gamma prior distribution for marker genes.
    """
    alpha = 1.0 / (cv ** 2)
    rate = alpha / mu
    return torch.distributions.Gamma(alpha, rate)

def get_silence_gamma_prior(mu=0.05, cv=1.0):
    """
    Returns a Gamma prior distribution for non-expressing (silent) genes.
    """
    alpha = 1.0 / (cv ** 2)
    rate = alpha / mu
    return torch.distributions.Gamma(alpha, rate)

def get_theta_gamma_prior(alpha=2.0, rate=1.0):
    """
    Returns a Gamma prior distribution for theta.
    """
    return torch.distributions.Gamma(alpha, rate)
