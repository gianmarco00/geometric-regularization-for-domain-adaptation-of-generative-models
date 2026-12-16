import math
import torch


def gaussian_log_prob(z, mean, log_variance):
    log_p_z_j = -0.5 * (math.log(2*math.pi) + log_variance + torch.pow(z-mean, 2) / torch.exp(log_variance))

    log_p_z =  torch.sum(log_p_z_j, dim=1)

    return log_p_z

def sample_gaussian(mean, log_variance):
    epsilon = torch.randn_like(mean)

    z = mean + torch.exp(0.5 * log_variance) * epsilon

    return z

def kl_divergence(mean, log_variance):
    kl_j = 0.5 * (torch.exp(log_variance) + torch.pow(mean, 2) - 1 - log_variance)

    kl = torch.sum(kl_j, dim=1)

    return kl

def fit_diagonal_gaussian(samples):
    mean = torch.mean(samples, dim=0)

    variance = torch.var(
        samples,
        dim=0,
        unbiased=False,
    )

    return mean, variance
