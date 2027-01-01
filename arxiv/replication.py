"""Reproduce the numbers and figures of the examples in article.tex.

Usage: python replication.py [output folder] [examples, for example 1 2 3]
Install the package versions of the paper with: pip install -r requirements.txt
Other versions of cma can give other results, because its random draws differ.
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import optax

import elicito as el

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "replication")
SEEDS = (2025, 2026, 2027, 2028)
PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)
X = jnp.array([0.84, 1.68, 2.51])


def model(beta0, beta1, sigma, *, key):
    epred = beta0 + beta1 * X
    ypred = dist.Normal(epred, sigma).sample(key)
    return dict(
        y_X0=ypred[0], y_X1=ypred[1], y_X2=ypred[2], ypred=ypred, epred=epred
    )


def r_squared(ypred, epred):
    var_epred = jnp.var(epred)
    var_noise = jnp.var(ypred - epred)
    return var_epred / (var_epred + var_noise)


OUTCOMES = [el.quantiles(name, probs=PROBS) for name in ("y_X0", "y_X1", "y_X2")]
R2 = el.quantiles("R2", output=r_squared, loss=el.losses.L2, weight=0.5)
PARAMETERS = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}


def expert(intercept, slope, unit=1.0):
    """Simulate an expert; unit rescales the outcome"""
    prior = {
        "beta0": dist.Normal(loc=intercept * unit, scale=unit),
        "beta1": dist.Normal(loc=slope * unit, scale=unit),
        "sigma": dist.HalfNormal(scale=7.0 * unit),
    }
    return el.expert.simulator(ground_truth=prior, num_samples=10_000)


def save(plot, name, xlabel=None):
    """Save a figure; xlabel corrects the label for CMA-ES generations"""
    fig, _ = plot
    if xlabel:
        for ax in fig.axes:
            if ax.get_xlabel():
                ax.set_xlabel(xlabel)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")


def report(title, result):
    print(f"\n##### {title}\n{result}", flush=True)


def example_1():
    for kappa in (0.1, 0.0):
        fit = el.Elicit(
            model, [*OUTCOMES, R2], PARAMETERS, seeds=SEEDS, epochs=1600, kappa=kappa
        ).fit(expert(5.0, 2.0))
        report(f"Example 1, kappa={kappa}", fit)
        if kappa > 0:
            save(fit.plot.loss(figsize=(7, 3)), "ex1-loss.png", "generation")
            save(
                fit.plot.hyperparameter(cols=3, figsize=(8, 4.5)),
                "ex1-hyperparameter.png",
                "generation",
            )
            save(fit.plot.elicits(cols=4, figsize=(9, 2.6)), "ex1-elicits.png")
            save(
                fit.plot.prior_marginals(cols=3, figsize=(8, 2.4)),
                "ex1-prior-marginals.png",
            )


def example_2():
    epochs = 1500
    targets = [
        *OUTCOMES,
        el.quantiles("R2", output=r_squared, probs=PROBS, weight=10.0),
        el.correlation("cor", weight=0.1),
    ]
    prior = {
        "betas": dist.MultivariateNormal(
            loc=jnp.array([5.0, 2.0]),
            covariance_matrix=jnp.array([[1.0, -0.5], [-0.5, 1.0]]),
        ),
        "sigma": dist.HalfNormal(scale=7.0),
    }
    fit = el.Elicit(
        model,
        targets,
        {"beta0": el.prior(), "beta1": el.prior(), "sigma": el.prior(lower=0.0)},
        network=el.flow(num_layers=3, width=64, depth=2),
        optimizer=optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adam(optax.cosine_decay_schedule(0.001, decay_steps=epochs)),
        ),
        seeds=SEEDS,
        epochs=epochs,
    ).fit(el.expert.simulator(ground_truth=prior, num_samples=10_000))
    report("Example 2", fit)
    for r, seed in enumerate(SEEDS):
        report(f"Example 2, replication {r} (seed {seed})", fit.summary(replication=r))
    save(fit.plot.loss(figsize=(7, 3)), "ex2-loss.png")
    save(fit.plot.marginals(figsize=(8.5, 3.5)), "ex2-marginals.png")
    save(fit.plot.elicits(cols=3, figsize=(8, 4.8)), "ex2-elicits.png")
    save(fit.plot.prior_marginals(cols=3, figsize=(8, 2.4)), "ex2-prior-marginals.png")
    save(fit.plot.prior_joint(idx=fit.best()), "ex2-prior-joint.png")


def plot_panel(panel):
    """Plot the prior of each expert and the population prior"""
    population = panel.population_prior()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for j, ax in enumerate(axes):
        samples = population[f"beta{j}"].values
        ax.hist(samples, bins=60, density=True, color="0.85", label="population prior")
        grid = jnp.linspace(samples.min(), samples.max(), 300)
        for name in panel.experts:
            values = panel.hyperparameters(name)
            prior = dist.Normal(values[f"mu{j}"], values[f"sigma{j}"])
            ax.plot(grid, jnp.exp(prior.log_prob(grid)), label=name)
        ax.set(title=f"beta{j}", yticks=[])
        ax.spines[["left", "right", "top"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize="small")
    fig.tight_layout()
    return fig, axes


def example_3():
    values = [(1.0, 2.0), (3.0, 1.5), (5.0, 2.5), (6.0, 1.0), (10.0, 2.0)]
    for unit in (1.0, 0.1):
        experts = {
            f"expert {i}": expert(*v, unit=unit) for i, v in enumerate(values, 1)
        }
        panel = el.Elicit(
            model,
            [*OUTCOMES, R2],
            PARAMETERS,
            pool=el.partial(over=["mu0", "mu1"]),
            seeds=SEEDS,
            epochs=3000,
            kappa=0.1,
        ).fit(experts)
        report(f"Example 3, outcome multiplied by {unit}", panel)
        mu0 = [panel.hyperparameters(name)["mu0"] / unit for name in experts]
        print("mu0 in the original unit:", np.round(mu0, 2), "SD", np.std(mu0, ddof=1))
        if unit == 1.0:
            save(panel.plot.elicits(cols=4, figsize=(9, 11)), "ex3-elicits.png")
            save(plot_panel(panel), "ex3-panel.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    chosen = sys.argv[2:] or ["1", "2", "3"]
    for number, example in {"1": example_1, "2": example_2, "3": example_3}.items():
        if number in chosen:
            example()
