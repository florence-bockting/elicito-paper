# elicito: paper and replication material

This repository contains the sources of a paper about [elicito](https://github.com/florence-bockting/elicito), a Python package for expert prior elicitation, and the code that reproduces the examples.

`elicito` learns prior distributions for Bayesian models from expert knowledge. We ask the expert about quantities that they are familiar with, simulate the same quantities from the model, and adjust the prior distributions until the simulated quantities match the answers of the expert.

![Conceptual workflow of the simulation-based framework](arxiv/figures/conceptual-workflow.png)

## The paper

*elicito: A Python Package for Expert Prior Elicitation* ([arXiv:2506.16830](https://arxiv.org/abs/2506.16830), [PDF](arxiv/article.pdf)) describes the method, the software, and the examples. The sources are in [`arxiv/`](arxiv).

## Reproduce the examples

The script [`arxiv/replication.py`](arxiv/replication.py) runs the examples of the paper. It needs Python 3.12 or 3.13 and the package versions in [`arxiv/requirements.txt`](arxiv/requirements.txt), including `elicito` 0.11.0:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r arxiv/requirements.txt

python arxiv/replication.py replication        # all examples
python arxiv/replication.py replication 1 2    # only Examples 1 and 2
```

The first argument is the output folder. The other arguments select the examples:

| Argument | Example | Output |
| :-- | :-- | :-- |
| `1` | Independent parametric priors | learned hyperparameters with and without the penalty, plots of the loss, the hyperparameters, the elicited statistics, and the marginal priors |
| `2` | Joint non-parametric prior | summary of each replication, plots of the loss, the marginal priors, the elicited statistics, and the joint prior |
| `3` | Panel of experts (experimental, in the appendix of the paper) | learned hyperparameters for two units of the outcome, plots of the elicited statistics and the priors of the panel |

The numbers are printed to the terminal, and the plots are saved in the output folder. The script creates all figures of the examples. The figures of the paper are in [`arxiv/figures/`](arxiv/figures).

We computed the results on the CPU of a laptop, where a single fit took about five minutes at most. Small numerical differences are possible on other hardware. Other package versions can change the results more, because the random draws of `cma` differ between versions.

## Build the PDF

`make` builds `arxiv/article.pdf`. It requires a LaTeX distribution with `latexmk`. `make help` lists all commands.

## Links

- Package: [GitHub](https://github.com/florence-bockting/elicito), [PyPI](https://pypi.org/project/elicito/)
- Documentation and tutorials: [elicito.readthedocs.io](https://elicito.readthedocs.io)
- Archived versions of the package: [Zenodo](https://doi.org/10.5281/zenodo.15241852)

## Questions

Please open an issue in the [elicito repository](https://github.com/florence-bockting/elicito/issues) for questions about the package, and an issue in this repository for questions about the paper.

## License

This repository is available under the [MIT License](LICENSE).
