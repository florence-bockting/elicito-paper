# Build the elicito paper. Run "make help" for the list of targets.
#   arxiv/article.tex -> arxiv/article.pdf   (needs latexmk)

LATEXMK := latexmk -cd -pdf -interaction=nonstopmode -halt-on-error
ARXIV   := arxiv/article.tex

.DEFAULT_GOAL := arxiv
.PHONY: arxiv watch rebuild clean help

arxiv: ## Build arxiv/article.pdf (default)
	$(LATEXMK) $(ARXIV)

watch: ## Rebuild the arXiv article after each save (stop with Ctrl+C)
	$(LATEXMK) -pvc -view=none $(ARXIV)

rebuild: ## Build the arXiv article from zero
	$(LATEXMK) -gg $(ARXIV)

# This keeps article.bbl, because arXiv needs it.
clean: ## Remove the temporary files of the arXiv article, keep the PDF
	latexmk -cd -c $(ARXIV)

help: ## Show this list
	@awk -F ':.*## ' '/^[a-z]+:.*## / {printf "  make %-8s %s\n", $$1, $$2}' Makefile
