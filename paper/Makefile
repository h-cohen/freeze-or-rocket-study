# Build the paper: make -C paper
main.pdf: main.tex references.bib figures/headline.pdf figures/twin.pdf figures/standalone.pdf
	pdflatex -interaction=nonstopmode main
	bibtex main
	pdflatex -interaction=nonstopmode main
	pdflatex -interaction=nonstopmode main

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
