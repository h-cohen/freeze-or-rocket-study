# Build the paper: make -C paper
# On a TeX tree without the psnfss Times fonts, `make fonts` first builds them from the system URW fonts.
FONTENV := $(if $(wildcard .fonts/local.map),TFMFONTS=.fonts: VFFONTS=.fonts: ENCFONTS=.fonts:,)
LATEX := $(FONTENV) pdflatex -interaction=nonstopmode -jobname=main
MAIN := $(if $(wildcard .fonts/local.map),'\pdfmapfile{=.fonts/local.map}\input{main}',main)

main.pdf: main.tex references.bib iclr2026_conference.sty figures/fig1_probe.png figures/headline.pdf figures/twin.pdf figures/standalone.pdf
	$(LATEX) $(MAIN)
	bibtex main
	$(LATEX) $(MAIN)
	$(LATEX) $(MAIN)

fonts:
	./mkfonts.sh

clean:
	rm -f main.aux main.bbl main.blg main.log main.out
