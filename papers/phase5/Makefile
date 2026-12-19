TMLR_REV := 7bf90efe3a0debbba703c05c43f3ff7e4d4a2992
TMLR_URL := https://raw.githubusercontent.com/JmlrOrg/tmlr-style-file/$(TMLR_REV)
STYLE_DIR := build/tmlr-$(TMLR_REV)
STYLE_FILES := $(addprefix $(STYLE_DIR)/,tmlr.sty tmlr.bst fancyhdr.sty LICENSE)

.PHONY: pdf
pdf: $(STYLE_FILES)
	TEXINPUTS="$(abspath $(STYLE_DIR)):$${TEXINPUTS-}" \
	BSTINPUTS="$(abspath $(STYLE_DIR)):$${BSTINPUTS-}" \
	latexmk -pdf -pdflatex='pdflatex -no-shell-escape %O %S' \
	  -halt-on-error -interaction=nonstopmode -file-line-error -outdir=build phase5.tex

$(STYLE_DIR)/%:
	mkdir -p "$(@D)"
	curl --fail --silent --show-error --location "$(TMLR_URL)/$*" -o "$@.tmp"
	mv "$@.tmp" "$@"
