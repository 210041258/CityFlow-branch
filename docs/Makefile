
#      make livehtml                      # rebuild & serve on every change


# Keep the Sphinx convention that `make` with no argument prints help.
.DEFAULT_GOAL := help



# sphinx-build executable.  Override to point inside a virtualenv.
SPHINXBUILD   ?= sphinx-build

# sphinx-autobuild executable, used by the `livehtml` target.
SPHINXAUTO    ?= sphinx-autobuild

# Extra options forwarded verbatim to sphinx-build (see `sphinx-build --help`).
SPHINXOPTS    ?=

SOURCEDIR     ?= source
BUILDDIR      ?= build

PAPER         ?=

# TCP port used by the `serve` target.
PORT          ?= 8000

ifndef J
J := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
endif

# $(O) is the legacy shortcut for extra options used by Sphinx's catch-all.
O             ?=

# LaTeX paper size.  The modern Sphinx key is latex_elements['papersize']
# (the legacy latex_paper_size setting was removed in Sphinx 5).  We pass it
# as a `-D` override so conf.py does not have to know about it.  The value
# must be the LaTeX class option: 'a4paper' or 'letterpaper'.
ifneq ($(PAPER),)
PAPEROPT  := -D latex_elements.papersize=$(PAPER)paper
else
PAPEROPT  :=
endif

SPHINX_EXTRA :=
# STRICT=1   : warnings become errors, but keep building to surface all of them.
ifdef STRICT
SPHINX_EXTRA += -W --keep-going
endif
# NITPICKY=1 : warn on every missing cross-reference.
ifdef NITPICKY
SPHINX_EXTRA += -n
endif
# Parallel read of source files (requires Sphinx >= 1.7).
ifneq ($(J),)
SPHINX_EXTRA += -j$(J)
endif

# The full option set passed to every sphinx-build invocation.
SPHINXARGS  = $(PAPEROPT) $(SPHINXOPTS) $(SPHINX_EXTRA) $(O)

.PHONY: sphinx-check
sphinx-check:
	@command -v $(SPHINXBUILD) >/dev/null 2>&1 || { \
		echo "ERROR: '$(SPHINXBUILD)' was not found on your PATH." >&2; \
		echo "       Install Sphinx with:" >&2; \
		echo "           pip install sphinx" >&2; \
		echo "       or, to enable every target in this Makefile:" >&2; \
		echo "           pip install sphinx sphinx-autobuild sphinxcontrib-spelling" >&2; \
		echo "       If Sphinx lives in a virtualenv, run me as:" >&2; \
		echo "           make $(MAKECMDGOALS) SPHINXBUILD=/path/to/venv/bin/sphinx-build" >&2; \
		exit 1; \
	}


.PHONY: help Makefile
help:
	@echo "CityFlow documentation Makefile"
	@echo ""
	@echo "Usage:  make <target> [VAR=value ...]   (bare 'make' == 'make help')"
	@echo ""
	@echo "Documentation targets (dispatched to sphinx-build -M <target>):"
	@echo "  html        Standalone HTML pages                 (default output)"
	@echo "  dirhtml     HTML, one directory per page"
	@echo "  singlehtml  One big HTML file"
	@echo "  epub        EPUB e-book"
	@echo "  latex       LaTeX sources"
	@echo "  latexpdf    PDF via LaTeX                          (needs a LaTeX toolchain)"
	@echo "  text        Plain text"
	@echo "  man         Manual pages"
	@echo "  gettext     .pot message catalogs (for translation)"
	@echo "  json        JSON-serialized docs"
	@echo ""
	@echo "Quality targets:"
	@echo "  linkcheck   Check every external link for liveness"
	@echo "  doctest     Run embedded doctests"
	@echo "  coverage    Report on undocumented code features"
	@echo "  spell       Spell-check                             (needs sphinxcontrib-spelling)"
	@echo "  dummy       Parse only, write no output            (fast syntax check)"
	@echo ""
	@echo "Workflow targets:"
	@echo "  all         Alias for 'html'"
	@echo "  livehtml    Rebuild + serve on every file change    (needs sphinx-autobuild)"
	@echo "  serve       Serve the built HTML on :$(PORT)        (builds first)"
	@echo ""
	@echo "Housekeeping:"
	@echo "  clean       Remove the build directory"
	@echo "  help        Show this message"
	@echo ""
	@echo "Variables (override with VAR=value):"
	@echo "  SPHINXBUILD=$(SPHINXBUILD)   sphinx-build executable"
	@echo "  SPHINXAUTO=$(SPHINXAUTO)     sphinx-autobuild executable"
	@echo "  SPHINXOPTS='$(SPHINXOPTS)'   extra sphinx-build options"
	@echo "  SOURCEDIR=$(SOURCEDIR)       source directory"
	@echo "  BUILDDIR=$(BUILDDIR)         output directory"
	@echo "  PAPER=$(or $(PAPER),<unset>) a4 | letter  (LaTeX/PDF only)"
	@echo "  PORT=$(PORT)                 port for 'serve'"
	@echo "  J=$(J)                       parallel jobs (1 to disable)"
	@echo "  STRICT=1                     treat warnings as errors"
	@echo "  NITPICKY=1                   warn on every missing xref"


#  Sphinx builders.


.PHONY: all
all: html


.PHONY: serve livehtml

# Build HTML, then serve it.  Open http://localhost:$(PORT) in a browser.
serve: html
	@echo "Serving '$(BUILDDIR)/html' on http://localhost:$(PORT)  (Ctrl-C to stop)"
	@python3 -m http.server $(PORT) --directory "$(BUILDDIR)/html" || \
		python -m http.server $(PORT) --directory "$(BUILDDIR)/html"

# Live rebuild + serve.  Ignores the output dir so it never watches itself.
livehtml: sphinx-check
	@command -v $(SPHINXAUTO) >/dev/null 2>&1 || { \
		echo "ERROR: '$(SPHINXAUTO)' not found." >&2; \
		echo "       Install it with:  pip install sphinx-autobuild" >&2; \
		exit 1; \
	}
	@$(SPHINXAUTO) -b html "$(SOURCEDIR)" "$(BUILDDIR)/html" \
		--watch "$(SOURCEDIR)" \
		--ignore "$(BUILDDIR)/*" \
		$(SPHINXARGS)

.PHONY: clean distclean

clean:
	@rm -rf -- "$(BUILDDIR)"

distclean: clean


%: Makefile sphinx-check
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXARGS)
