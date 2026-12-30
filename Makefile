# vim: ts=8 noexpandtab :
# Reproduce the ENUF paper. Data: git clone --depth 1 \
#   https://github.com/timm/moot ~/gits/moot
MAKEFLAGS += --silent
Py   ?= $(shell command -v pypy3 || command -v python3)
Venv ?= python3#                   a python with etc/mess.py's libraries
Moot ?= ~/gits/moot
Hold ?= $(Moot)/holdout
At    = --moot $(Moot) --hold $(Hold)

help: ## show this help
	awk -F':.*## ' '/^[a-z%0-9]+:.*## /{printf "  make %-8s %s\n",$$1,$$2}' Makefile

quick: ## check that it all works: tests, then a few small tables
	$(Py) -B enuf_eg.py --all > /dev/null && echo "tests ok"
	$(Py) -B enuf_rq.py $(At) --rq1 --sets 3 --rq3 --rq4

test: ## run all tests, showing their output
	$(Py) -B enuf_eg.py --all

rq%: ## answer one question, using all the data; e.g. make rq3
	$(Py) -B enuf_rq.py $(At) --$@

rqs: ## answer all the questions, using the rivals' saved scores
	$(Py) -B enuf_rq.py $(At) --all

charts: ## draw the paper's charts and tables (after make rq3 rq6)
	for d in design holdout; do \
	  $(Venv) -B etc/mess.py --data $$d --chart --latex; done

rivals: ## rerun LightGBM and TabICL (slow: hours)
	for w in LightGBM TabICL; do for d in design holdout; do \
	  $(Venv) -B etc/mess.py $(At) --who $$w --data $$d --rival; done; done

all: test rivals rqs charts ## everything

.PHONY: help quick test rqs charts rivals all
