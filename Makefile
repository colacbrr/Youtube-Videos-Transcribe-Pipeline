PYTHON ?= python3

.PHONY: doctor stats check-labels scrape scrape-captions stage normalize combine dataset baseline lstm test

doctor:
	$(PYTHON) pipeline.py doctor

stats:
	$(PYTHON) pipeline.py stats

check-labels:
	$(PYTHON) pipeline.py check-labels

scrape:
	$(PYTHON) pipeline.py scrape --headless --resume

scrape-captions:
	$(PYTHON) pipeline.py scrape-captions --resume

stage:
	$(PYTHON) pipeline.py stage

normalize:
	$(PYTHON) pipeline.py normalize

combine:
	$(PYTHON) pipeline.py combine

dataset:
	$(PYTHON) pipeline.py dataset

baseline:
	$(PYTHON) pipeline.py train-baseline

lstm:
	$(PYTHON) pipeline.py train-lstm

test:
	$(PYTHON) -m unittest discover -s tests
