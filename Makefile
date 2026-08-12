.PHONY: setup data pipeline test eval-retrieval eval-agent run clean all

setup:
	pip install -r requirements.txt

data:
	python scripts/generate_raw_data.py

pipeline:
	python -m pipeline.run

test:
	python -m tests.test_all

eval-retrieval:
	python -m eval.run_retrieval_eval

eval-agent:
	python -m eval.run_agent_eval

run:
	python main.py --interactive

# Full offline verification — no API key required.
all: data pipeline test eval-retrieval

clean:
	rm -rf data/processed/* logs/* eval/*_report.json
	find . -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
