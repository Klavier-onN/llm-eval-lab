.PHONY: help demo-data report test lint app clean

PY ?= python3

help:
	@echo "make demo-data  generate reproducible offline benchmark tasks & traces"
	@echo "make report     run full statistical evaluation and build reports/report.html"
	@echo "make test       run pytest suite"
	@echo "make lint       run ruff check"
	@echo "make app        launch Streamlit cascade routing simulator"
	@echo "make clean      remove generated reports and caches"

demo-data:
	$(PY) scripts/generate_demo_traces.py

report:
	$(PY) -m src.main --out reports/report.html

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts app

app:
	$(PY) -m streamlit run app/streamlit_app.py

clean:
	rm -rf reports/*.html reports/*.json .pytest_cache .ruff_cache
