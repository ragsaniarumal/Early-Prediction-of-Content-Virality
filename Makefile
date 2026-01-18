.PHONY: demo test dashboard download uci

demo:
	PYTHONPATH=src python scripts/run_demo.py

test:
	PYTHONPATH=src pytest -q

dashboard:
	streamlit run app.py

download:
	PYTHONPATH=src python scripts/download_uci.py

uci:
	PYTHONPATH=src python scripts/run_uci.py
