.PHONY: test benchmark adversarial run ui docker-build docker-run

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=$(PYTHONPATH) python -m voice_audit.cli benchmark --calls 100000

adversarial:
	PYTHONPATH=$(PYTHONPATH) python -m voice_audit.cli adversarial-eval --calls 5000

run:
	PYTHONPATH=$(PYTHONPATH) python -m voice_audit.cli run-all

ui:
	PYTHONPATH=$(PYTHONPATH) python -m voice_audit.cli serve-ui --port 8080

docker-build:
	docker build -t yubi-voice-audit:latest .

docker-run:
	docker run --rm yubi-voice-audit:latest
