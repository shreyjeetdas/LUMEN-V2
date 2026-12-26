export PATH := $(CURDIR)/.cache/node/node_modules/.bin:$(PATH)
PY=backend/.venv/bin/python
setup:
	./setup.sh
models:
	./scripts/models.sh
dev:
	./start.sh
build:
	cd frontend && npm run build
test:
	cd backend && .venv/bin/ruff check app tests && .venv/bin/python -m pytest -q
	cd frontend && npm run check
eval:
	cd backend && .venv/bin/python -m app.evaluate
stop:
	@touch data/stop
browser:
	$(PY) scripts/browser.py

.PHONY: demo
demo:
	./scripts/demo.sh
