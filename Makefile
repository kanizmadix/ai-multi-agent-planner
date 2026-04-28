.PHONY: help install run test lint format docker docker-up docker-down clean

help:
	@echo "Targets:"
	@echo "  install      install runtime + dev deps"
	@echo "  run          run the FastAPI server (uvicorn --reload)"
	@echo "  test         run pytest"
	@echo "  lint         run ruff check"
	@echo "  format       run ruff format"
	@echo "  docker       build the docker image"
	@echo "  docker-up    docker compose up"
	@echo "  docker-down  docker compose down"
	@echo "  clean        remove caches + sqlite db"

install:
	pip install -r requirements.txt

run:
	uvicorn main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .

docker:
	docker build -t ai-multi-agent-planner:latest .

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__ planner.db planner.db-wal planner.db-shm
