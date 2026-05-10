SHELL := /bin/bash

# Load .env so NEO4J_PASSWORD is available to docker compose and cypher-shell.
ifneq (,$(wildcard .env))
include .env
export
endif

.PHONY: neo4j-up neo4j-down neo4j-shell neo4j-logs neo4j-status

neo4j-up:
	docker compose up -d neo4j
	@echo "Waiting for Neo4j to become healthy..."
	@until [ "$$(docker inspect -f '{{.State.Health.Status}}' finconnect-neo4j 2>/dev/null)" = "healthy" ]; do \
		printf '.'; sleep 2; \
	done; \
	echo " ready."
	@echo "Browser: http://localhost:7474   Bolt: bolt://localhost:7687"

neo4j-down:
	docker compose down

neo4j-shell:
	docker compose exec neo4j cypher-shell -u neo4j -p "$(NEO4J_PASSWORD)" --database neo4j

neo4j-logs:
	docker compose logs -f neo4j

neo4j-status:
	@docker compose ps neo4j
