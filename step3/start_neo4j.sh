#!/usr/bin/env bash
# Starts (or reuses) a local Neo4j 5 in Docker for stages 4 and 5. Data lives in step3/work/neo4j.
set -euo pipefail
cd "$(dirname "$0")"
command -v docker >/dev/null || { echo "docker not found: install Docker, or run start.sh with --skip-graphiti --skip-neo4j"; exit 1; }
if ! docker ps --format '{{.Names}}' | grep -q '^lkg-neo4j$'; then
  docker rm -f lkg-neo4j >/dev/null 2>&1 || true
  mkdir -p work/neo4j
  docker run -d --name lkg-neo4j -p 7474:7474 -p 7687:7687 \
    -e NEO4J_AUTH=neo4j/latticekg-local \
    -e NEO4J_server_memory_heap_max__size=8G -e NEO4J_server_memory_pagecache_size=16G \
    -v "$PWD/work/neo4j:/data" neo4j:5.26 >/dev/null
fi
for i in $(seq 1 60); do
  if docker exec lkg-neo4j cypher-shell -u neo4j -p latticekg-local "RETURN 1" >/dev/null 2>&1; then echo "neo4j ready"; exit 0; fi
  sleep 5
done
echo "neo4j did not start; see: docker logs lkg-neo4j"; exit 1
