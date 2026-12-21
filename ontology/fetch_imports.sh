#!/usr/bin/env bash
# Downloads local copies of imported/referenced ontologies into ontology/imports/ so that
# validate.py can also check LatticeKG with the real OWL-Time imported (Protégé uses catalog-v001.xml).
#   bash fetch_imports.sh
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p imports
curl -fsSL https://raw.githubusercontent.com/w3c/sdw-time/main/rdf/time.ttl -o imports/time.ttl
echo "OWL-Time -> imports/time.ttl"
# Biolink 4.4.6 OWL rendering, for browsing only: it is not OWL 2 DL (HermiT rejects it), so LatticeKG
# references Biolink terms MIREOT-style and checks Biolink conformance on the KGX export instead.
curl -fsSL https://raw.githubusercontent.com/biolink/biolink-model/v4.4.6/project/owl/biolink_model.owl.ttl -o imports/biolink-model-4.4.6.owl.ttl
echo "Biolink 4.4.6 -> imports/biolink-model-4.4.6.owl.ttl"
