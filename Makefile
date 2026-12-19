# MMed-RAG reproduction — M1 (retrieval subsystem) task runner.
#
# S0–S7 are stdlib-only: this file works on a bare Fedora/Debian Python 3.11+
# with no pip installs. Gates are documented in docs/M1_DECISION_RECORD.md §6–§7.

PY ?= python3

.PHONY: help m1-verify m1-verify-v m1-bench m1-vendor m1-env m1-preflight m1-fingerprint m1-synthetic clean

help:
	@echo "make m1-verify     run every S2/S6/S7 gate (no data, no GPU)"
	@echo "make m1-verify-v   same, verbose per-test output"
	@echo "make m1-bench      full-size synthetic index benchmark (no data, no GPU)"
	@echo "make m1-preflight  S1 read-only: source, licence, disk, presence, split evidence"
	@echo "make m1-fingerprint S1 conditions 4-9 on the archive (ZIP=...): size, sha256, CRC, mapping"
	@echo "make m1-audit      S1 dataset audit (DATASET=... ANNOTATIONS=...)"
	@echo "make m1-synthetic  build a 10k-record synthetic tree for rehearsal (SYNTH=...)"
	@echo "make m1-env        print the environment S0 certified (read-only)"
	@echo "make m1-vendor     clone + pin-check the upstream repo (needs network)"
	@echo "make clean         remove caches (never touches docs/)"

ZIP ?=
DATASET ?=
ANNOTATIONS ?=
MEMBERS ?= 8
IMAGE_SHAPE ?=
IMAGE_DTYPE ?=
SYNTH ?=

m1-preflight:  ## S1 read-only preflight. Optional: ZIP=path/to/dataset.zip DATASET=path/to/tree
	@args=""; \
	 if [ -n "$(ZIP)" ]; then args="$$args --zip $(ZIP)"; fi; \
	 if [ -n "$(DATASET)" ]; then args="$$args --dataset-root $(DATASET)"; fi; \
	 python3 tools/preflight_dataset.py $$args --escalate audit/split_escalation.md; code=$$?; \
	 if [ $$code -eq 3 ]; then echo; \
	   echo "  exit 3: dataset absent — nothing inspected, no escalation written."; \
	   exit 0; fi; exit $$code

m1-fingerprint:  ## S1 conditions 4-9: size, sha256, CRC-32, split, mapping (no extraction)
	@test -n "$(ZIP)" || { echo "usage: make m1-fingerprint ZIP=/path/to/dataset.zip"; exit 64; }; \
	 python3 tools/fingerprint_archive.py --zip "$(ZIP)" \
	   --out artifacts/data/archive_fingerprint.json --escalate audit/split_escalation.md

m1-audit:  ## S1 dataset audit (needs the data): DATASET=... ANNOTATIONS=... [IMAGE_SHAPE=664x512]
	@test -n "$(DATASET)" -a -n "$(ANNOTATIONS)" || \
	 { echo "usage: make m1-audit DATASET=/path/extracted ANNOTATIONS=/path/data_summary.csv"; exit 64; }; \
	 python3 tools/audit_dataset.py --dataset-root "$(DATASET)" --annotations "$(ANNOTATIONS)" \
	   $(if $(IMAGE_SHAPE),--image-shape $(IMAGE_SHAPE)) $(if $(IMAGE_DTYPE),--image-dtype $(IMAGE_DTYPE)) \
	   --members $(MEMBERS) --json artifacts/data/s1_dataset_audit.json \
	   --resolution audit/split_escalation.md

m1-synthetic:  ## build a synthetic FairVLMed-shaped tree for a rehearsal (needs SYNTH=...)
	@test -n "$(SYNTH)" || { echo "usage: make m1-synthetic SYNTH=/tmp/synthetic-fairvlmed"; exit 64; }; \
	 python3 tools/synthetic_dataset.py --dest "$(SYNTH)" --records 10000

m1-verify:
	$(PY) tools/m1_verify.py

m1-verify-v:
	$(PY) tools/m1_verify.py -v

m1-bench:
	$(PY) tools/benchmark_index.py --json artifacts/bench/index_7000x1024.json

m1-env:
	@$(PY) -VV
	@$(PY) -c "import sys; print('executable:', sys.executable)"
	@echo "third-party packages:"
	@$(PY) -c "\
import importlib.util;\
mods=['numpy','pytest','sklearn','scipy','torch','faiss','PIL','pandas'];\
[print('  %-8s %s' % (m, 'present' if importlib.util.find_spec(m) else 'ABSENT')) for m in mods]"
	@echo "pinned upstream: $$(cut -f1 vendor/PIN)"

m1-vendor:
	@bash tools/m1_vendor.sh

clean:
	@find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -name '*.pyc' -delete 2>/dev/null || true
	@echo "caches cleared"
