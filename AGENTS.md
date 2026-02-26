# AGENTS.md

## Cursor Cloud specific instructions

### Project overview
Mini-RL is a minimal PyTorch RLHF training framework (~1M param transformer) with DPO and GRPO training modes, plus a Flask visualization dashboard. Single Python project, no monorepo.

### Dependencies
- Python 3.8+ with PyTorch >= 2.0 and Flask >= 2.0
- Install: `pip install -r requirements.txt`
- Packages install to `~/.local`; ensure `~/.local/bin` is on `PATH`

### Running
- **Tests**: `python3 test_framework.py` (requires sample data in `data/`)
- **Training**: `python3 train.py --mode dpo --data data/dpo_sample.jsonl --epochs 3 --batch-size 2`
- **Dashboard**: `python3 visualize.py --log-dir logs --host 0.0.0.0 --port 6006 --no-browser`
- **Inference**: `python3 inference.py --checkpoint model.pt --prompt "Hello"`

### Non-obvious caveats
- The `data/` directory is `.gitignore`d. Tests require `data/dpo_sample.jsonl` and `data/grpo_sample.jsonl` to exist. Create sample files before running `test_framework.py`.
- Use `python3` not `python` (no `python` symlink in default env).
- There is no linter configured in this project; correctness is validated via the test suite.
- The dashboard serves an inline HTML template (no separate static files). All UI is in `DASHBOARD_HTML` inside `visualize.py`.
