"""Single-command reproducibility orchestrator for all PQLGM-AI experiments (EXP-01..EXP-10)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    py = sys.executable
    run([str(ROOT / "cryptographic_engine" / "openssl_bench")])
    run([py, "data_generation/generate_pqctid.py"])
    run([py, "data_validation/validate_pqctid.py"])
    run([py, "ai_models/train_baselines.py"])
    run([py, "qacin_architecture/train_qacin.py"])
    run([py, "explainable_ai/shap_explainer.py"])
    run([py, "blockchain_engine/pqc_chain.py"])
    run([py, "-m", "pytest", "tests/test_pqlgm_ai.py", "-v"])
    print("\n[REPRODUCIBILITY] All PQLGM-AI experiments and tests completed successfully.")


if __name__ == "__main__":
    main()
