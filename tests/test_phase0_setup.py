import importlib
import importlib.metadata
from pathlib import Path

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_directories_exist():
    for folder in ("data", "docs", "src", "tests"):
        assert (PROJECT_ROOT / folder).is_dir(), f"Missing directory: {folder}"


def test_required_config_files_exist():
    for filename in ("requirements.txt", ".gitignore", ".env.example", ".env"):
        assert (PROJECT_ROOT / filename).is_file(), f"Missing file: {filename}"


def test_gitignore_hides_env_and_venv():
    gitignore_lines = {
        line.strip()
        for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert ".env" in gitignore_lines
    assert ".venv/" in gitignore_lines


def test_dotenv_parses_env_file():
    values = dotenv_values(PROJECT_ROOT / ".env")
    assert "GROQ_API_KEY" in values


def test_free_tier_dependencies_import():
    for module_name in ("fastembed", "chromadb", "groq", "dotenv", "streamlit"):
        mod = importlib.import_module(module_name)
        assert mod is not None


def test_no_pytorch_or_sentence_transformers_installed():
    installed = {
        dist.metadata["Name"].lower()
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    assert "torch" not in installed, "PyTorch must not be installed"
    assert "sentence-transformers" not in installed, "sentence-transformers must not be installed"
