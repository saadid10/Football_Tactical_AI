"""Compatibility entry point: rebuild and execute the canonical notebook."""

from scripts.generate_notebook import generate

if __name__ == "__main__":
    generate(execute=True)
