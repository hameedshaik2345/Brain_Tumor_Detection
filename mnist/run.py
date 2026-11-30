# Execute extracted notebook stages in a shared namespace.
from pathlib import Path

def main():
    namespace = {"__name__": "__main__"}
    for path in sorted(Path(__file__).parent.glob("[0-9][0-9]_*.py")):
        exec(compile(path.read_text(), str(path), "exec"), namespace)

if __name__ == "__main__":
    main()
