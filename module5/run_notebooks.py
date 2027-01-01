"""Execute notebooks in isolation with the current uv kernel, without rewriting sources."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('modules', nargs='+', type=int, choices=(2, 3, 4, 5))
    out = ROOT / 'working' / 'notebooks'
    out.mkdir(parents=True, exist_ok=True)
    for number in parser.parse_args().modules:
        path, = (ROOT / 'module').glob(f'Module_{number}_*.ipynb')
        print(f'Executing {path.name}', flush=True)
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, kernel_name='python3', timeout=1800).execute(cwd=str(ROOT))
        nbformat.write(notebook, out / path.name)
        print(f'Passed: {path.name}', flush=True)


if __name__ == '__main__':
    main()
