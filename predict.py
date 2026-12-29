"""Run seven pretrained targets on CPU. Defaults to fictional histories."""

import argparse
import json
from pathlib import Path
import torch
from models.pretrained import predict

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "examples/prematch.json",
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    try:
        print(
            json.dumps(
                predict(json.loads(args.input.read_text(encoding="utf-8"))),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        cli.error(str(exc))
