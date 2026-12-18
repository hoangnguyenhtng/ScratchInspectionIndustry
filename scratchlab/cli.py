from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import audit_dataset, create_demo, load_manifest
from .detectors import ClassicalDetector, NormalReferenceDetector
from .evaluation import evaluate, sweep_thresholds
from .imaging import read_image
from .pipeline import InspectionConfig, inspect
from .reporting import save_inspection


def make_detector(args):
    if args.algorithm == "classical":
        return ClassicalDetector()
    if not args.model:
        raise ValueError("Thuật toán đã chọn cần --model.")
    data = Path(args.model).read_bytes()
    if args.algorithm == "reference":
        return NormalReferenceDetector.from_bytes(data)
    from .deep import UNetDetector
    return UNetDetector.from_bytes(data)


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Scratch Inspection Lab — offline research CLI")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Create synthetic demo data")
    demo.add_argument("--output", default="data/demo")
    for name in ("audit", "train-reference", "train-unet", "evaluate", "sweep"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", required=True)
        if name.startswith("train"):
            command.add_argument("--output", required=True)
        if name == "train-unet":
            command.add_argument("--epochs", type=int, default=6)
        if name in ("evaluate", "sweep"):
            command.add_argument("--algorithm", choices=["classical", "reference", "unet"], default="classical")
            command.add_argument("--model")
            command.add_argument("--config", help="JSON object matching InspectionConfig")
            command.add_argument("--output", default=f"artifacts/{name}")
            if name == "evaluate":
                command.add_argument("--split", choices=["val", "test"], default="test")
    single = commands.add_parser("inspect")
    single.add_argument("image")
    single.add_argument("--algorithm", choices=["classical", "reference", "unet"], default="classical")
    single.add_argument("--model")
    single.add_argument("--config")
    single.add_argument("--output", default="artifacts/inspection")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            print(create_demo(args.output).resolve())
            return
        config = InspectionConfig(**json.loads(Path(args.config).read_text(encoding="utf-8"))) if getattr(args, "config", None) else InspectionConfig()
        if args.command == "inspect":
            result = inspect(read_image(args.image), make_detector(args), config)
            save_inspection(result, args.output)
            print(json.dumps(result.report(), ensure_ascii=False, indent=2))
            return
        samples = load_manifest(args.dataset)
        audit = audit_dataset(samples)
        if args.command == "audit":
            print(json.dumps(audit, ensure_ascii=False, indent=2))
        elif args.command == "train-reference":
            detector = NormalReferenceDetector.fit(read_image(s.image) for s in samples if s.split == "train" and s.label == 0)
            detector.save(args.output)
            print(f"Saved reference model from {detector.count} train/OK images: {args.output}")
        elif args.command == "train-unet":
            from .deep import train_unet
            report = train_unet(samples, args.output, args.epochs, progress=lambda row: print(json.dumps(row), flush=True))
            print(json.dumps(report, indent=2))
        elif args.command == "evaluate":
            metrics, table = evaluate(samples, make_detector(args), config, args.split)
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            table.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
        elif args.command == "sweep":
            table = sweep_thresholds(samples, make_detector(args), config, [0.04, 0.08, 0.12, 0.2, 0.3, 0.45, 0.6, 0.8])
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=True)
            table.to_csv(output / "thresholds.csv", index=False, encoding="utf-8-sig")
            print(table.to_string(index=False))
    except (ValueError, FileNotFoundError, KeyError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
