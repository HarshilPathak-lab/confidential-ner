#!/usr/bin/env python3
"""
Confidential NER - CLI Entry Point
              
Named Entity Recognition pipeline for identifying confidential data elements
across global jurisdictions (GDPR, HIPAA, CCPA, PIPEDA, DPDP, LGPD, etc.).

Usage:
    python main.py generate-data
    python main.py train --model bert-base-uncased
    python main.py train --all
    python main.py evaluate
    python main.py predict --text "My SSN is 123-45-6789"
    python main.py export-onnx
    python main.py serve
    python main.py active-learn
    python main.py monitor drift
    python main.py experiment start
"""

import argparse
import sys
import yaml
from pathlib import Path


CONFIG_DIR = Path(__file__).parent / "configs"


def load_config(name: str) -> dict:
    """Load a YAML config file from the configs directory."""
    config_path = CONFIG_DIR / name
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)
    with open(config_path) as f:
        return yaml.safe_load(f)


def cmd_generate_data(args):
    """Generate synthetic NER data."""
    config = load_config("data_generation.yaml")
    entities = load_config("entities.yaml")
    print(f"[generate-data] Starting synthetic data generation...")
    print(f"  Volume: {config['volume']:,} samples")
    print(f"  Locales: {', '.join(l['code'] for l in config['locales'])}")
    print(f"  Entities: {entities['num_entities']} types")
    print(f"  Output: {config['output']['format']} (shards of {config['shard_size']:,})")
    print("[generate-data] Data generation will be implemented in Phase 2.")


def cmd_validate_data(args):
    """Run Great Expectations data validation."""
    entities = load_config("entities.yaml")
    print(f"[validate-data] Running Great Expectations validation...")
    print(f"  Entity types: {entities['num_entities']}")
    print(f"  Label scheme: {entities['label_scheme']}")
    print("[validate-data] GX validation will be implemented in Phase 3.")


def cmd_train(args):
    """Train one or all NER models."""
    print("[train] Starting Training Loop...")
    
    try:
        from src.pipeline.steps import run_generation_step, run_validation_step, run_training_step
    except ImportError as e:
        print(f"Error importing modules: {e}")
        print("Please ensure you have run `uv sync` and are inside the environment.")
        return

    model_name = "distilbert-base-uncased"
    if args.model:
        model_name = args.model
        
    print(f"  Model: {model_name}")
    
    # Run steps directly without orchestrator for simple CLI train command
    data_path = run_generation_step(volume=100, output_path="data/raw/synthetic_data_2.parquet")
    run_validation_step(data_path)
    run_training_step(data_path, model_name, epochs=3)
    
    print("[train] Training completed successfully!")


def cmd_evaluate(args):
    """Evaluate trained models."""
    print(f"[evaluate] Running evaluation...")
    if args.entity:
        print(f"  Entity: {args.entity}")
    if args.report:
        print(f"  Report output: {args.report}")
    print("[evaluate] Evaluation will be implemented in Phase 9.")


def cmd_predict(args):
    """Run inference on input text."""
    print(f"[predict] Running inference...")
    if args.text:
        print(f"  Text: '{args.text}'")
    if args.input:
        print(f"  Input file: {args.input}")
    if args.ensemble:
        print("  Using ensemble model")
    else:
        print("  Using single model")
    print("[predict] Inference will be implemented in Phase 11.")


def cmd_export_onnx(args):
    """Export models to ONNX format."""
    print(f"[export-onnx] Exporting models to ONNX...")
    if args.quantize:
        print(f"  Quantization: {args.quantize}")
    print("[export-onnx] ONNX export will be implemented in Phase 10.")


def cmd_serve(args):
    """Start the FastAPI inference server."""
    serving_config = load_config("serving.yaml")
    print(f"[serve] Starting inference server...")
    print(f"  Host: {serving_config['fastapi']['host']}")
    print(f"  Port: {serving_config['fastapi']['port']}")
    print(f"  Workers: {serving_config['fastapi']['workers']}")
    print("[serve] FastAPI server will be implemented in Phase 11.")


def cmd_active_learn(args):
    """Trigger active learning round."""
    al_config = load_config("active_learning.yaml")
    print(f"[active-learn] Starting active learning round...")
    print(f"  Strategy: {al_config['sampling']['strategy']}")
    print(f"  Budget: {al_config['sampling']['budget_per_round']}")
    print(f"  LabelStudio URL: {al_config['label_studio']['url']}")
    print("[active-learn] Active learning will be implemented in Phase 13.")


def cmd_monitor(args):
    """Run monitoring checks."""
    mon_config = load_config("monitoring.yaml")
    print(f"[monitor] Running monitoring checks...")
    print(f"  Evidently data drift: {mon_config['evidently']['enabled']}")
    print(f"  NannyML concept drift: {mon_config['nannyml']['enabled']}")
    print(f"  Custom NER monitors: {mon_config['custom_ner']['enabled']}")
    print("[monitor] Monitoring will be implemented in Phase 12.")


def cmd_experiment(args):
    """MLflow experiment management."""
    print(f"[experiment] MLflow experiment management...")
    print(f"  Action: {args.action}")
    if args.model_path:
        print(f"  Model path: {args.model_path}")
    if args.model_name:
        print(f"  Model name: {args.model_name}")
    print("[experiment] MLflow integration will be implemented in Phase 5.")


def cmd_deploy(args):
    """Deploy model to serving environment."""
    print(f"[deploy] Deploying model...")
    print(f"  Environment: {args.environment}")
    print("[deploy] KServe deployment will be implemented in Phase 10.")

def cmd_pipeline(args):
    """Run the end-to-end MLOps pipeline using the selected orchestrator."""
    from src.mlops.orchestrators.factory import OrchestratorFactory
    try:
        orchestrator = OrchestratorFactory.get_orchestrator(args.orchestrator)
        config_args = {"run_type": "full"}
        orchestrator.run_pipeline(config_args)
    except Exception as e:
        print(f"Failed to run pipeline: {e}")

def main():
    parser = argparse.ArgumentParser(
        description="Confidential NER - Training and inference pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py generate-data --volume 100000
  python main.py train --model bert-base-uncased
  python main.py train --all
  python main.py evaluate --entity DISEASE
  python main.py predict --text "My SSN is 123-45-6789"
  python main.py export-onnx --quantize dynamic
  python main.py serve
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # generate-data
    gen = subparsers.add_parser("generate-data", help="Generate synthetic NER data")
    gen.add_argument("--volume", type=int, default=5_000_000, help="Number of samples to generate")
    gen.add_argument("--locales", nargs="+", default=None, help="Locales to generate (e.g., en_US en_IN)")
    gen.set_defaults(func=cmd_generate_data)

    # validate-data
    val = subparsers.add_parser("validate-data", help="Run Great Expectations validation")
    val.set_defaults(func=cmd_validate_data)

    # train
    train = subparsers.add_parser("train", help="Train NER model(s)")
    train.add_argument("--model", type=str, default=None, help="Model name to train")
    train.add_argument("--all", action="store_true", help="Train all models")
    train.add_argument("--ensemble", action="store_true", help="Train ensemble voter weights")
    train.set_defaults(func=cmd_train)

    # evaluate
    eval_cmd = subparsers.add_parser("evaluate", help="Evaluate model")
    eval_cmd.add_argument("--entity", type=str, default=None, help="Evaluate specific entity type")
    eval_cmd.add_argument("--report", type=str, default=None, help="Export report to file (JSON)")
    eval_cmd.set_defaults(func=cmd_evaluate)

    # predict
    predict = subparsers.add_parser("predict", help="Run inference")
    predict.add_argument("--text", type=str, default=None, help="Input text")
    predict.add_argument("--input", type=str, default=None, help="Input file path")
    predict.add_argument("--ensemble", action="store_true", help="Use ensemble model")
    predict.set_defaults(func=cmd_predict)

    # export-onnx
    export = subparsers.add_parser("export-onnx", help="Export model to ONNX")
    export.add_argument("--quantize", type=str, choices=["dynamic", "static"], default=None, help="Quantization type")
    export.set_defaults(func=cmd_export_onnx)

    # serve
    serve = subparsers.add_parser("serve", help="Start inference server")
    serve.set_defaults(func=cmd_serve)

    # active-learn
    al = subparsers.add_parser("active-learn", help="Run active learning round")
    al.add_argument("--input", type=str, default=None, help="Unlabeled input file")
    al.add_argument("--strategy", type=str, default=None, choices=["entropy", "margin", "mc_dropout"], help="Sampling strategy")
    al.add_argument("--budget", type=int, default=None, help="Samples to annotate")
    al.set_defaults(func=cmd_active_learn)

    # monitor
    monitor = subparsers.add_parser("monitor", help="Run monitoring checks")
    monitor.add_argument("type", nargs="?", default="drift", choices=["drift", "quality", "all"], help="Monitor type")
    monitor.set_defaults(func=cmd_monitor)

    # experiment
    exp = subparsers.add_parser("experiment", help="MLflow experiment management")
    exp.add_argument("action", choices=["start", "register", "list"], help="Experiment action")
    exp.add_argument("--model-path", type=str, default=None, help="Path to model artifact")
    exp.add_argument("--model-name", type=str, default=None, help="Model registry name")
    exp.set_defaults(func=cmd_experiment)

    # deploy
    deploy = subparsers.add_parser("deploy", help="Deploy model")
    deploy.add_argument("--environment", type=str, default="staging", choices=["staging", "production"], help="Deployment environment")
    deploy.set_defaults(func=cmd_deploy)
    
    # pipeline
    pipeline = subparsers.add_parser("pipeline", help="Run orchestrated MLOps pipeline")
    pipeline.add_argument("--orchestrator", type=str, default="prefect", choices=["prefect", "airflow", "dagster"], help="Orchestrator to use")
    pipeline.set_defaults(func=cmd_pipeline)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
