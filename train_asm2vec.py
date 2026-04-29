import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.abspath("./asm2vec-pytorch"))
from asm2vec_binary_utils import extract_asm_corpus
from asm2vec.utils import load_data, save_model, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Asm2Vec from an extracted asm corpus or directly from binaries"
    )
    parser.add_argument(
        "--asm-dir",
        type=Path,
        required=True,
        help="Directory containing asm2vec-formatted function files",
    )
    parser.add_argument(
        "--binary-input",
        type=Path,
        default=None,
        help="Optional binary file or directory to extract into --asm-dir before training",
    )
    parser.add_argument(
        "--min-instructions",
        type=int,
        default=10,
        help="Ignore functions shorter than this during binary extraction",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of asm files loaded for training",
    )
    parser.add_argument("--embedding-size", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--neg-samples", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("asm2vec_weights/model.pt"),
        help="Output path for the trained model",
    )
    return parser.parse_args()


def ensure_training_corpus(args: argparse.Namespace) -> None:
    if args.binary_input is not None:
        stats = extract_asm_corpus(
            binary_input=args.binary_input,
            asm_dir=args.asm_dir,
            min_instructions=args.min_instructions,
            clean=True,
        )
        print(
            "Extracted Asm2Vec corpus from binaries: "
            f"{stats['valid_binaries']} valid binaries, "
            f"{stats['emitted_functions']} emitted functions, "
            f"{stats['unique_asm_files']} unique asm files"
        )
        return

    if not args.asm_dir.exists():
        raise FileNotFoundError(
            f"--asm-dir does not exist: {args.asm_dir}. "
            "Provide --binary-input to build it first."
        )


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_training_corpus(args)

    print(f"Loading Asm2Vec training data from {args.asm_dir}...")
    functions, tokens = load_data(str(args.asm_dir), limit=args.limit)
    print(f"Loaded {len(functions)} functions. Vocabulary size: {tokens.size()}")

    if tokens.size() == 0:
        raise RuntimeError("Vocabulary is empty. Training corpus parsing failed.")

    def callback(context):
        progress = (
            f'Epoch {context["epoch"]} | time = {context["time"]:.2f}s, '
            f'loss = {context["loss"]:.4f}'
        )
        if context["accuracy"] is not None:
            progress += f', accuracy = {context["accuracy"]:.4f}'
        print(progress)

    print("\nStarting Asm2Vec training...")
    model = train(
        functions=functions,
        tokens=tokens,
        model=None,
        embedding_size=args.embedding_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        neg_sample_num=args.neg_samples,
        calc_acc=False,
        device=device,
        callback=callback,
        learning_rate=args.learning_rate,
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    save_model(str(args.model_out), model, tokens)
    print(f"\nModel saved to {args.model_out}")


if __name__ == "__main__":
    main()
