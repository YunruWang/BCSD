import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.abspath("./asm2vec-pytorch"))
from asm2vec_binary_utils import extract_asm_corpus
from asm2vec.utils import load_data, load_model, train
from metrics import EvaluationEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Asm2Vec from an extracted asm corpus or directly from binaries"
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
        help="Optional binary file or directory to extract into --asm-dir before evaluation",
    )
    parser.add_argument(
        "--min-instructions",
        type=int,
        default=10,
        help="Ignore functions shorter than this during binary extraction",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("asm2vec_weights/model.pt"),
        help="Path to a trained Asm2Vec model",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=Path("asm2vec_embeddings.pt"),
        help="Where to save the evaluation embeddings",
    )
    parser.add_argument("--embedding-size", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--neg-samples", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    return parser.parse_args()


def ensure_eval_corpus(args: argparse.Namespace) -> None:
    if args.binary_input is not None:
        stats = extract_asm_corpus(
            binary_input=args.binary_input,
            asm_dir=args.asm_dir,
            min_instructions=args.min_instructions,
            clean=True,
        )
        print(
            "Extracted Asm2Vec evaluation corpus from binaries: "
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


def build_result_metadata(functions):
    ids, opts = [], []
    for index, function in enumerate(functions):
        meta = function.meta
        sample_id = meta.get("sample_id")
        if sample_id is None:
            funcname = meta.get("funcname", "unknown_func")
            source = meta.get("source", meta.get("file", f"sample_{index}"))
            offset = meta.get("offset", "unknown")
            sample_id = f"{source}::{funcname}@{offset}"

        ids.append(sample_id)
        opts.append(meta.get("opt", "unknown"))
    return ids, opts


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ensure_eval_corpus(args)

    print("\nLoading Asm2Vec model...")
    model, tokens = load_model(str(args.model_path), device=device)

    print(f"Parsing evaluation data from {args.asm_dir}...")
    functions, _ = load_data(str(args.asm_dir), limit=None)

    print(f"\nTest-time optimization for {len(functions)} functions...")
    start_time = time.time()

    model = train(
        functions=functions,
        tokens=tokens,
        model=model,
        embedding_size=args.embedding_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        neg_sample_num=args.neg_samples,
        calc_acc=False,
        device=device,
        mode="test",
        learning_rate=args.learning_rate,
    )

    inference_time_ms = (time.time() - start_time) * 1000
    avg_ms_per_sample = inference_time_ms / max(1, len(functions))
    peak_mem = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device == "cuda"
        else 0.0
    )

    print("Extracting embeddings...")
    ids, opts = build_result_metadata(functions)
    all_embs = []

    model = model.cpu()
    for index, _function in enumerate(functions):
        emb = model.embeddings_f(torch.tensor([index])).detach().squeeze(0)
        all_embs.append(emb)

    results_dict = {
        "ids": ids,
        "opts": opts,
        "embeddings": torch.stack(all_embs),
        "stats": {
            "avg_ms_per_sample": avg_ms_per_sample,
            "peak_memory_mb": peak_mem,
        },
    }

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(results_dict, args.save_path)
    print(f"\nEmbeddings saved to {args.save_path}")

    engine = EvaluationEngine(device=device)
    report = engine.evaluate(
        results_dict=results_dict,
        pool_sizes=[50, 100, 200, 500, "global"],
        k_list=[1, 5, 10],
        num_trials=100,
    )

    print("\n" + "=" * 50)
    print(
        f"ASM2VEC | latency = {avg_ms_per_sample:.2f} ms/function (GD), "
        f"memory = {peak_mem:.1f} MB peak"
    )
    print("=" * 50)

    for pool, metrics in report.items():
        print(f"\n[{pool}]")
        print(f"NDCG@10:  {metrics['NDCG@10']:.4f}")
        print(f"Recall@1: {metrics['Recall@1']:.4f}")
        print(f"MRR:      {metrics['MRR']:.4f}")


if __name__ == "__main__":
    main()
