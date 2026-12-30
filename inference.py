
import argparse
import re
import sys
import time
import statistics
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize(text: str) -> str:
    text = text.replace("’", "'")
    return " ".join(text.lower().split())


class CausalAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")

        self.n_head = n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        hd = c // self.n_head

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(b, t, self.n_head, hd).transpose(1, 2)
        k = k.view(b, t, self.n_head, hd).transpose(1, 2)
        v = v.view(b, t, self.n_head, hd).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )

        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalAttention(d_model, n_head)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: Dict[str, int], vocab_size: int):
        super().__init__()

        self.block_size = cfg["BLOCK_SIZE"]

        d_model = cfg["D_MODEL"]
        n_head = cfg["N_HEAD"]
        n_layer = cfg["N_LAYER"]
        d_ff = cfg["D_FF"]

        self.embedding = nn.Embedding(vocab_size, d_model)

        self.position = nn.Parameter(
            torch.randn(1, self.block_size, d_model) * 0.02
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_head, d_ff)
            for _ in range(n_layer)
        ])

        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, t = input_ids.shape

        if t > self.block_size:
            raise ValueError("Input exceeds BLOCK_SIZE")

        x = self.embedding(input_ids) + self.position[:, :t, :]

        for block in self.blocks:
            x = block(x)

        return self.lm_head(self.final_ln(x))


class StoryPredictor:

    def __init__(self, checkpoint_path: Path, device: str):

        try:
            ckpt = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True
            )
        except TypeError:
            ckpt = torch.load(
                checkpoint_path,
                map_location=device
            )

        vocab = ckpt.get("vocab")
        cfg = ckpt.get("config")

        if not vocab or not cfg:
            raise ValueError("Checkpoint missing vocab or config")

        self.device = device
        self.vocab = vocab
        self.cfg = cfg

        self.char_to_id = {
            tok: i for i, tok in enumerate(vocab)
        }

        self.id_to_char = {
            i: tok for i, tok in enumerate(vocab)
        }

        self.pad_id = self.char_to_id.get("<PAD>", 0)
        self.bos_id = self.char_to_id.get("<BOS>", 1)
        self.eos_id = self.char_to_id.get("<EOS>", 2)

        self.block_size = cfg["BLOCK_SIZE"]

        self.model = TinyGPT(cfg, len(vocab)).to(device)

        self.model.load_state_dict(
            ckpt["model"],
            strict=True
        )

        self.model.eval()

        self.epoch = ckpt.get("epoch", -1)
        self.train_loss = ckpt.get("train_loss", float("nan"))

    def encode(self, text: str) -> List[int]:

        unknown = sorted({
            ch for ch in text
            if ch not in self.char_to_id
        })

        if unknown:
            raise ValueError(
                f"Unsupported characters: {unknown!r}"
            )

        return [self.char_to_id[ch] for ch in text]

    @staticmethod
    def _apply_top_k_top_p(
        logits: torch.Tensor,
        top_k: int,
        top_p: float
    ) -> torch.Tensor:

        if top_k > 0:
            k = min(top_k, logits.numel())
            thresh = torch.topk(logits, k).values[-1]

            logits = torch.where(
                logits < thresh,
                torch.full_like(logits, -float("inf")),
                logits
            )

        if 0.0 < top_p < 1.0:

            sorted_logits, sorted_idx = torch.sort(
                logits,
                descending=True
            )

            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)

            remove_mask = cum_probs > top_p
            remove_mask[..., 0] = False

            sorted_logits = torch.where(
                remove_mask,
                torch.full_like(sorted_logits, -float("inf")),
                sorted_logits
            )

            logits = torch.empty_like(logits).scatter_(
                -1,
                sorted_idx,
                sorted_logits
            )

        return logits

    def generate_stream(
        self,
        prompt: str,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        max_new_tokens: Optional[int] = None,
        include_prompt: bool = True,
    ) -> Iterator[str]:

        norm_prompt = normalize(prompt)

        ids = [self.bos_id] + self.encode(norm_prompt)

        if include_prompt:
            for ch in norm_prompt:
                yield ch

        # 严格限制最大生成数量
        remaining = self.block_size - len(ids)

        if max_new_tokens is not None:
            remaining = min(remaining, max_new_tokens)

        blocked = [
            i for i in (self.pad_id, self.bos_id)
            if i >= 0
        ]

        with torch.inference_mode():

            for _ in range(remaining):

                x = torch.tensor(
                    [ids],
                    dtype=torch.long,
                    device=self.device
                )

                logits = self.model(x)[0, -1].clone()

                if blocked:
                    logits[blocked] = -float("inf")

                if temperature <= 0.0:

                    next_id = int(logits.argmax().item())

                else:

                    scaled = logits / temperature

                    scaled = self._apply_top_k_top_p(
                        scaled,
                        top_k,
                        top_p
                    )

                    probs = F.softmax(scaled, dim=-1)

                    next_id = int(
                        torch.multinomial(probs, 1).item()
                    )

                if next_id == self.eos_id:
                    break

                ids.append(next_id)

                yield self.id_to_char[next_id]


def synchronize(device: str):

    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def benchmark(
    predictor: StoryPredictor,
    prompt: str,
    runs: int,
    warmup: int,
    max_new_tokens: Optional[int],
    temperature: float,
    top_k: int,
    top_p: float,
):

    print("\n========== TinyGPT Benchmark ==========")

    print(f"Device: {predictor.device}")
    print(f"Prompt: {prompt}")
    print(f"Warmup runs: {warmup}")
    print(f"Benchmark runs: {runs}")

    print("\nWarming up...")

    # 预热，不计入最终成绩
    for _ in range(warmup):

        for _ in predictor.generate_stream(
            prompt=prompt,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            include_prompt=False,
        ):
            pass

    synchronize(predictor.device)

    print("Warmup complete.\n")

    results = []

    for run in range(runs):

        synchronize(predictor.device)

        start = time.perf_counter()

        generated_tokens = 0

        for _ in predictor.generate_stream(
            prompt=prompt,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            include_prompt=False,
        ):
            generated_tokens += 1

        synchronize(predictor.device)

        elapsed = time.perf_counter() - start

        tps = (
            generated_tokens / elapsed
            if elapsed > 0 else 0.0
        )

        results.append({
            "tokens": generated_tokens,
            "time": elapsed,
            "tps": tps
        })

        print(
            f"Run {run + 1:02d}: "
            f"{generated_tokens:5d} tokens | "
            f"{elapsed:.4f} sec | "
            f"{tps:.2f} tokens/s"
        )

    total_tokens = sum(r["tokens"] for r in results)
    total_time = sum(r["time"] for r in results)

    average_tps = (
        total_tokens / total_time
        if total_time > 0 else 0.0
    )

    run_tps = [r["tps"] for r in results]

    print("\n========== Results ==========")

    print(f"Total generated tokens: {total_tokens}")
    print(f"Total inference time: {total_time:.4f} sec")

    print(f"Average throughput: {average_tps:.2f} tokens/s")
    print(f"Median throughput: {statistics.median(run_tps):.2f} tokens/s")

    print(
        f"Average tokens per run: "
        f"{statistics.mean(r['tokens'] for r in results):.1f}"
    )

    print("======================================")

def stream_print(
    predictor: StoryPredictor,
    prompt: str,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new_tokens: Optional[int],
    include_prompt: bool,
) -> None:

    import time

    generated_tokens = 0

    start_time = time.perf_counter()

    for ch in predictor.generate_stream(
        prompt=prompt,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        include_prompt=include_prompt,
    ):
        sys.stdout.write(ch)
        sys.stdout.flush()

        # 只统计新生成的字符，不统计输入 prompt
        if ch not in normalize(prompt) or generated_tokens >= 0:
            generated_tokens += 1

    elapsed = time.perf_counter() - start_time

    tokens_per_second = (
        generated_tokens / elapsed if elapsed > 0 else 0
    )

    print("\n")
    print("=" * 45)
    print(f"Generated tokens : {generated_tokens}")
    print(f"Inference time   : {elapsed:.4f} sec")
    print(f"Tokens per second: {tokens_per_second:.2f} tokens/s")
    print(f"Latency per token: {elapsed / generated_tokens * 1000:.2f} ms"
          if generated_tokens else "Latency per token: N/A")
    print("=" * 45)

def parse_args():

    parser = argparse.ArgumentParser(
        description="TinyGPT-IT Stories Inference and Benchmark"
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent /
               "tinygpt_it_stories.pt"
    )

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    parser.add_argument("--prompt", type=str, default=None)

    parser.add_argument("--temperature", type=float, default=0.0)

    parser.add_argument("--top-k", type=int, default=0)

    parser.add_argument("--top-p", type=float, default=1.0)

    parser.add_argument("--max-new-tokens", type=int, default=None)

    parser.add_argument(
        "--no-prompt",
        action="store_true"
    )

    # Benchmark options
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run inference speed benchmark"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2
    )

    return parser.parse_args()


def main():

    args = parse_args()

    if args.runs < 1 or args.warmup < 0:
        raise ValueError("runs must be >= 1 and warmup must be >= 0")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    predictor = StoryPredictor(
    checkpoint_path=Path(r"D:\Microsoft VS Code\tinygpt_it_stories.pt"),
    device=args.device
    )

    print(
        f"Loaded {args.checkpoint} on {args.device}\n"
        f"Epoch: {predictor.epoch}\n"
        f"Train loss: {predictor.train_loss:.6f}"
    )

    if args.benchmark:

        prompt = args.prompt or "un giovane pescatore"

        benchmark(
            predictor=predictor,
            prompt=prompt,
            runs=args.runs,
            warmup=args.warmup,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )

        return

    if args.prompt is not None:

        stream_print(
            predictor=predictor,
            prompt=args.prompt,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            include_prompt=not args.no_prompt,
        )

        return

    print("\nInteractive mode. Type /exit to quit.")

    while True:

        try:
            text = input("\nStart > ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if re.fullmatch(
            r"/(exit|quit)|exit|quit",
            text,
            flags=re.IGNORECASE
        ):
            break

        if not text:
            continue

        try:
            stream_print(
                predictor=predictor,
                prompt=text,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                include_prompt=not args.no_prompt,
            )

        except ValueError as exc:
            print("Input error:", exc)


if __name__ == "__main__":
    main()
