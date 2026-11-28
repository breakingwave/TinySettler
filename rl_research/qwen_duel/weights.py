"""Fetch the browser agent's pinned weights and open them with native MLX."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REVISION = "80b3abcec6c3b3f5355dc0cc99cc4fb578f192bc"
MODEL = "mlc-ai/Qwen3-1.7B-q4f16_1-MLC"
CACHE = ROOT / ".cache/qwen-duel" / REVISION
METADATA = {
    "mlc-chat-config.json": "f5e726b50363ffaae83f063ad40ddb67394e7da090d251cf549a69d5f899d58a",
    "ndarray-cache.json": "c0ebbdf8326d2839f77246446c01e5504ecadd6cc1279ef5873d34d15bf59104",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def checksum(path, algorithm):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def download(name, algorithm, digest):
    dest = CACHE / name
    if dest.exists() and checksum(dest, algorithm) == digest:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20",
                    "--max-time", "300", url, "-o", str(tmp)], check=True)
    if checksum(tmp, algorithm) != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    tmp.replace(dest)


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, digest in METADATA.items():
        download(name, "sha256", digest)
    shards = json.loads((CACHE / "ndarray-cache.json").read_text())["records"]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda shard: download(shard["dataPath"], "md5", shard["md5sum"]), shards))
    print(f"Verified {len(shards)} shards, {sum(s['nbytes'] for s in shards)} bytes, {REVISION}")


def load_model():
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from tokenizers import Tokenizer

    for name, digest in METADATA.items():
        if checksum(CACHE / name, "sha256") != digest:
            raise ValueError(f"Invalid model metadata {name}")
    config = json.loads((CACHE / "mlc-chat-config.json").read_text())
    args = config["model_config"]
    model = Model(ModelArgs.from_dict(dict(args, model_type="qwen3",
                                            max_position_embeddings=config["context_window_size"])))
    shards = json.loads((CACHE / "ndarray-cache.json").read_text())["records"]
    arrays = {}
    for shard in shards:
        path = CACHE / shard["dataPath"]
        if checksum(path, "md5") != shard["md5sum"]:
            raise ValueError(f"Invalid model shard {path.name}")
        for rec in shard["records"]:
            arrays[rec["name"]] = np.memmap(path, dtype=rec["dtype"], mode="r",
                                             offset=rec["byteOffset"], shape=tuple(rec["shape"]))

    # MLC stores eight consecutive 4-bit codes per word and one FP16 scale
    # per 32 weights. Reconstruct the original FP16 values without requantizing.
    def unpack(packed, scales):
        result = np.empty((len(packed), packed.shape[1] * 8), dtype=np.float16)
        for start in range(0, len(packed), 128):
            words = packed[start:start + 128]
            digits = ((words[:, :, None] >> shifts) & 15).reshape(len(words), -1, 32)
            values = (digits.astype(np.int16) - 7).astype(np.float16)
            result[start:start + len(words)] = (values * scales[start:start + 128, :, None]).reshape(len(words), -1)
        return result

    weights = []
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    for name, value in arrays.items():
        if name.endswith(".q_scale"):
            continue
        if name.endswith(".q_weight"):
            prefix = name.removesuffix(".q_weight")
            value = unpack(value, arrays[prefix + ".q_scale"])
            name = prefix + ".weight"
        if ".c_attn." in name:
            sizes = [args[k] * args["head_dim"] for k in ("num_attention_heads", "num_key_value_heads")]
            names = [name.replace(".c_attn.", f".{p}_proj.") for p in ("q", "k", "v")]
            pieces = np.split(value, np.cumsum(sizes), axis=0)
        elif ".gate_up_proj." in name:
            names = [name.replace("gate_up_proj", p) for p in ("gate_proj", "up_proj")]
            pieces = np.split(value, 2, axis=0)
        else:
            names, pieces = [name], [value]
        weights.extend((key, mx.array(piece)) for key, piece in zip(names, pieces, strict=True))
    model.load_weights(weights, strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model, Tokenizer.from_file(str(CACHE / "tokenizer.json"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fetch()
