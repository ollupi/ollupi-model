"""只读核对 SGLang 源码、MoE 配置文件和本地 Qwen4 配置，不加载模型。"""

import argparse
import ast
import importlib.util
import json
import os
from importlib import metadata
from pathlib import Path


def package_root(source):
    if source is None:
        spec = importlib.util.find_spec("sglang")
        if spec and spec.submodule_search_locations:
            source = Path(next(iter(spec.submodule_search_locations)))
        else:
            raise ValueError("当前 Python 找不到 SGLang，请用 --source 指定源码目录")
    for root in (source / "python/sglang", source / "sglang", source):
        if (root / "srt/models").is_dir():
            return root.resolve()
    raise ValueError(f"{source} 下找不到 sglang/srt/models")


def model_info(path):
    config = json.loads((path / "config.json" if path.is_dir() else path).read_text())
    text = config.get("text_config") or config
    fields = ("hidden_size", "hc_count", "hc_lowrank", "num_hidden_layers",
              "num_experts", "num_experts_per_tok", "moe_intermediate_size",
              "ple_layer_ids", "ple_conv_kernel_size", "ngram_size", "dtype")
    result = {key: text[key] for key in fields if key in text}
    result["architectures"] = config.get("architectures")
    quant = config.get("quantization_config") or text.get("quantization_config") or {}
    keys = ("quant_method", "format", "bits", "group_size", "weight_block_size")
    result["quantization"] = {k: quant[k] for k in keys if k in quant}
    for group, obj in (quant.get("config_groups") or {}).items():
        weights = obj.get("weights") or {}
        result["quantization"][group] = {
            k: weights[k] for k in ("num_bits", "type", "group_size", "strategy")
            if k in weights
        }
    return result


def tuner_m_tiles(root):
    # 只读取字面量，不导入目标项目，不执行模型仓库代码。
    path = root.parent.parent / "benchmark/kernels/fused_moe_triton/common_utils.py"
    if path.is_file():
        for fn in ast.parse(path.read_text()).body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "get_rocm_configs_compute_bound":
                for loop in ast.walk(fn):
                    if (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
                            and loop.target.id == "block_m" and isinstance(loop.iter, (ast.List, ast.Tuple))
                            and all(isinstance(v, ast.Constant) and isinstance(v.value, int)
                                    for v in loop.iter.elts)):
                        return [v.value for v in loop.iter.elts]
    return None


def inspect_source(root, device):
    srt = root / "srt"
    hc = srt / "layers/hyperconnection.py"
    thresholds = {}
    if hc.is_file():
        for node in ast.parse(hc.read_text()).body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for name in node.targets:
                    if isinstance(name, ast.Name) and name.id.startswith("_HIP_"):
                        thresholds[name.id] = node.value.value
    qwen = srt / "models/qwen4_exp.py"
    condition = None
    if qwen.is_file():
        code = qwen.read_text()
        for fn in ast.parse(code).body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "_use_qwen4_varlen_prefill":
                first = next((n for n in fn.body if isinstance(n, ast.If)), None)
                if first:
                    condition = ast.get_source_segment(code, first.test)
    base = srt / "layers/moe/moe_runner/triton_utils"
    configs = Path(os.environ.get("SGLANG_MOE_CONFIG_DIR", base)) / "configs"
    tables = sorted(configs.glob("triton_*/*.json")) if configs.is_dir() else []
    results = {
        "package": str(root), "hc_hip_constants": thresholds,
        "ple_varlen_first_if": condition, "moe_config_path": str(configs),
        "rocm_tuner_block_m": tuner_m_tiles(root),
        "tables_scanned": len(tables),
        "int4_w4a16_tables": sum("dtype=int4_w4a16" in p.name for p in tables),
    }
    if device and tables:
        selector = ",device_name=" + device.replace(" ", "_")
        matches = [str(p.relative_to(configs)) for p in tables
                   if selector + "," in p.name or p.name.endswith(
                       (selector + ".json", selector + "_down.json"))]
        results["device_name"] = device
        results["device_tables"] = matches
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="SGLang 仓库或包目录，默认当前 Python 环境")
    parser.add_argument("--model", type=Path, help="只读本地模型目录或 config.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device-name", help="静态匹配配置文件名，不探测硬件")
    group.add_argument("--gpu", action="store_true", help="用 PyTorch 查看当前可见的第 0 张卡")
    args = parser.parse_args()
    report = {}
    try:
        root = package_root(args.source)
        if args.model:
            report["model"] = model_info(args.model)
        device = args.device_name
        if args.gpu:
            import torch
            if not torch.cuda.is_available():
                parser.error("当前 PyTorch 未发现可用的 HIP/CUDA 设备")
            props = torch.cuda.get_device_properties(0)
            device = torch.cuda.get_device_name(0)
            report["gpu"] = dict(name=device, arch=getattr(props, "gcnArchName", None),
                                 memory_bytes=props.total_memory, hip=torch.version.hip)
        report["source"] = inspect_source(root, device)
    except (OSError, ValueError, ImportError, SyntaxError) as exc:
        parser.error(str(exc))
    if args.source is None:
        report["installed"] = {}
        for name in ("sglang", "torch", "triton", "pytorch-triton-rocm"):
            try:
                report["installed"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
