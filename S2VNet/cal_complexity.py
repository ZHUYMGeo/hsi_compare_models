import torch
from thop import profile

from thop import profile
import torch


def print_thop_tree(
    layer_info,
    target="mamba1",
    max_depth=6,
):
    """
    Print detailed Params / GMACs / GFLOPs inside a target block.
    """

    if target not in layer_info:
        print(f"Cannot find block: {target}")
        print("Available blocks:")
        print(list(layer_info.keys()))
        return

    print("=" * 120)
    print(f"Detailed complexity inside: {target}")
    print("=" * 120)

    print(
        f"{'Module':70s}"
        f"{'Params(M)':>14s}"
        f"{'GMACs':>14s}"
        f"{'GFLOPs':>14s}"
    )

    print("=" * 120)

    def recursive_print(name, info, depth=0):

        if depth > max_depth:
            return

        # THOP:
        # info = (macs, params, children)
        macs = info[0]
        params = info[1]

        children = {}
        if len(info) >= 3 and isinstance(info[2], dict):
            children = info[2]

        indent_name = "  " * depth + name

        print(
            f"{indent_name:70s}"
            f"{params / 1e6:14.4f}"
            f"{macs / 1e9:14.4f}"
            f"{2 * macs / 1e9:14.4f}"
        )

        for child_name, child_info in children.items():
            recursive_print(
                child_name,
                child_info,
                depth + 1
            )

    recursive_print(
        target,
        layer_info[target],
        depth=0
    )

    print("=" * 120)


def get_detailed_complexity(
    model,
    input_shape,
    device="cuda",
):
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(
        1,
        *input_shape,
        device=device
    )

    with torch.no_grad():
        macs, params, layer_info = profile(
            model,
            inputs=(dummy_input,),
            verbose=False,
            ret_layer_info=True
        )

    print("=" * 100)
    print(f"{'Block':50s} {'Params(M)':>15s} {'GMACs':>15s} {'GFLOPs':>15s}")
    print("=" * 100)

    for name, info in layer_info.items():

        # THOP layer_info generally stores:
        # [MACs, Params, children_info]
        block_macs = info[0]
        block_params = info[1]

        print(
            f"{name:50s}"
            f"{block_params / 1e6:15.3f}"
            f"{block_macs / 1e9:15.3f}"
            f"{2 * block_macs / 1e9:15.3f}"
        )

    print("=" * 100)

    print(f"Total Params : {params / 1e6:.3f} M")
    print(f"Total GMACs  : {macs / 1e9:.3f}")
    print(f"Total GFLOPs : {2 * macs / 1e9:.3f}")


def print_params_per_block(model):
    print("=" * 90)
    print(f"{'Block':60s} {'Params (M)':>12s} {'Trainable (M)':>15s}")
    print("=" * 90)

    total = 0
    total_trainable = 0

    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        trainable = sum(
            p.numel()
            for p in module.parameters()
            if p.requires_grad
        )

        total += params
        total_trainable += trainable

        print(
            f"{name:60s} "
            f"{params / 1e6:12.3f} "
            f"{trainable / 1e6:15.3f}"
        )

    print("=" * 90)
    print(
        f"{'TOTAL':60s} "
        f"{total / 1e6:12.3f} "
        f"{total_trainable / 1e6:15.3f}"
    )

def get_model_complexity(
    model,
    input_shape,
    device="cuda",
    logger=None,
):

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    device = torch.device(device)
    model = model.to(device)

    # ---------------------------------------------------------
    # Parameters
    # ---------------------------------------------------------
    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # ---------------------------------------------------------
    # Dummy input
    # ---------------------------------------------------------
    dummy_input = torch.randn(
        1,
        *input_shape,
        device=device
    )

    # ---------------------------------------------------------
    # THOP MACs
    # ---------------------------------------------------------
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            macs, _ = profile(
                model,
                inputs=(dummy_input,),
                verbose=False,
            )

    except Exception as e:
        raise RuntimeError(
            f"THOP complexity calculation failed: {e}"
        )

    finally:
        if was_training:
            model.train()

    # ---------------------------------------------------------
    # Convert units
    # ---------------------------------------------------------
    params_M = total_params / 1e6
    trainable_params_M = trainable_params / 1e6

    gmacs = macs / 1e9

    # Convention:
    # 1 MAC = 1 multiplication + 1 addition = 2 FLOPs
    flops = 2.0 * macs
    gflops = flops / 1e9

    results = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "params_M": params_M,
        "trainable_params_M": trainable_params_M,
        "macs": macs,
        "gmacs": gmacs,
        "flops": flops,
        "gflops": gflops,
    }

    message = (
        "\n"
        "============================================================\n"
        "Model Complexity\n"
        "============================================================\n"
        f"Input shape       : (1, {', '.join(map(str, input_shape))})\n"
        f"Params            : {params_M:.3f} M\n"
        f"Trainable Params  : {trainable_params_M:.3f} M\n"
        f"MACs (THOP)       : {gmacs:.3f} GMACs\n"
        f"FLOPs (THOP)      : {gflops:.3f} GFLOPs\n"
        "============================================================"
    )

    print(message)

    if logger is not None:
        logger.info(message)

    return results