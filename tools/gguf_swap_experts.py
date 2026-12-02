"""Make a GGUF that is BASE with some tensors taken from DONOR (same model, other quantization), copied byte for byte.

  PYTHONPATH=<ik_llama.cpp>/gguf-py python tools/gguf_swap_experts.py BASE.gguf DONOR.gguf OUT.gguf \
      [--pattern ffn_gate_up_exps] [--only-type IQ2_XS] [--donor-only]

A tensor of BASE is replaced when its name contains --pattern and (with --only-type) its type in BASE is that one:
for UD-Q2_K_XL, --only-type IQ2_XS keeps the one layer unsloth stored at IQ3_XXS. ik_llama.cpp's gguf-py is needed
for its quantization types (IQ2_KS, IQ2_K, ...).

--donor-only writes just the tensors that would be swapped (BASE's metadata, DONOR's bytes): a small file to ship
somewhere that already has BASE, where running the swap again with it as DONOR rebuilds the same OUT.
"""
import argparse

import gguf


def decode_field(field):
    main = field.types[0]
    if main == gguf.GGUFValueType.ARRAY:
        sub = field.types[-1]
        if sub == gguf.GGUFValueType.STRING:
            return [str(bytes(field.parts[i]), encoding="utf-8") for i in field.data]
        return [v for i in field.data for v in field.parts[i].tolist()]
    if main == gguf.GGUFValueType.STRING:
        return str(bytes(field.parts[-1]), encoding="utf-8")
    return field.parts[-1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("donor")
    ap.add_argument("out")
    ap.add_argument("--pattern", default="ffn_gate_up_exps")
    ap.add_argument("--only-type", default="")
    ap.add_argument("--donor-only", action="store_true")
    args = ap.parse_args()

    base, donor = gguf.GGUFReader(args.base), gguf.GGUFReader(args.donor)
    dt = {t.name: t for t in donor.tensors}
    arch = decode_field(base.fields["general.architecture"])
    w = gguf.GGUFWriter(args.out, arch)
    for f in base.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, decode_field(f), f.types[0], sub_type=sub)
    chosen, swapped, types = [], 0, set()
    for t in base.tensors:
        if args.pattern in t.name and (not args.only_type or t.tensor_type.name == args.only_type):
            src = dt[t.name]
            assert list(src.shape) == list(t.shape), (t.name, src.shape, t.shape)
            swapped += 1
            types.add(f"{t.tensor_type.name} -> {src.tensor_type.name}")
            chosen.append(src)
        elif not args.donor_only:
            chosen.append(t)
    # independent of the donor's file name, so that a rebuild from a --donor-only file gives the same bytes
    w.add_string("general.quantize.swap", f"{args.pattern}: {', '.join(sorted(types))}")
    for t in chosen:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in chosen:
        w.write_tensor_data(t.data)
    w.close()
    print(f"{args.out}: {swapped} tensors from the donor, {len(chosen) - swapped} from the base")


if __name__ == "__main__":
    main()
