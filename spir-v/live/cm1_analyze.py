#!/usr/bin/env python3
"""cm1 campaign analyzer (host side).

Usage: cm1_analyze.py <workdir> <mesa-version>

Reads <workdir>/{runs.tsv,names.txt,out/<pass>/<case>.{bin,log}} written by
run_amd_radv_cm1_campaign_in_podman.sh, prints the verdict table, and rewrites
<workdir>/summary.tsv. Extracted verbatim from the campaign script so verdicts
can be regenerated from saved outputs without touching the GPU.
"""
import pathlib, struct, sys
work = pathlib.Path(sys.argv[1]); mesa = sys.argv[2]
GOLDEN = 0x3e46c000

def bits(path):
    b = path.read_bytes()
    return struct.unpack_from("<I", b, 0)[0], b

runs = {}   # (pass, name) -> rc
for line in (work / "runs.tsv").read_text().splitlines():
    p, name, rc = line.split("\t")
    runs[(int(p), name)] = int(rc)
names = [l.strip() for l in (work / "names.txt").read_text().splitlines() if l.strip()]

def out(p, name):
    f = work / "out" / str(p) / (name + ".bin")
    return f if f.exists() else None

def logbits(p, name):
    lg = work / "out" / str(p) / (name + ".log")
    if not lg.exists():
        return None, None
    txt = lg.read_text(errors="replace")
    b = None
    for tok in txt.split():
        if tok.startswith("o0bits=0x"):
            b = int(tok.split("0x")[1], 16)
    canary = None
    if "CANARY_DIRTY_BEYOND=" in txt:
        canary = int(txt.split("CANARY_DIRTY_BEYOND=")[1].split()[0])
    return b, canary

rows = []
verdicts = []
for name in names:
    rc1, rc2 = runs.get((1, name), -1), runs.get((2, name), -1)
    b1, c1 = logbits(1, name)
    b2, c2 = logbits(2, name)
    det = "DET" if (b1 is not None and b1 == b2) else ("FLAKY" if b1 is not None else "NOOUT")
    rows.append((name, rc1, rc2, b1, b2, c1, c2, det))

print(f"== cm1 campaign, Mesa {mesa}: {len(names)} cases x2 passes + final canary ==")
print(f"{'case':32s} rc1  rc2  o0bits(p1)   canary  det")
for name, rc1, rc2, b1, b2, c1, c2, det in rows:
    print(f"{name:32s} {rc1:3d} {rc2:3d}  "
          f"{('0x%08x' % b1) if b1 is not None else '----':10s}  "
          f"{('%d' % c1) if c1 is not None else '-':>5s}  {det}")

# golden anchor (passes 1, 2 + final canary run)
g = []
for p in (1, 2, 3):
    b, _ = logbits(p, "canon_nf")
    if b is not None:
        g.append(b)
canon_ok = bool(g) and all(b == GOLDEN for b in g)
verdicts.append(("golden canon_nf == 0x3e46c000", "PASS" if canon_ok else "FAIL",
                 f"{len(g)} runs, bits seen: {sorted(set('0x%08x' % b for b in g))}"))

# determinism across passes
flaky = [name for name, rc1, rc2, b1, b2, c1, c2, det in rows if det == "FLAKY"]
noout = [name for name, rc1, rc2, b1, b2, c1, c2, det in rows if det == "NOOUT"]
verdicts.append(("pass1 == pass2 (bitwise)", "PASS" if not flaky else "FAIL",
                 f"flaky: {flaky or 'none'}; no-output: {noout or 'none'}"))

# B4 over-read table
print("\n-- B4: over-read detection (z=zero past KV, mK=K marker 30, mV=V marker 7) --")
for mod in ("nf", "f"):
    for kv in (64, 96, 100, 113, 128):
        vals = {}
        for var in ("z", "mK", "mV"):
            name = f"b4_{mod}_kv{kv}_{var}"
            b, _ = logbits(1, name)
            vals[var] = b
        if any(v is None for v in vals.values()):
            verdict = "MISSING"
        else:
            k_over = vals["mK"] != vals["z"]
            v_over = vals["mV"] != vals["z"]
            verdict = f"K-overread={'YES' if k_over else 'no'} V-overread={'YES' if v_over else 'no'}"
        print(f"  {mod} kv{kv:3d}: " + " ".join(
            f"{k}=0x{v:08x}" if v is not None else f"{k}=----" for k, v in vals.items())
            + f"  -> {verdict}")

# Clamp=1 control
print("\n-- Clamp=1 controls (bounds check must suppress over-read) --")
for mod in ("nf", "f"):
    z, _ = logbits(1, f"b4_{mod}_kv100_clamp1_z")
    mk, _ = logbits(1, f"b4_{mod}_kv100_clamp1_mK")
    z0, _ = logbits(1, f"b4_{mod}_kv100_z")
    if z is None or mk is None:
        print(f"  {mod}: MISSING")
    else:
        print(f"  {mod}: clamp1 mK {'==' if mk == z else '!='} clamp1 z; "
              f"clamp1 z {'==' if z == z0 else '!='} clamp0 z")

# B5
print("\n-- B5 malformed pushes --")
for name, rc1, rc2, b1, b2, c1, c2, det in rows:
    if name.startswith("b5_"):
        print(f"  {name}: rc=({rc1},{rc2}) bits=({('0x%08x' % b1) if b1 is not None else '----'},"
              f"{('0x%08x' % b2) if b2 is not None else '----'}) {det}")

# Q8 identity
print("\n-- Q8_0 vs F16 bit-identity --")
for mod in ("nf", "f"):
    q8, _ = logbits(1, f"q8_{mod}")
    canon, _ = logbits(1, f"canon_{mod}")
    if q8 is None or canon is None:
        print(f"  {mod}: MISSING")
    else:
        print(f"  {mod}: q8=0x{q8:08x} canon=0x{canon:08x} -> "
              f"{'IDENTICAL' if q8 == canon else 'DIFFER'}")

# tails
print("\n-- tails --")
for name in ("tail_nf_hsk72", "tail_f_hsk256"):
    b1, c1 = logbits(1, name)
    b2, _ = logbits(2, name)
    rc1 = runs.get((1, name), -1)
    print(f"  {name}: rc={rc1} bits=0x{b1:08x}" if b1 is not None else f"  {name}: rc={rc1} NO OUTPUT")

# canary
dirty = [(name, c1) for name, rc1, rc2, b1, b2, c1, c2, det in rows if c1 not in (0, None)]
verdicts.append(("O-buffer canary clean (no writes past N*HSV*4)",
                 "PASS" if not dirty else "FAIL", f"dirty: {dirty or 'none'}"))

# hangs
hangs = [name for name, rc1, rc2, *_ in rows if rc1 == 124 or rc2 == 124]
verdicts.append(("no hangs (timeout 10)", "PASS" if not hangs else "FAIL", f"hung: {hangs or 'none'}"))

print("\n-- verdicts --")
for label, status, detail in verdicts:
    print(f"  [{status}] {label}: {detail}")

with open(work / "summary.tsv", "w") as f:
    f.write("case\trc1\trc2\to0bits_p1\to0bits_p2\tcanary_p1\tcanary_p2\tdet\n")
    for name, rc1, rc2, b1, b2, c1, c2, det in rows:
        f.write(f"{name}\t{rc1}\t{rc2}\t{b1 if b1 is not None else ''}\t"
                f"{b2 if b2 is not None else ''}\t{c1 if c1 is not None else ''}\t"
                f"{c2 if c2 is not None else ''}\t{det}\n")
print(f"\nsummary: {work / 'summary.tsv'}")
