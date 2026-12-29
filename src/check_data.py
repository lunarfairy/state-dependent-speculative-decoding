"""Verify the Azure trace files against the SHA-256 checksums used in the paper."""
import hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = {
    "AzureLLMInferenceTrace_code.csv": "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6",
    "AzureLLMInferenceTrace_conv.csv": "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8",
}
ok = True
for f, h in EXPECTED.items():
    p = os.path.join(HERE, "..", "data", f)
    if not os.path.exists(p):
        print(f"missing {f}: download it from https://github.com/Azure/AzurePublicDataset (data/{f})"); ok = False; continue
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f, "OK" if got == h else f"CHECKSUM MISMATCH ({got})"); ok &= got == h
sys.exit(0 if ok else 1)
