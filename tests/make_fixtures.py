"""
Generates test fixture files for the scanner test suite.

IMPORTANT: the "malicious" fixture below is built by hand-crafting pickle
opcodes as DATA (via pickle.dumps of an object whose __reduce__ points at
os.system("echo ...")). We never call pickle.load() on it anywhere in this
project - it exists solely as bytes on disk for the STATIC scanner to
analyze. The command itself is a harmless 'echo' so that even if someone
made a mistake and it got executed, the blast radius is zero. This mirrors
how EICAR works for antivirus testing: a standardized, detectable, but
inert test artifact.
"""

import pickle
import os

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "..", "samples")
os.makedirs(FIXTURES_DIR, exist_ok=True)


class BenignObject:
    def __init__(self, value):
        self.value = value


class _EvilReduceStandin:
    """
    Defines __reduce__ so that pickle.dumps() serializes a call to
    os.system("echo scanner-test-marker") as the reconstruction instruction.
    This is the exact mechanism real Hugging Face pickle exploits use
    (as documented in the JFrog/ReversingLabs write-ups on the
    baller423/goober2 incident) - just with a harmless payload command.
    """
    def __reduce__(self):
        return (os.system, ("echo scanner-test-marker",))


def make_benign_pickle():
    path = os.path.join(FIXTURES_DIR, "benign_model_state.pkl")
    obj = {"layer1.weight": [0.1, 0.2, 0.3], "meta": BenignObject("v1")}
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"wrote {path}")


def make_malicious_pattern_pickle():
    path = os.path.join(FIXTURES_DIR, "malicious_pattern.pkl")
    payload = _EvilReduceStandin()
    # We serialize it (pickle.dumps only WRITES bytes describing the call,
    # it does not invoke os.system here - only pickle.load would do that).
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"wrote {path} (contains os.system reference - NEVER unpickle this file)")


def make_obfuscated_pattern_pickle():
    """Simulates STACK_GLOBAL-based obfuscation some real attacks use to
    dodge naive string-matching scanners (module/name pulled dynamically
    rather than as a literal GLOBAL opcode arg)."""
    import pickletools
    path = os.path.join(FIXTURES_DIR, "obfuscated_pattern.pkl")
    # Build minimal opcode stream using STACK_GLOBAL manually via protocol 4+
    ops = pickle.dumps(_EvilReduceStandin(), protocol=4)
    with open(path, "wb") as f:
        f.write(ops)
    print(f"wrote {path}")


if __name__ == "__main__":
    make_benign_pickle()
    make_malicious_pattern_pickle()
    make_obfuscated_pattern_pickle()
