import argparse
import json
import numpy as np
from . import evaluate

def main():
    parser = argparse.ArgumentParser(description="M-SAN ordinal diagnostics")
    parser.add_argument("command", choices=["demo"])
    parser.parse_args()
    logits = np.arange(5)[:, None] - np.arange(4) - 0.5
    correct, above = evaluate(logits, np.arange(1,6), [1,3,6,12,24])
    print(json.dumps(dict(synthetic=True, correct=int(correct.sum()),
                          above=above.sum(axis=0).tolist())))

if __name__ == "__main__":
    main()
