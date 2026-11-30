"""Export the 24-pair table and scalar inputs for the shared surface proof."""
import argparse
from pathlib import Path

from CertificateInput import write_certificate
from GenerateFrozen16Witnesses import load_verifier


def generate(destination):
    verifier = load_verifier()
    write_certificate(destination, verifier.weight_tables()[48], verifier.ACTION, verifier.BUDGET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate(parser.parse_args().destination)
