"""Reproduce the paper's numerical results from the included observations."""
import argparse
from src.analysis.verify_results import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', help='Directory outside this package for regenerated tables.')
    parser.add_argument('--scope', choices=['main', 'all'], default='main',
                        help='Main statistics (default), or all analyses with the supplementary archive.')
    args = parser.parse_args()
    run(output_dir=args.output_dir, scope=args.scope)
