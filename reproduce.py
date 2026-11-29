"""Calculate statistics from SOLIPS observations."""
import argparse
from src.analysis.analyze import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', help='Input data directory (default: data/ beside this script).')
    parser.add_argument('--output-dir', help='Output directory outside the repository (default: ../solips_results).')
    parser.add_argument('--scope', choices=['main', 'all'], default='main',
                        help='Main statistics, or all analyses with the supplementary data.')
    args = parser.parse_args()
    run(output_dir=args.output_dir, scope=args.scope, data_dir=args.data_dir)
