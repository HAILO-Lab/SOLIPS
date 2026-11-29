"""Explicit opt-in for hosted-model calls from construction utilities."""
import os
import sys

def consume_api_flag():
    if '--allow-api-calls' in sys.argv:
        sys.argv.remove('--allow-api-calls')
        os.environ['SOLIPS_ALLOW_API_CALLS'] = '1'

def require_api_permission():
    if os.environ.get('SOLIPS_ALLOW_API_CALLS') != '1':
        raise RuntimeError('Model calls are disabled. Review the inputs, then pass --allow-api-calls explicitly.')


def dispatch(stages, *, passthrough=()):
    """Select a construction stage while keeping its own argument parser."""
    import argparse
    args = sys.argv[1:]
    if not args or args[0] in ('-h', '--help'):
        parser = argparse.ArgumentParser(description='Dataset construction stages: ' + ', '.join(stages))
        parser.add_argument('stage', choices=tuple(stages))
        parser.print_help()
        return 0
    stage = args[0]
    if stage not in stages:
        raise SystemExit('Unknown construction stage: ' + stage)
    saved = sys.argv[:]
    try:
        sys.argv = [saved[0], *(args if stage in passthrough else args[1:])]
        return stages[stage]()
    finally:
        sys.argv = saved
