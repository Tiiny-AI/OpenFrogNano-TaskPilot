"""Compatibility entry point for the plain grader; images belong to TaskPilot.

Legacy launch flags are accepted without importing Hermes or acquiring leases.
New deployments should invoke swe_grader directly.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hermes-path')
    parser.add_argument('--image-config')
    parser.add_argument('config')
    args = parser.parse_args()
    from taskpilot.sandbox import clear_rl_sandbox_environment
    clear_rl_sandbox_environment()
    from swe_grader.cli import main as serve
    return serve(['serve', args.config])


if __name__ == '__main__':
    raise SystemExit(main())
