"""Command-line entry point for optimization and exact verification."""
import argparse
from fractions import Fraction
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    c = sub.add_parser('check',help='Check all final witnesses and reproduce Table I rounding')
    c.add_argument('--results',default=str(Path(__file__).parent/'results'))
    v = sub.add_parser('verify',help='Run continuous exact verification')
    v.add_argument('result')
    v.add_argument('--output',required=True)
    v.add_argument('--workers',type=int,default=1)
    v.add_argument('--chunk',type=int,default=16)
    v.add_argument('--start',type=int,default=0)
    v.add_argument('--stop',type=int)
    o = sub.add_parser('optimize',help='Optimize the PSD Gram matrix and control on a finite grid')
    o.add_argument('--D',type=int,required=True)
    o.add_argument('--output',required=True)
    o.add_argument('--grid',type=int,default=360)
    o.add_argument('--rounds',type=int,default=40)
    o.add_argument('--workers',type=int,default=1)
    o.add_argument('--seed',type=int,default=7102)
    o.add_argument('--warm-start')
    b = sub.add_parser('build',help='Optimize the control and prepare an exact witness for verification')
    b.add_argument('source')
    b.add_argument('--output',required=True)
    b.add_argument('--grid',type=int,default=5760)
    b.add_argument('--margin',type=float,default=2e-6)
    b.add_argument('--cushion',type=float,default=2e-7)
    b.add_argument('--curvature',type=Fraction,default=Fraction(1,2))
    b.add_argument('--workers',type=int,default=1)
    args = vars(p.parse_args())
    command = args.pop('command')
    if command == 'check':
        from exchange_bound.verification import check_table
        check_table(args['results'])
    elif command == 'verify':
        from exchange_bound.verification import verify
        args['path'] = args.pop('result')
        verify(**args)
    elif command == 'optimize':
        from exchange_bound.optimization import optimize
        optimize(**args)
    elif command == 'build':
        from exchange_bound.control_builder import build
        build(**args)


if __name__ == '__main__':
    main()
