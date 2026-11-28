import argparse,json

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    v=sub.add_parser('verify-pack');v.add_argument('--dataset',required=True);v.add_argument('--out',required=True);v.add_argument('--report',required=True)
    q=sub.add_parser('prepare');q.add_argument('--packed',required=True);q.add_argument('--out',required=True);q.add_argument('--updates',type=int,default=20000)
    for name in ('fit','smoke'):
        q=sub.add_parser(name);q.add_argument('--config',required=True);q.add_argument('--out',required=True);q.add_argument('--device',default='cpu');q.add_argument('--packed')
        if name=='fit':
            q.add_argument('--resume')
            from .tracking import add_arguments
            add_arguments(q)
        else:q.add_argument('--updates',type=int,default=12);q.add_argument('--cpu-receipt');q.add_argument('--boards')
    q=sub.add_parser('evaluate');q.add_argument('--checkpoint',required=True);q.add_argument('--panel',required=True);q.add_argument('--dataset',required=True);q.add_argument('--out',required=True);q.add_argument('--depth',type=int,choices=[1,2],default=2);q.add_argument('--max-games',type=int)
    a=p.parse_args();kw=vars(a);command=kw.pop('command')
    if command=='verify-pack':
        from .verify_pack import verify_pack;verify_pack(**kw)
    elif command=='prepare':
        from .prepare import prepare;prepare(**kw)
    elif command in ('fit','smoke'):
        kw['config_path']=kw.pop('config')
        if command=='fit':
            from .runner import run_fit
            from .tracking import options_from_kwargs
            kw['tracking']=options_from_kwargs(kw);run_fit(**kw)
        else:
            from .smoke import smoke;print(json.dumps(smoke(**kw)))
    elif command=='evaluate':
        from .evaluate import play;play(**kw)
if __name__=='__main__':main()
