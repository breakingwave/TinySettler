"""Render Qwen SFT rows from replay-verified conversations. No model weights are loaded."""
import argparse
import gzip
import json
from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer

REVISIONS = {"Qwen3-1.7B":"70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
             "Qwen3.5-2B":"15852e8c16360a2fea060d615a32b45270f8a8fc"}


def render(tokenizer, decision):
    history=[]
    turn=0
    for message in decision["messages"]:
        if message["role"]!="assistant":
            history.append(message)
            continue
        kw=dict(tools=decision["tools"],enable_thinking=True,tokenize=False)
        prefix=tokenizer.apply_chat_template(history,add_generation_prompt=True,**kw)
        full=tokenizer.apply_chat_template([*history,message],add_generation_prompt=False,**kw)
        assert full.startswith(prefix) and full.endswith(tokenizer.eos_token+"\n")
        target=full[len(prefix):-1]
        trace=message["reasoning_content"].strip()
        assert not trace or trace in full[len(prefix):]
        prefix_ids=tokenizer.backend_tokenizer.encode(prefix,add_special_tokens=False).ids
        target_ids=tokenizer.backend_tokenizer.encode(target,add_special_tokens=False).ids
        assert target_ids[-1]==tokenizer.eos_token_id and len(target_ids)>1
        assert tokenizer.backend_tokenizer.decode(target_ids,skip_special_tokens=False)==target
        has_calls=bool(message.get("tool_calls"))
        if has_calls:
            assert target.count("<tool_call>")>=len(message["tool_calls"])
        else:
            assert target.endswith(message["content"]+tokenizer.eos_token)
        turn+=1
        if message.get("trainable", True):
            yield dict(id=decision["id"]+f"-r{turn}",input_ids=prefix_ids+target_ids,
                       labels=[-100]*len(prefix_ids)+target_ids)
        # Sail received the previous call and its result in subsequent inputs.
        # Its private reasoning strings were not included in those requests.
        history.append({k:v for k,v in message.items() if k not in ("reasoning_content", "trainable")})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",choices=REVISIONS,required=True)
    p.add_argument("--splits",nargs="+",choices=("train","validation","test","pilot"),default=("train","validation","test"))
    p.add_argument("--local-tokenizers",type=Path,help="Root of official snapshots, each with revision.txt")
    args=p.parse_args()
    rev=REVISIONS[args.model]
    if args.local_tokenizers:
        src=args.local_tokenizers/args.model
        assert (src/"revision.txt").read_text().strip()==rev
        tokenizer=AutoTokenizer.from_pretrained(src,local_files_only=True)
    else:
        tokenizer=AutoTokenizer.from_pretrained("Qwen/"+args.model,revision=rev)
    out=args.out/args.model
    out.mkdir(exist_ok=True)
    metrics={}
    for split in args.splits:
        stats=Counter();dst=out/(split+".jsonl.gz")
        with gzip.open(args.out/"conversations"/dst.name,"rt") as src, gzip.open(dst.with_suffix(".tmp"),"wt",compresslevel=2) as dest:
            for line in src:
                decision=json.loads(line);stats["decisions"]+=1
                for row in render(tokenizer,decision):
                    assert len(row["labels"])==len(row["input_ids"])<=tokenizer.model_max_length
                    stats["rows"]+=1
                    stats["input_tokens"]+=len(row["input_ids"])
                    stats["target_tokens"]+=len(row["labels"])-row["labels"].count(-100)
                    stats["max_length"]=max(stats["max_length"],len(row["labels"]))
                    dest.write(json.dumps(row,separators=(",",":"))+"\n")
        dst.with_suffix(".tmp").replace(dst)
        metrics[split]=stats
        print(args.model,split,stats,flush=True)
    (out/"stats.json").write_text(json.dumps(dict(model="Qwen/"+args.model,revision=rev,splits=metrics),indent=2)+"\n")


if __name__=="__main__":
    main()
