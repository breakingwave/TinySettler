"""Tests for independent screening, pairing and immutable completion receipts."""
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from . import collect, roots


class LabelTests(unittest.TestCase):
    def test_screen_chooses_comparison_separate_worlds_decide(self):
        moves = [{"kind":"board","id":i} for i in (1,2,3)]
        a,b,c = map(roots.action_key,moves)
        ref = dict(partition="train", layout="board",root_id="root",seat=0,phase=1,role="board")
        screen = {a:[0,1,1,1],b:[0,0,0,1],c:[0,0,1,1]}
        verify = {a:[1]*16,b:[0]*16,c:[1]*16}
        h,s = collect.labels(ref,[],[],moves,[a,b,c],screen,verify,alpha=.1,min_gain=.02)
        self.assertEqual([r["take"] for r in h],[True,False])
        self.assertEqual(s[0]["target"],moves[1])
        self.assertEqual(s[0]["rejected"],moves[2])
        verify[b] = [1]*16
        h,s = collect.labels(ref,[],[],moves,[b],screen,verify,alpha=.1,min_gain=.02)
        self.assertFalse(h[0]["take"])
        self.assertFalse(h[0]["reliable"])
        self.assertEqual(s,[])

    def test_confirmed_ppo_preference(self):
        moves = [{"kind":"board","id":i} for i in (2,3)]
        a,b = map(roots.action_key,moves)
        r = dict(partition="dev",layout="l",root_id="r",seat=3,phase=2,role="board")
        screen = {a:[3]*3,b:[0]*3}
        confirm = {a:[3]*12,b:[0]*12}
        h,s = collect.labels(r,[],[],moves,[b],screen,confirm,alpha=.1,min_gain=.02)
        self.assertFalse(h[0]["take"])
        self.assertTrue(h[0]["reliable"])
        self.assertEqual(s[0]["target"],moves[0])
        self.assertEqual(collect.paired_stats(confirm[a],confirm[b],3)["p"],2**-12)
        with self.assertRaises(ValueError):
            collect.paired_stats([4], [0], 2)

    def test_resumed_shard_and_merge(self):
        reg = dict(format=collect.FORMAT, namespace="u", layouts={"train":{"1":"board"}})
        reg["sha256"] = collect._digest(reg)
        data = dict(split="train",layout="board",seat=0,hybrid=[dict(id="g",split="train",layout="board")],standalone=[])
        with tempfile.TemporaryDirectory() as tmp, patch.object(collect, "collect_board", return_value=data.copy()) as cb:
            kw = dict(registry=reg,propose=lambda *x: x,proposer_id="test")
            first = collect.collect_shard(tmp,"train",1,0,**kw)
            self.assertEqual(collect.collect_shard(tmp,"train",1,0,**kw),first)
            self.assertEqual(cb.call_count,1)
            with self.assertRaises(ValueError):
                collect.collect_shard(tmp,"train",1,0,**dict(kw,proposer_id="changed"))
            summary = collect.merge_shards(tmp)
            self.assertEqual(summary["counts"]["hybrid"]["train"],1)
            self.assertTrue((pathlib.Path(tmp) / "standalone" / "dev.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
