import copy
import tempfile
import unittest
import numpy as np
import torch
from rl_research.bc_dagger_stage1.core import *
from rl_research.bc_dagger_stage1.fit import Trainer, recovery_check, fit_smoke, prepare, load_model, atomic_save

class CoreTests(unittest.TestCase):
    def test_schema_and_masks(self):
        g=Game([Player(c) for c in COLORS],seed=4)
        for c in COLORS:
            self.assertEqual(encode(g,c).shape,(884,))
            for i in range(332): self.assertEqual(action_id(decode(i,c),c),i)
        self.assertEqual(sum(p.numel() for p in Model().parameters()),886605)
        with self.assertRaises(ValueError): validate_contract(dict(CONTRACT,schema='old'))
        for i,a in legal_actions(g).items(): self.assertEqual(decode(i,g.state.current_color()),a)

    def test_information(self):
        g=Game([Player(c) for c in COLORS],seed=4);c=COLORS[0];opp=COLORS[1];key=player_key(g.state,opp)
        x=encode(g,c);g.state.player_state[key+'_BRICK_IN_HAND']+=3
        y=encode(g,c);self.assertAlmostEqual(float(y[-5]-x[-5]),3/19,places=6)
        g.state.player_state[key+'_KNIGHT_IN_HAND']+=1
        y=encode(g,c)
        g.state.player_state[key+'_KNIGHT_IN_HAND']-=1;g.state.player_state[key+'_VICTORY_POINT_IN_HAND']+=1
        g.state.development_listdeck.reverse()
        self.assertTrue(np.array_equal(y,encode(g,c)))

    def test_fixed_layout(self):
        g=Game([Player(c) for c in COLORS],seed=3);m=g.state.board.map
        board=dict(generation_seed=3,sha256=fingerprint(m),layout=description(m))
        a=make_game(board,41);b=make_game(board,42)
        self.assertEqual(fingerprint(a.state.board.map),fingerprint(b.state.board.map))
        self.assertTrue(a.state.is_initial_build_phase and b.state.is_initial_build_phase)
        self.assertNotEqual(a.random.getstate(),b.random.getstate())
        ra=random.Random();ra.setstate(a.random.getstate());rb=random.Random();rb.setstate(b.random.getstate())
        self.assertNotEqual([ra.randint(1,6) for _ in range(16)],[rb.randint(1,6) for _ in range(16)])
        observation=encode(a,a.state.current_color()).copy();a.seed=999;a.random.seed(999)
        self.assertTrue(np.array_equal(observation,encode(a,a.state.current_color())))
        self.assertEqual(stable_seed(4,'a',2),stable_seed(4,'a',2))
        self.assertNotEqual(stable_seed(4,'a',2),stable_seed(4,'b',2))

    def rows(self):
        g=Game([Player(c) for c in COLORS],seed=9);x=encode(g,COLORS[0]).tolist();mask=[False]*332;mask[0]=mask[1]=True;target=[0.]*332;target[0]=1.
        return [dict(event_id=str(i),episode_id='e'+str(i//2),x=x,mask=mask,target=target,best=[0],teacher_complete=True,phase='setup',terminal=True,value_views=[dict(x=x,z=1,color='RED'),dict(x=encode(g,COLORS[1]).tolist(),z=0,color='BLUE')]) for i in range(4)]

    def test_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            result=recovery_check(self.rows(),d)
            self.assertTrue(result['cpu_exact'] and result['export_parity'])

    def test_fit(self):
        with tempfile.TemporaryDirectory() as d:
            result=fit_smoke(self.rows(),d,updates=12,batch_size=4)
            self.assertLess(result['final']['excess_ce'],result['initial']['excess_ce']*.5)
            self.assertEqual(result['value_views'],8)

    def test_targets_and_dedup(self):
        rows=self.rows();self.assertEqual(len(prepare(rows+rows)[0]),len(rows))
        wrong=copy.deepcopy(rows);wrong[0]['target'][2]=1
        with self.assertRaises(ValueError): prepare(wrong)
        wrong=copy.deepcopy(rows);wrong[0]['terminal']=False
        with self.assertRaises(ValueError): prepare(wrong)
        rows[0]['value_views'][0]['z']=None
        self.assertEqual(len(prepare(rows)[2]),7)


    def test_historical_879_parity_without_controller_imports(self):
        # Compile only audited pure feature declarations/functions. No historical
        # imports, model initialization, controllers, or runtime hooks execute.
        import ast
        from pathlib import Path
        research=Path(__file__).resolve().parents[2]
        namespace=dict(np=np,FEATURES=FEATURES,ActionPrompt=ActionPrompt,
                       DEVELOPMENT_CARDS=DEVELOPMENT_CARDS,RESOURCES=RESOURCES,
                       create_sample=create_sample,player_key=player_key)
        source=ast.parse((research/'scaling/sc_models.py').read_text())
        names={'TAIL','FEATURE_NAMES','DIV'}
        nodes=[n for n in source.body if
               isinstance(n,ast.FunctionDef) and n.name=='divisor' or
               isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'audited_feature_declarations','exec'),namespace)
        self.assertEqual(namespace['FEATURE_NAMES'],FEATURE_NAMES)
        self.assertTrue(np.array_equal(namespace['DIV'],DIV))
        source=ast.parse((research/'throughput_study/encoder.py').read_text())
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='direct_compact')
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'audited_direct_compact','exec'),namespace)
        for seed in (0,17):
            g=Game([Player(c) for c in COLORS],seed=seed)
            for c in COLORS: self.assertTrue(np.array_equal(encode(g,c)[:879],namespace['direct_compact'](g,c)))

    def test_export_near_ties_and_historical_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            from pathlib import Path
            path=Path(d)/'near_tie.pt';m=Model()
            with torch.no_grad():
                for p in m.parameters(): p.zero_()
                m.policy.bias[1]=1e-7
                m.policy.bias[2]=100 # deliberately illegal
                m.value.bias[0]=.3
            atomic_save(dict(contract=CONTRACT,model=m.state_dict()),path)
            loaded=load_model(path);x=torch.zeros(2,884);mask=torch.zeros(2,332,dtype=torch.bool);mask[:,:2]=True
            with torch.no_grad():
                q,v=m(x);q2,v2=loaded(x)
                p=q.masked_fill(~mask,-1e9).softmax(-1);p2=q2.masked_fill(~mask,-1e9).softmax(-1)
            self.assertTrue(torch.equal(p,p2));self.assertTrue(torch.equal(v.sigmoid(),v2.sigmoid()))
            self.assertTrue(torch.equal(p.argmax(-1),torch.ones(2,dtype=torch.long)))
            self.assertEqual(float(p[:,2:].sum()),0.)
            self.assertLess(float(q[0,1]-q[0,0]),1e-6)
            t=Trainer(self.rows());bad=t.state();bad['contract']=dict(CONTRACT,schema='historical-879')
            atomic_save(bad,path)
            with self.assertRaises(ValueError): load_model(path)
            with self.assertRaises(ValueError): t.restore(path)

    def test_fit_excludes_development_episodes(self):
        rows=self.rows();rows[0]['split']='development'
        with tempfile.TemporaryDirectory() as d:
            metrics=fit_smoke(rows,d,updates=0,batch_size=2)
            self.assertEqual(metrics['excluded_nontrain_rows'],1)
            self.assertEqual(metrics['policy_rows'],3)


    def test_compact_fitting_and_hashes(self):
        raw=self.rows();packed=copy.deepcopy(raw)
        for row in packed: compact_row(row)
        a=Trainer(raw,seed=17);b=Trainer(packed,seed=17)
        self.assertEqual(a.dataset_hash,b.dataset_hash)
        self.assertTrue(isinstance(a.rows[0]['x'],np.ndarray))
        self.assertEqual(a.rows[0]['x'].dtype,np.float32)
        self.assertEqual(a.rows[0]['mask'].dtype,np.bool_)
        self.assertEqual(a.evaluate(),b.evaluate())
        ma=a.step(4);mb=b.step(4);self.assertEqual(ma,mb)
        self.assertTrue(all(torch.equal(p,b.model.state_dict()[k]) for k,p in a.model.state_dict().items()))
        with tempfile.TemporaryDirectory() as d:
            from pathlib import Path
            path=Path(d)/'compact.pt';atomic_save(a.state(),path)
            # Restoring with original JSON-shaped rows canonicalizes identically.
            restored=Trainer(self.rows(),seed=23).restore(path)
            self.assertEqual(a.step(4),restored.step(4))
        obj={'a':np.array([1,2],np.int64),'b':np.float32(.5)}
        self.assertEqual(digest(obj),digest({'a':[1,2],'b':.5}))

if __name__=='__main__': unittest.main()
