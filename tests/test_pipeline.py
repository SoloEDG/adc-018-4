import json
import math
from pathlib import Path
import tempfile
import unittest
from masslab import Reader,evaluate,fixture,save,solve,step

class Pipeline(unittest.TestCase):
    def test_analytic(self):
        p=solve([[0,0],[0,0]],[.25,.75],[.4,.6])["plan"]
        for i,a in enumerate((.25,.75)):
            for j,b in enumerate((.4,.6)):
                self.assertAlmostEqual(p[i][j],a*b,places=10)

    def test_cost_offsets(self):
        row=fixture(7,5)
        from masslab import distances
        c=distances(row)
        p=solve(c,row["a"],row["b"])
        q=solve([[v+3*i-2*j for j,v in enumerate(r)] for i,r in enumerate(c)],row["a"],row["b"])
        for u,v in zip(sum(p["plan"],[]),sum(q["plan"],[])):
            self.assertAlmostEqual(u,v,places=9)

    def test_limit(self):
        result=solve([[0,20],[2,0]],[.2,.8],[.5,.5],epsilon=.1,limit=1)
        self.assertFalse(result["converged"])

    def test_reject(self):
        for a in ([0,1],[-1,2],[math.nan,1],[.3,.3]):
            with self.assertRaises(ValueError):
                solve([[0,1],[1,0]],a,[.5,.5])

    def test_nonfinite_internal_rejected(self):
        with self.assertRaises(ValueError):
            solve([[1e308,1e308],[1e308,1e308]],[.5,.5],[.5,.5],.3)

    def test_gradient(self):
        row=fixture(4,3)
        h=1e-5
        exact=evaluate(row)["gradient"]
        finite=(evaluate(row,h)["value"]-evaluate(row,-h)["value"])/(2*h)
        self.assertAlmostEqual(exact,finite,places=7)

    def test_cut_matrix(self):
        raw=(json.dumps(fixture(2,3),ensure_ascii=False)+"\n").encode()
        for cut in range(len(raw)+1):
            p=Reader()
            self.assertEqual(p.feed(raw[:cut])+p.feed(raw[cut:],True),[fixture(2,3)])

    def test_truncated_and_duplicate(self):
        for raw in (b'{"id":"a","id":"b"}\n',b'{"id":'):
            with self.assertRaises(ValueError):
                Reader().feed(raw,True)

    def test_train_restore(self):
        model=dict(theta=0.,velocity=0.,iteration=0)
        batch=[fixture(4,3,k) for k in (17,18)]
        one=step(model,batch,1)
        self.assertEqual(one,step(model,batch,2))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.json"
            save(one,path)
            self.assertEqual(step(json.loads(path.read_text()),batch),step(one,batch))
        with self.assertRaises(ValueError):
            step(model,[batch[0],batch[0]])

if __name__=="__main__":
    unittest.main()
