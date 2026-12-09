"""CPU state regressions including a fresh, real python -m invocation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from clean_baseline.run_context import IntegrationContext
from clean_baseline.integration_recovery import check_knn

ROOT = Path(__file__).resolve().parents[1]


def example(context):
    features = np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
    reference = np.array([1,3],dtype=np.int64)
    local = np.array([[0,1],[0,1],[0,1],[1,0]],dtype=np.int64)
    context.record_fit(features[reference])
    context.record_query(features,np.zeros((4,2)),local)
    permission = np.array([False,True,False,True])
    return reference,reference[local],permission


def module_probe(runner, context):
    # The loader's real instrumentation and the real integration consumer.
    features = np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,0.]])
    reference = np.array([1,3],dtype=np.int64)
    neighbors = runner.audited_neighbors(context,n_neighbors=2,metric="cosine")
    neighbors.fit(features[reference])
    _,local = neighbors.kneighbors(features)
    result = check_knn(context,reference,reference[local],np.array([False,True,False,True]),k=2)
    assert neighbors.context is context
    assert context.sources["loader_context_run_id"] == context.sources["integration_context_run_id"]
    # Deliberately import the other spelling too: its functions consume the
    # passed context correctly without any shared mutable runner globals.
    from clean_baseline import stagea_seed0 as canonical
    second = canonical.audited_neighbors(IntegrationContext(context.output),n_neighbors=2,metric="cosine")
    second.fit(features[reference]); second.kneighbors(features)
    assert second.context is not context and second.context.run_id != context.run_id
    assert second.context.state == {} and second.context.events["forward_calls"] == 0
    return dict(status="CONTEXT_MODULE_PASS",actual_module=runner.__name__,
                duplicate_module_exercised=canonical is not runner,
                loader_context_identity=id(neighbors.context),integration_context_identity=id(context),
                run_state_isolated=True,optimizer_steps=context.state.get("optimizer_steps",0),
                knn=result,local_indices=local.tolist(),global_indices=reference[local].tolist())


class RunnerStateChecks(unittest.TestCase):
    def context(self):
        return IntegrationContext(ROOT/"clean_baseline/runs/stagea_seed0_numeric_repair")

    def reject(self, mutate):
        context = self.context(); ref,mapped,permission = example(context)
        mutate(context,ref,mapped,permission)
        with self.assertRaises(ValueError):
            check_knn(context,ref,mapped,permission,k=2)

    def test_real_module_entry(self):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH",None)
        command = [sys.executable,"-m","clean_baseline.stagea_seed0","--context-regression-only"]
        child = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
        output = self.context().output/"checks/context_module_entry.json"
        output.write_text(json.dumps(dict(command=command,returncode=child.returncode,
                                         stdout=child.stdout,stderr=child.stderr),indent=2)+"\n")
        self.assertEqual(child.returncode,0,child.stderr)
        receipt = json.loads(child.stdout)
        self.assertEqual(receipt["actual_module"],"__main__")
        self.assertTrue(receipt["duplicate_module_exercised"])
        self.assertEqual(receipt["loader_context_identity"],receipt["integration_context_identity"])

    def test_hand_mapping(self):
        context = self.context(); ref,mapped,permission = example(context)
        self.assertEqual(mapped.tolist(),[[1,3],[1,3],[1,3],[3,1]])
        self.assertTrue(check_knn(context,ref,mapped,permission,k=2)["references_only_L"])

    def test_missing_query(self):
        self.reject(lambda c,r,m,p:c.knn.pop("local_indices"))

    def test_missing_fit(self):
        self.reject(lambda c,r,m,p:c.knn.pop("reference_features"))

    def test_wrong_query_length(self):
        self.reject(lambda c,r,m,p:c.knn.__setitem__("local_indices",c.knn["local_indices"][:-1]))

    def test_out_of_range_local(self):
        self.reject(lambda c,r,m,p:c.knn["local_indices"].__setitem__((0,0),2))

    def test_negative_local(self):
        self.reject(lambda c,r,m,p:c.knn["local_indices"].__setitem__((0,0),-1))

    def test_illegal_reference(self):
        self.reject(lambda c,r,m,p:r.__setitem__(0,0))

    def test_incorrect_global(self):
        self.reject(lambda c,r,m,p:m.__setitem__((0,0),3))

    def test_feature_integrity(self):
        self.reject(lambda c,r,m,p:c.knn["features"].__setitem__((0,0),123.))

    def test_integer_index_required(self):
        self.reject(lambda c,r,m,p:c.knn.__setitem__("local_indices",c.knn["local_indices"].astype(float)))

    def test_run_isolation(self):
        first,second = self.context(),self.context()
        example(first)
        first.state["optimizer_steps"] = 7; first.trace["torch_loads"].append("example")
        first.events["backward_calls"] = 3; first.encoder["example"] = 1
        self.assertEqual(second.knn,{})
        self.assertEqual(second.sources,{})
        self.assertEqual(second.state,{})
        self.assertEqual(second.trace["torch_loads"],[])
        self.assertEqual(second.events["backward_calls"],0)
        self.assertEqual(second.encoder,{})
        self.assertNotEqual(first.run_id,second.run_id)
