"""Positive legacy/current-schema checks and deliberate-corruption rejection."""

import copy
import unittest
import torch

from clean_baseline.pretrained_verification import verify_pretrained_state


class TinyPretrained(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 3, 1)
        self.bn = torch.nn.BatchNorm2d(3)
        self.fc = torch.nn.Linear(3, 2)


class PretrainedVerificationChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.model = TinyPretrained()
        self.loaded = copy.deepcopy(self.model.state_dict())
        self.legacy = {k:v.clone() for k,v in self.loaded.items() if k != "bn.num_batches_tracked"}

    def reject(self, key, value, message):
        modified = copy.deepcopy(self.loaded); modified[key] = value
        with self.assertRaisesRegex(ValueError, message):
            verify_pretrained_state(self.model,self.legacy,loaded_state=modified)

    def test_legacy_BN_schema_positive(self):
        result = verify_pretrained_state(self.model,self.legacy)
        self.assertEqual(result["additional_BN_counter_keys"],["bn.num_batches_tracked"])
        self.assertEqual(result["exact_original_tensors_verified"],len(self.legacy))

    def test_current_complete_schema_positive(self):
        result = verify_pretrained_state(self.model,self.loaded)
        self.assertEqual(result["additional_BN_counter_count"],0)

    def test_conv_weight_corruption(self):
        self.reject("conv.weight",self.loaded["conv.weight"]+1,"Tensor values differ: conv.weight")

    def test_fc_weight_corruption(self):
        self.reject("fc.weight",self.loaded["fc.weight"]+1,"Tensor values differ: fc.weight")

    def test_running_mean_corruption(self):
        self.reject("bn.running_mean",self.loaded["bn.running_mean"]+1,"Tensor values differ: bn.running_mean")

    def test_running_var_corruption(self):
        self.reject("bn.running_var",self.loaded["bn.running_var"]+1,"Tensor values differ: bn.running_var")

    def test_unknown_key_rejected(self):
        self.reject("unknown.weight",torch.tensor(0.),"Unexpected loaded state keys")

    def test_fake_BN_counter_key_rejected(self):
        self.reject("unknown.num_batches_tracked",torch.tensor(0),"Unexpected loaded state keys")

    def test_missing_original_key_rejected(self):
        modified = copy.deepcopy(self.loaded); del modified["fc.bias"]
        with self.assertRaisesRegex(ValueError,"Missing original checkpoint keys"):
            verify_pretrained_state(self.model,self.legacy,loaded_state=modified)

    def test_counter_nonzero_rejected(self):
        self.reject("bn.num_batches_tracked",torch.tensor(1),"not zero")

    def test_counter_float_dtype_rejected(self):
        self.reject("bn.num_batches_tracked",torch.tensor(0.),"integer dtype")

    def test_counter_nonscalar_rejected(self):
        self.reject("bn.num_batches_tracked",torch.tensor([0]),"scalar shape")

    def test_original_dtype_and_shape_rejected(self):
        self.reject("fc.bias",self.loaded["fc.bias"].double(),"Dtype mismatch")
        self.reject("fc.bias",self.loaded["fc.bias"].reshape(1,-1),"Shape mismatch")
