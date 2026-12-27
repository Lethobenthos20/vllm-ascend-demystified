# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

def _ascend_ple_short_conv_op(
    inputs: torch.Tensor, residual: torch.Tensor, outer_residual: torch.Tensor | None, layer_name: str
) -> None:
    """Keep NPU format options and per-request convolution state outside Dynamo."""
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    layer._ascend_short_conv_impl(inputs, residual, outer_residual)


def _ascend_ple_short_conv_fake(
    inputs: torch.Tensor, residual: torch.Tensor, outer_residual: torch.Tensor | None, layer_name: str
) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4_exp_ascend_ple_short_conv_",
    op_func=_ascend_ple_short_conv_op,
    fake_impl=_ascend_ple_short_conv_fake,
    mutates_args=["residual"],
    dispatch_key="PrivateUse1",
)


def _ascend_ple_short_conv(
    self: Any, inputs: torch.Tensor, residual: torch.Tensor, outer_residual: torch.Tensor | None
) -> None:
    if torch.compiler.is_compiling():
        torch.ops.vllm.qwen4_exp_ascend_ple_short_conv_(inputs, residual, outer_residual, self.prefix)
    else:
        self._ascend_short_conv_impl(inputs, residual, outer_residual)


def patch_upstream_ple_short_conv() -> None:
    """Install Ascend PLE runtime adaptations on the upstream classes."""
    from vllm.models.qwen4_exp.amd import ple_layer as upstream_ple_layer
    from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer

    from vllm_ascend.models.qwen4_exp.ple_quant import patch_modelslim_ple

    # The AMD PLE class binds this function at module import time.  Replace
    # only that model-local binding; other platforms keep the upstream kernel.
    upstream_ple_layer.ple_conv = _ple_conv_ascend

    original_attr = "_ascend_original_short_conv"
    if not hasattr(Qwen4ExpPLELayer, original_attr):
        original = Qwen4ExpPLELayer._short_conv
        setattr(Qwen4ExpPLELayer, original_attr, original)
        Qwen4ExpPLELayer._ascend_short_conv_impl = _wrap_ple_short_conv(original)
        Qwen4ExpPLELayer._short_conv = _ascend_ple_short_conv

    patch_modelslim_ple()

    _patch_legacy_prefill(Qwen4ExpPLELayer)
