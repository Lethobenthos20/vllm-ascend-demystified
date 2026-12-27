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

@pytest.mark.parametrize("with_outer", [False, True])
def test_short_conv_fullgraph_resolves_layer_at_runtime(monkeypatch: pytest.MonkeyPatch, with_outer: bool) -> None:
    # A runtime layer lookup must survive tracing and graph reuse.
    layer = SimpleNamespace(prefix="test.ple")
    context = SimpleNamespace(no_compile_layers={})
    monkeypatch.setattr("vllm.forward_context.get_forward_context", lambda: context)

    def forward(x, residual, outer):
        ple._ascend_ple_short_conv(layer, x, residual, outer)
        return residual.clone()

    lib = torch.library.Library("vllm", "IMPL", "CPU")
    lib.impl("qwen4_exp_ascend_ple_short_conv_", ple._ascend_ple_short_conv_op)
    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    x = torch.ones(1, 4)
    outer = x * 3 if with_outer else None
    for scale in (1, 2):

        def update(inputs, residual, outer_residual, factor=scale):
            residual.add_(inputs, alpha=factor)
            if outer_residual is not None:
                residual.add_(outer_residual)

        context.no_compile_layers[layer.prefix] = SimpleNamespace(_ascend_short_conv_impl=update)
        residual = torch.zeros_like(x)
        expected = x * (scale + (3 if with_outer else 0))
        torch.testing.assert_close(compiled(x, residual, outer), expected)
        torch.testing.assert_close(residual, expected)
