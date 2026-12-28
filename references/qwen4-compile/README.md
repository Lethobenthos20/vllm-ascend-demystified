# Qwen4 编译与图回放：真实源码阅读附件

Status: dated — 2026-12-28。独立专题附件，不改变教学引擎的原固定快照。

[原理、区别与常见问题](../../docs/qwen4-compile-graph.md) 从模型编译入口读到增强图、静态内核以及 Decode 捕获和回放。

本目录收录公开上游的真实源码或明确标记的源码摘录，保留原文件版权及许可声明。**这不是可独立安装的完整 vLLM 环境**：摘录省略了无关定义、导入或依赖，不能拿它替换生产安装。

| 目录 | 来源 | 阅读重点 |
|---|---|---|
| `ascend-main/` | vLLM-Ascend `86f638ed2` | AscendCompiler 后端选择、静态内核选项及预热编译入口、配置与 ACLGraph |
| `pr28749/` | PR 原始候选 `b7ac44b5f` | backbone 编译注册、PLE 自定义算子、CPU fullgraph 回归用例 |
| `pr28749-current/` | PR 后续候选 `4bb79571d` | QSA 请求运行期边界，避免 profiling 元数据固化为清零路径 |
| `vllm/` | verified vLLM `a2bf3a188a584643c9e5ef558afa33badbae3959` | `support_torch_compile` 和图模式枚举 |

文件名带 `_excerpt.py` 的内容是原文件指定行区间的摘录；其余为完整文件。`sources.json` 为每项记录公开仓库、完整提交、原路径、原始行区间、公开链接及 SHA256。原文件 SHA256 与附件 SHA256 分开记录；摘录附带原许可头，因此不能按原文件哈希比较附件。

来源均为公开代码。代码版权仍归原作者及上游贡献者；本仓的整理、说明不改变其许可。这里的来源版本也不构成 PR 的实际设备正确性、性能或精度验证结论。

后续候选的验证基线冻结于 vLLM-Ascend `275cb8061fe63246a08d715643f41101d5c65094`，verified vLLM 为 `15ed2a49b51113cbb94e5f10b1c2ad35ef31a034`。原 `ascend-main/` 和 `vllm/` 附件仍保留其历史版本，不能当作上述新基线的逐字快照。
