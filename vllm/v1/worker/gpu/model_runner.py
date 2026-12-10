"""MRV2 主干：状态更新 -> batch/metadata -> forward -> 独立 sample/pool。

真实 MRV2 将请求打包成连续 token 轴一次执行。为方便单步阅读，这里逐 Work
生成符号子图，保留全 batch 的图 descriptor、query offsets 和 DP 同步入口。
"""
from vllm.v1.request import RunnerResult
from vllm.v1.sample.rejection_sampler import rejection_sample
from vllm.v1.spec_decode.strategies import Speculator
from vllm.model_executor.layers.pooler.seqwise.methods import Pooler
from vllm.v1.worker.gpu.model_state import ModelState
from vllm.v1.worker.gpu.sample.sampler import sampling_distribution
from vllm.v1.kv_cache_interface import build_cache_config
from vllm.v1.worker.gpu.attn_utils import init_attn_backend, prepare_attn
from vllm.v1.worker.gpu.input_batch import InputBatch, RequestStates
import math
import random


class GPUModelRunner:
    # 组装 MRV2 模型执行、采样、输入状态和缓存分组。
    def __init__(self, config, backend, model, parallel, graphs, pcp, lifecycle):
        # self.c：配置
        # self.b：符号后端
        # self.model：模型模块
        # self.p：并行组
        self.c, self.b, self.model, self.p = config, backend, model, parallel
        # self.graphs：图管理器
        # self.pcp：PCP 管理器
        # self.lifecycle：设备生命周期
        self.graphs, self.pcp, self.lifecycle = graphs, pcp, lifecycle
        # self.state：模型状态
        self.state = ModelState(backend)
        # self.speculator：草稿器
        self.speculator = Speculator(config, backend)
        # self.pooler：池化器
        self.pooler = Pooler(backend, config.pool_method)
        # self.execute_model_state：待输出状态
        self.execute_model_state = []
        # self.next_drafts：下轮草稿
        self.next_drafts = {}
        # self.rngs：请求随机器
        self.rngs = {}
        # self.draft_confidence：草稿置信度
        self.draft_confidence = {}
        # self.req_states：持久请求状态
        self.req_states = RequestStates(backend)
        # self.cache_config：缓存布局
        self.cache_config = build_cache_config(config)
        # self.attn_groups：注意力组
        self.attn_groups = init_attn_backend(self.cache_config)
        # self.last_input_batch：最近输入批次
        self.last_input_batch = None
        self.b.emit("MRV2.bind_cache_groups_and_layer_views",
                    pages={g.id: g.page_size_bytes for g in self.cache_config.groups},
                    layer_to_group=self.cache_config.layer_to_group,
                    note="synthetic layout bytes, not measured HBM; buffers are symbolic")

    # 建立 InputBatch 并记录向稳定输入 buffer 的复制。
    def prepare_inputs(self, schedule, descriptor):
        batch = InputBatch.prepare(schedule, descriptor)
        self.last_input_batch = batch
        self.b.emit("MRV2.copy_packed_input_buffers", input_ids=batch.input_ids,
                    positions=batch.positions, query_start_loc=batch.query_start_loc,
                    seq_lens=batch.seq_lens, is_padding=batch.is_padding,
                    logical_tokens=batch.num_tokens, physical_capacity=batch.num_tokens_after_padding)
        return batch

    # 更新持久状态、选择图档位并执行整个逻辑批次。
    def execute_model(self, schedule, intermediates=None, embeddings=None):
        self.execute_model_state = []
        self.req_states.update(schedule)
        count = sum(len(w.token_ids) for w in schedule.work)
        prefill = any(w.is_prefill for w in schedule.work)
        desc = self.graphs.dispatch(count, prefill, len(schedule.work),
                                    [len(w.token_ids) for w in schedule.work])
        if self.c.parallel.dp > 1:
            self.b.emit("DP.sync_graph_mode_and_padding", local=desc,
                        inactive="dummy forward if sharing EP collectives; same collective sequence")
        self.b.emit("MRV2.prepare_packed_batch", count=count,
                    metadata="request_to_slot, query_start_loc, seq_lens, block_tables",
                    descriptor=desc)
        batch = self.prepare_inputs(schedule, desc)

        # 按 Work 展开模型子图并保存采样所需的执行状态。
        def forward_batch():
            # 一次 graph dispatch 包住整个逻辑 batch；逐 Work 展开模型子图方便阅读。
            outputs = {}
            for index, work in enumerate(schedule.work):
                group_meta = prepare_attn(self.b, work, self.cache_config, self.attn_groups,
                                          self.req_states.slots[work.request_id])
                meta = self.state.prepare(work, group_meta)
                self.state.checkpoint(work)
                begin, end = batch.query_start_loc[index:index + 2]
                ids = self.b.emit("input_ids", ids=batch.input_ids[begin:end])
                positions = self.b.emit("positions", values=batch.positions[begin:end])
                ids, meta = self.pcp.partition(ids, meta, work.is_prefill)
                intermediate = (intermediates or {}).get(work.request_id)
                self.lifecycle.before_forward("model")
                hidden = self.model.forward(ids, positions, meta, work.is_prefill,
                    embeddings=(embeddings or {}).get(work.request_id), intermediate=intermediate)
                aux = None
                if isinstance(hidden, tuple):
                    hidden, aux = hidden
                    aux = self.pcp.restore(aux)
                hidden = self.pcp.restore(hidden)
                outputs[work.request_id] = hidden
                taps = self.b.emit("Target.capture_selected_aux_layers", *self.model.aux_taps,
                                   layers="matching draft checkpoint declares tap points")
                self.execute_model_state.append((work, hidden, aux, taps))
            return outputs

        return self.graphs.run(desc, forward_batch)

    # 处理 logits、验证草稿、提交接受状态并准备下一轮候选。
    def sample_tokens(self, grammar=None):
        results = []
        for work, hidden, aux, taps in self.execute_model_state:
            if work.sampling.prompt_logprobs is not None and work.is_prefill:
                logits = self.model.compute_logits(hidden)
                self.b.emit("prompt_logprobs.log_softmax_and_gather_next_prompt_ids", logits,
                            start=work.start, first_token="no preceding context; return None",
                            chunks="carry last logit across chunk boundary; not numerical in this demo")
            if work.is_prefill and not work.final_prompt_chunk:
                self.state.commit(work, 0)
                results.append(RunnerResult(work))
                continue  # 中间 prompt chunk 不产生用户输出
            logits = self.model.compute_logits(hidden)
            if grammar is not None:
                logits = self.b.emit("grammar.mask_logits", logits, grammar,
                                     timing="after prior accepted tokens update FSM")
            params = work.sampling
            self.b.emit("sampler.penalties_temperature_topk_topp", logits,
                        temperature=params.temperature, top_k=params.top_k, top_p=params.top_p,
                        repetition_penalty=params.repetition_penalty)
            # 符号后端没有 logits 数值。固定小词表示例仅用于展示状态流，不是模型预测。
            toy_logits = [math.log(x) for x in (0.1, 0.2, 0.7)]
            distributions = [sampling_distribution(toy_logits, params,
                work.token_history + work.draft[:i]) for i in range(len(work.draft) + 1)]
            rng = self.rngs.setdefault(work.request_id, random.Random(params.seed))
            sampled, accepted = rejection_sample(list(work.draft),
                [[0.1, 0.2, 0.7]] * len(work.draft), distributions,
                greedy=params.temperature == 0, rng=rng)
            self.b.emit("target.verify_drafts_and_sample_bonus", logits,
                        draft=work.draft, accepted=accepted, symbolic_output=sampled)
            self.state.commit(work, accepted)
            results.append(RunnerResult(work, sampled, accepted))
            if self.c.speculative_tokens:
                proposal = self.speculator.propose(aux, taps, sampled[-1],
                                                   list(work.token_history) + sampled)
                self.next_drafts[work.request_id] = proposal.ids
                self.draft_confidence[work.request_id] = proposal.confidence
        self.execute_model_state = []
        return results

    # 完成最终 prompt 的池化输出并提交对应模型状态。
    def pool(self):
        results = []
        for work, hidden, aux, taps in self.execute_model_state:
            self.state.commit(work, 0)
            pooled = self.pooler.forward(hidden, work) if work.final_prompt_chunk else None
            results.append(RunnerResult(work, pooled=pooled))
        self.execute_model_state = []
        return results
