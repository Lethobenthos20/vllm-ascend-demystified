from ais_bench.benchmark.models import test_type_for_replace
from ais_bench.benchmark.utils.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=test_type_for_replace,
        abbr='test_abbr_for_replace',
        path="model_path_for_replace",
        model="model_name_for_replace",
        request_rate=rr_for_replace,
        retry=2,
        traffic_cfg=dict(burstiness=0),
        host_ip="ip_for_replace",
        host_port=port_for_replace,
        max_out_len=outputlen_for_replace,
        batch_size=concurrency_for_replace,
        generation_kwargs=dict(
            generation_kwargs_for_replace,
            chat_template_kwargs={"enable_thinking":False},
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
