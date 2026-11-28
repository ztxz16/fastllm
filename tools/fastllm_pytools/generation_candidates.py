"""候选证据的接口校验；不计算模型分数、不采样、不调度推理。"""

import hashlib
import json
import math

SCHEMA = 'raw_logits_top5_v1'


def request_digest(request):
    """/** 绑定实际生成语义，排除流式、会话编号和候选观察开关。 */"""
    value = {key: request.get(key, default) for key, default in (
        ('token_ids', []), ('max_new_tokens', 32), ('temperature', 0.0),
        ('top_k', 0), ('top_p', 1.0), ('seed', 0), ('eos_token_ids', []))}
    value['temperature'], value['top_p'] = float(value['temperature']), float(value['top_p'])
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def validate_candidates(value, token):
    """/** 检查原生Top5证据形状、顺序和实际选择；不把缺失或非法分数作为容差接受。 */"""
    if not isinstance(value, dict) or value.get('schema') != SCHEMA:
        raise ValueError('missing or unsupported candidate evidence')
    vocab = value.get('vocab_size')
    if type(vocab) is not int or vocab < 5 or type(token) is not int or not 0 <= token < vocab:
        raise ValueError('invalid candidate vocabulary or output token')
    if type(value.get('token_id')) is not int or value['token_id'] != token:
        raise ValueError('candidate evidence belongs to another token')
    items = value.get('top5')
    if not isinstance(items, list) or len(items) != 5:
        raise ValueError('candidate evidence requires exactly five entries')
    result = {}
    previous = None
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('invalid candidate entry')
        index, score = item.get('token_id'), item.get('logprob')
        if (type(index) is not int or not 0 <= index < vocab or index in result or
                type(score) not in (float, int) or not math.isfinite(score) or score > 1e-12):
            raise ValueError('invalid or duplicate candidate token/logprob')
        order = (-score, index)
        if previous is not None and order < previous:
            raise ValueError('candidate order is not descending with stable token ties')
        result[index], previous = score, order
    selected = value.get('selected_logprob')
    if (type(selected) not in (float, int) or not math.isfinite(selected) or selected > 1e-12 or
            math.fsum(math.exp(x) for x in result.values()) > 1 + 1e-10):
        raise ValueError('invalid candidate normalization or selected score')
    if token in result:
        if selected != result[token]:
            raise ValueError('selected candidate score differs from its Top5 entry')
    elif selected > min(result.values()):
        raise ValueError('selected score exceeds Top5 cutoff but token is absent')
    return result


def candidate_step(event):
    """/** 将单Token内部事件包装为带位置和交接身份的公开候选证据。 */"""
    tokens = event.get('token_ids')
    if not isinstance(tokens, list) or len(tokens) != 1:
        raise ValueError('candidate event must contain one generated token')
    value = event.get('candidates')
    validate_candidates(value, tokens[0])
    if type(event.get('index')) is not int or event['index'] < 0:
        raise ValueError('invalid candidate output position')
    for key in ('request', 'transfer'):
        identity = event.get(key)
        if not isinstance(identity, str) or len(identity) != 32 or any(c not in '0123456789abcdef' for c in identity):
            raise ValueError('missing candidate request/transfer identity')
    return dict(value, index=event['index'], request_id=event['request'], transfer_id=event['transfer'])


def validate_trace(output, request):
    """/** 检查同一次HTTP请求的完整逐位置证据；SSE与非流式采用同一身份绑定。 */"""
    if output.get('candidate_error'):
        raise ValueError(output['candidate_error'])
    if output.get('request_digest') != request_digest(request):
        raise ValueError('candidate request parameters/prompt digest mismatch')
    if not isinstance(output.get('model'), str) or not output['model']:
        raise ValueError('candidate model identity missing')
    tokens, steps = output.get('token_ids'), output.get('candidate_steps')
    if not isinstance(tokens, list) or not tokens or any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError('invalid candidate output token IDs')
    if not isinstance(steps, list) or len(steps) != len(tokens):
        raise ValueError('candidate evidence missing or incomplete')
    vocab = None
    for index, (token, step) in enumerate(zip(tokens, steps)):
        if not isinstance(step, dict):
            raise ValueError('invalid candidate trace step')
        candidate_step(dict(token_ids=[token], candidates=step, index=step.get('index'),
                            request=step.get('request_id'), transfer=step.get('transfer_id')))
        if step['index'] != index or step['request_id'] != output.get('id') or step['transfer_id'] != output.get('transfer_id'):
            raise ValueError('candidate position or request/transfer identity mismatch')
        if vocab is not None and vocab != step['vocab_size']:
            raise ValueError('candidate vocabulary changed during generation')
        vocab = step['vocab_size']
    if any(type(token) is not int or not 0 <= token < vocab for token in request.get('token_ids', [])):
        raise ValueError('candidate prompt token outside vocabulary')
    return steps
