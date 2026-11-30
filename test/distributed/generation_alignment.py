"""生成级HF对齐规则；纯Python检查，不加载模型、不修改推理或路由。"""

import heapq
import math


POLICY_SOURCE = {
    'url': 'https://github.com/vllm-project/vllm/blob/main/tests/models/utils.py',
    'utils_blob_sha': '0bec9ca9bec88f10d61770d821143f3528dbfdfe',
    'test_common_blob_sha': '07585525e9151e815106ea27bc2b4c55cfee0075',
    'scope': 'generated tokens: mutual top-k or cross-side near-tie cutoff; first divergence only',
    'normalization': 'shared Python float64 log_softmax of raw logits; top-k ties use lower token ID',
}


def validate_policy(policy, topk, near_tie_tol):
    """/** 拒绝未知策略、非法K或容差；参数不能随输出是否通过自动调整。 */"""
    if policy not in ('exact', 'topk'):
        raise ValueError('alignment policy must be exact or topk')
    if type(topk) is not int or topk < 1:
        raise ValueError('alignment topk must be a positive integer')
    if not math.isfinite(near_tie_tol) or near_tie_tol < 0:
        raise ValueError('near-tie tolerance must be finite and non-negative')


def validate_request(request):
    """/** 生成对照只接受固定长度、无EOS截断的贪心请求，拒绝混入采样配置。 */"""
    ids = request['token_ids']
    if not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError('invalid prompt token IDs')
    if type(request['max_new_tokens']) is not int or request['max_new_tokens'] < 1:
        raise ValueError('generation length must be a positive integer')
    if (request['temperature'] != 0 or request['top_k'] != 0 or request['top_p'] != 1 or
            request['eos_token_ids'] != []):
        raise ValueError('alignment requires greedy, unfiltered, fixed-length generation with EOS disabled')


def validate_output(report, topk):
    """/**
     * 检查完整自由生成证据，不能靠zip截断、非有限数或教师强制轨迹取得通过。
     * @param report 包含请求、实际生成Token、文本和每步完整词表logits的报告。
     * @param topk 候选数量，必须不大于词表大小。
     * @return 词表大小；长度、形状、贪心选择或执行状态非法时抛出ValueError。
     */"""
    validate_request(report['request'])
    if report.get('status') != 'PASS' or report.get('finish_reason') != 'length':
        raise ValueError('generation did not complete successfully at the requested length')
    if report.get('teacher_forced_tokens') is not None:
        raise ValueError('teacher-forced traces are diagnostics, not independent generation')
    tokens, steps = report['token_ids'], report['steps']
    if len(tokens) != report['request']['max_new_tokens'] or len(steps) != len(tokens):
        raise ValueError('missing generated tokens or logits steps')
    if not isinstance(report['text'], str):
        raise ValueError('decoded text is required for exact comparison')
    vocab = len(steps[0]['logits'])
    if vocab < topk:
        raise ValueError('topk exceeds vocabulary size')
    for index, (token, step) in enumerate(zip(tokens, steps)):
        logits = step['logits']
        if len(logits) != vocab or not all(math.isfinite(value) for value in logits):
            raise ValueError(f'step={index}: invalid logits shape or nonfinite value')
        if type(token) is not int or not 0 <= token < vocab or step['token_id'] != token:
            raise ValueError(f'step={index}: invalid generated token ID')
        if logits[token] != max(logits):
            raise ValueError(f'step={index}: token is not a greedy maximum')
    if any(token >= vocab for token in report['request']['token_ids']):
        raise ValueError('prompt token outside vocabulary')
    return vocab


def top_logprobs(logits, topk):
    """/** 共享稳定log-softmax口径，仅导出Top-K；同分按Token ID升序稳定选择。 */"""
    maximum = max(logits)
    normalizer = math.log(math.fsum(math.exp(value - maximum) for value in logits))
    ids = heapq.nlargest(topk, range(len(logits)), key=lambda token: (logits[token], -token))
    return {token: (logits[token] - maximum) - normalizer for token in ids}


def candidate_check(token, own, other, tolerance):
    """/**
     * 对照vLLM生成候选规则：先查对方集合，再比较本侧分数与对方末位门槛。
     * 这是单侧下限判断，不是同一Token在两边的logprob误差，也不证明实际近同分。
     * @param token 本侧实际输出的Token。
     * @param own 本侧返回集合：Top-K与实际采样Token的归一化logprob映射。
     * @param other 对方返回集合；最低分取整个集合，不重新裁剪为Top-K。
     * @param tolerance 大于零才启用额外门槛；零表示严格互包含。
     * @return 包含通过原因、实际分数及门槛的可审计记录。
     */"""
    cutoff = min(other.values(), default=None)
    present = token in other
    near = (not present and tolerance > 0 and token in own and cutoff is not None
            and own[token] >= cutoff - tolerance)
    return dict(token_id=token, accepted=present or near, in_other_topk=present,
                near_tie_accepted=near, own_logprob=own.get(token),
                other_cutoff_logprob=cutoff,
                relaxed_cutoff_logprob=None if cutoff is None else cutoff - tolerance)


def _pair(actual, expected, topk):
    """/** 校验完整生成证据并定位共同历史，绝不计算两侧Logits的数值误差。 */"""
    actual_vocab = validate_output(actual, topk)
    expected_vocab = validate_output(expected, topk)
    if actual_vocab != expected_vocab or actual['request'] != expected['request']:
        raise ValueError('model vocabulary, prompt IDs or generation configuration differ')
    token_match = actual['token_ids'] == expected['token_ids']
    text_match = actual['text'] == expected['text']
    divergence = next((i + 1 for i, (a, b) in enumerate(zip(actual['token_ids'], expected['token_ids']))
                       if a != b), None)
    compared = divergence or len(actual['token_ids'])
    return dict(exact_match=token_match and text_match, token_match=token_match, text_match=text_match,
                first_divergence_token_1based=divergence, compared_steps=compared,
                uncompared_steps=len(actual['token_ids']) - compared)


def _level(base, name, checks=None):
    """/** 保存已执行等级的PASS或WARNING；未通过单项不决定最终验收状态。 */"""
    passed = base['exact_match'] if name == 'exact' else all(c['accepted'] for c in checks)
    return dict(status='PASS' if passed else 'WARNING',
                reason='' if passed else ('generated token IDs or text differ' if name == 'exact'
                    else 'mutual candidate check did not pass'),
                candidate_checks=checks or [],
                near_tie_accepted_directions=sum(c['near_tie_accepted'] for c in (checks or [])))


def _candidates(actual, expected, base, topk):
    """/** 只在首个Token分歧处计算双侧Top-K，禁止沿已分歧的后续历史比较。 */"""
    position = base['first_divergence_token_1based']
    if position is None:
        return None
    i = position - 1
    return (actual['token_ids'][i], expected['token_ids'][i],
            top_logprobs(actual['steps'][i]['logits'], topk),
            top_logprobs(expected['steps'][i]['logits'], topk))


def _checks(candidates, tolerance):
    """/** 对固定的双侧候选执行指定容差检查，调用方决定是否需要本等级。 */"""
    if candidates is None:
        return []
    left, right, a, b = candidates
    return [dict(direction='ft_to_hf', **candidate_check(left, a, b, tolerance)),
            dict(direction='hf_to_ft', **candidate_check(right, b, a, tolerance))]


def compare_generation(actual, expected, *, policy='topk', topk=5, near_tie_tol=0.1):
    """/**
     * 检查单个生成等级，供诊断或三级判定的调用方使用；不运行numeric。
     * @param actual 实际完整生成及原始Logits证据。
     * @param expected 同输入与配置的完整参考生成。
     * @param policy exact或topk；该接口不代表三级整体接受结论。
     * @param topk 候选数，必须在词表范围内。
     * @param near_tie_tol 候选门槛容差；零仅检查集合互包含。
     * @return 已执行单项的PASS/WARNING与证据；输入或执行证据非法时抛出异常。
     */"""
    validate_policy(policy, topk, near_tie_tol)
    base = _pair(actual, expected, topk)
    checks = None if policy == 'exact' else _checks(_candidates(actual, expected, base, topk), near_tie_tol)
    level = _level(base, policy, checks)
    return dict(base, **level, alignment_policy=policy, topk=topk, near_tie_tol=near_tie_tol,
                candidate_match=None if checks is None else all(c['accepted'] for c in checks),
                failed_elements=0)


def compare_generation_all(actual, expected):
    """/**
     * 按exact、Top-5、Top-5+0.1逐级验收，任一通过即停止，全部未通过才FAIL。
     * 完整证据始终校验；未通过单项记WARNING，未执行项记SKIP，不运行numeric。
     * @param actual 实际完整自由生成报告，不接受教师强制轨迹。
     * @param expected 同输入与配置的完整参考生成报告。
     * @return 整体状态、接受等级、单项告警和首次分歧；证据非法时抛出异常。
     */"""
    base = _pair(actual, expected, 5)
    candidates = None if base['exact_match'] else _candidates(actual, expected, base, 5)
    return _cascade(base, candidates)


def _cascade(base, candidates):
    """/** 对已校验的同历史证据执行原三级规则，不增加numeric或其他接受门槛。 */"""
    names = ('exact', 'top5', 'top5_near_tie')
    levels = {name: dict(status='SKIP', reason='earlier level accepted', candidate_checks=[],
                        near_tie_accepted_directions=0) for name in names}
    levels['exact'] = _level(base, 'exact')
    accepted = 'exact' if base['exact_match'] else None
    if accepted is None:
        levels['top5'] = _level(base, 'top5', _checks(candidates, 0.0))
        if levels['top5']['status'] == 'PASS':
            accepted = 'top5'
        else:
            levels['top5_near_tie'] = _level(base, 'top5_near_tie', _checks(candidates, 0.1))
            if levels['top5_near_tie']['status'] == 'PASS':
                accepted = 'top5_near_tie'
    last = levels[accepted or 'top5_near_tie']
    warnings = [f'{name}: {levels[name]["reason"]}' for name in names if levels[name]['status'] == 'WARNING']
    result = dict(base, status='PASS' if accepted else 'FAIL', alignment_policy='all',
                  policy_version='generation_cascade_20261128', accepted_by=accepted,
                  topk=5, near_tie_tol=0.1, comparisons=levels, warnings=warnings,
                  warning_count=len(warnings), failed_elements=int(accepted is None),
                  reason='' if accepted else 'all three generation comparisons did not pass',
                  candidate_checks=last['candidate_checks'],
                  candidate_match=None if accepted == 'exact' else last['status'] == 'PASS',
                  near_tie_accepted_directions=last['near_tie_accepted_directions'])
    for name, level in levels.items():
        result[name + '_status'] = level['status']
        result[name + '_reason'] = level['reason']
    return result


def _native_top5(step, token, vocabulary):
    """/**
     * 校验原生有界候选证据并按共享公式计算FP64归一化分数。
     * @param step 实际自由生成的一步，含token_id和native_top5_v1证据。
     * @param token 对外实际输出的Token；本入口仅接受贪心生成。
     * @param vocabulary 已固定的模型词表大小；各步必须一致。
     * @return 五个候选ID到logprob的映射；缺失、非法或非贪心证据抛异常。
     */"""
    if type(step.get('token_id')) is not int or step['token_id'] != token:
        raise ValueError('candidate token differs from generated token')
    info = step['top5']
    if (info.get('format') != 'native_top5_v1' or type(info.get('vocab_size')) is not int
            or info['vocab_size'] != vocabulary):
        raise ValueError('candidate format or vocabulary differs')
    maximum, normalizer = info['logits_max'], info['log_sum_exp']
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (maximum, normalizer)):
        raise ValueError('nonfinite candidate normalization')
    if not 0 <= normalizer <= math.log(vocabulary) + 1e-12:
        raise ValueError('invalid candidate normalization')
    candidates = info['candidates']
    if not isinstance(candidates, list) or len(candidates) != 5:
        raise ValueError('missing five candidates')
    ids, values = [], []
    for entry in candidates:
        index, value = entry['token_id'], entry['logit']
        if type(index) is not int or not 0 <= index < vocabulary:
            raise ValueError('invalid candidate token ID')
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('nonfinite candidate score')
        ids.append(index)
        values.append(value)
    if len(set(ids)) != 5 or list(zip(ids, values)) != sorted(zip(ids, values), key=lambda x: (-x[1], x[0])):
        raise ValueError('duplicate or unordered candidates')
    if ids[0] != token or values[0] != maximum:
        raise ValueError('output is not the recorded greedy maximum')
    # 仅检查概率证据结构是否自洽，不比较两侧数值误差。
    if math.fsum(math.exp(v - maximum - normalizer) for v in values) > 1 + 1e-12:
        raise ValueError('candidate probabilities exceed one')
    return {i: (v - maximum) - normalizer for i, v in zip(ids, values)}


def compare_generation_top5(actual, expected):
    """/**
     * 用正式生成过程采集的有界Top5证据执行exact→top5→near-tie。
     *
     * 两侧必须完整自由生成，逐步关联实际输出；仅在首个分歧位置比较候选，
     * 后续不同历史不参与候选判定。先验证全程证据，拒绝教师强制轨迹。
     * @param actual 实际完整输出、原请求、解码文本及每步原生Top5。
     * @param expected 同输入/配置/词表的完整对照证据。
     * @return 与完整logits入口相同的三级结论；证据非法抛异常，不执行numeric。
     */"""
    normalized, vocabularies = [], []
    for report in (actual, expected):
        validate_request(report['request'])
        if report.get('status') != 'PASS' or report.get('finish_reason') != 'length':
            raise ValueError('generation did not complete successfully at the requested length')
        if report.get('teacher_forced_tokens') is not None:
            raise ValueError('teacher-forced traces are diagnostics, not independent generation')
        tokens, steps = report['token_ids'], report['steps']
        if (not isinstance(tokens, list) or not isinstance(steps, list) or
                len(tokens) != report['request']['max_new_tokens'] or len(steps) != len(tokens)):
            raise ValueError('missing generated tokens or candidate steps')
        if not isinstance(report['text'], str):
            raise ValueError('decoded text is required for exact comparison')
        vocabulary = steps[0]['top5']['vocab_size']
        if type(vocabulary) is not int or vocabulary < 5:
            raise ValueError('invalid candidate vocabulary')
        if any(type(t) is not int or not 0 <= t < vocabulary for t in tokens + report['request']['token_ids']):
            raise ValueError('invalid generated or prompt token ID')
        normalized.append([_native_top5(step, token, vocabulary) for step, token in zip(steps, tokens)])
        vocabularies.append(vocabulary)
    if vocabularies[0] != vocabularies[1] or actual['request'] != expected['request']:
        raise ValueError('model vocabulary, prompt IDs or generation configuration differ')
    token_match = actual['token_ids'] == expected['token_ids']
    text_match = actual['text'] == expected['text']
    first = next((i + 1 for i, (a, b) in enumerate(zip(actual['token_ids'], expected['token_ids'])) if a != b), None)
    compared = first or len(actual['token_ids'])
    base = dict(exact_match=token_match and text_match, token_match=token_match, text_match=text_match,
                first_divergence_token_1based=first, compared_steps=compared,
                uncompared_steps=len(actual['token_ids']) - compared)
    candidates = None if first is None else (actual['token_ids'][first-1], expected['token_ids'][first-1],
                                            normalized[0][first-1], normalized[1][first-1])
    result = _cascade(base, candidates)
    result.update(candidate_evidence_format='native_top5_v1',
                  normalization='FP64 log-softmax; native compensated sum over complete vocabulary')
    return result


def _native_sampled_logprobs(step, token, vocabulary):
    """/**
     * 校验Top5和实际采样Token，并构造与vLLM返回字典相同的去重集合。
     * @param step 正式自由生成的一步；sampled_token必须来自该步完整词表。
     * @param token HTTP实际输出的Token ID，允许不在Top5中。
     * @param vocabulary 当前模型词表大小。
     * @return Top5并上实际Token的logprob映射；分数缺失或非法直接失败。
     */"""
    if type(step.get('token_id')) is not int or step['token_id'] != token:
        raise ValueError('candidate token differs from generated token')
    info = step['top5']
    candidates = info.get('candidates')
    if not isinstance(candidates, list) or len(candidates) != 5:
        raise ValueError('missing five candidates')
    # 复用严格Top5排序、有限值、归一化与质量检查，不把采样Token伪装成Top1。
    first = candidates[0]['token_id']
    scores = _native_top5(dict(token_id=first, top5=info), first, vocabulary)
    selected = info.get('sampled_token')
    if (not isinstance(selected, dict) or type(selected.get('token_id')) is not int
            or selected['token_id'] != token):
        raise ValueError('missing or mismatched sampled token evidence')
    value = selected.get('logit')
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('nonfinite sampled token score')
    if token in scores:
        if value != next(c['logit'] for c in candidates if c['token_id'] == token):
            raise ValueError('sampled token score conflicts with Top5')
    else:
        last = candidates[-1]
        if value > last['logit'] or (value == last['logit'] and token < last['token_id']):
            raise ValueError('sampled token contradicts Top5 ordering')
    scores[token] = (value - info['logits_max']) - info['log_sum_exp']
    if math.fsum(math.exp(v) for v in scores.values()) > 1 + 1e-12:
        raise ValueError('returned candidate probabilities exceed one')
    return scores


def compare_generation_sampled_top5(actual, expected):
    """/**
     * 以vLLM的Top5加实际采样Token集合执行双向比较，保留项目三级接受。
     *
     * strict使用返回集合互包含；near-tie使用对方完整集合最低logprob减0.1。
     * 只比较首个分歧的共同历史，不执行numeric，不接受缺失采样分数的旧记录。
     * @param actual 实际完整输出、请求、解码文本和逐步原生候选证据。
     * @param expected 同配置独立自由生成的对照，不能提供教师强制轨迹。
     * @return 逐级结论及实际候选字典；非法证据抛ValueError，不能直接判通过。
     */"""
    normalized, vocabularies = [], []
    for report in (actual, expected):
        body = report['request']
        temperature, top_p, top_k, seed = (body[k] for k in ('temperature', 'top_p', 'top_k', 'seed'))
        if (type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0
                or type(top_p) not in (int, float) or not math.isfinite(top_p) or not 0 < top_p <= 1
                or type(top_k) is not int or not 0 <= top_k <= 4294967295
                or type(seed) is not int or not 0 <= seed <= 4294967295
                or body['eos_token_ids'] != [] or type(body['max_new_tokens']) is not int
                or body['max_new_tokens'] < 1):
            raise ValueError('invalid fixed-length sampling request')
        if report.get('status') != 'PASS' or report.get('finish_reason') != 'length':
            raise ValueError('generation did not complete at the requested length')
        if report.get('teacher_forced_tokens') is not None:
            raise ValueError('teacher-forced traces are not independent generation')
        tokens, steps, prompt = report['token_ids'], report['steps'], body['token_ids']
        if (not isinstance(tokens, list) or not isinstance(steps, list)
                or not isinstance(prompt, list) or not prompt
                or len(tokens) != body['max_new_tokens'] or len(steps) != len(tokens)
                or not isinstance(report['text'], str)):
            raise ValueError('missing output, decoded text or candidate steps')
        vocabulary = steps[0]['top5']['vocab_size']
        if type(vocabulary) is not int or vocabulary < 5:
            raise ValueError('invalid candidate vocabulary')
        if any(type(t) is not int or not 0 <= t < vocabulary for t in tokens + prompt):
            raise ValueError('token outside vocabulary')
        scores = [_native_sampled_logprobs(s, t, vocabulary) for s, t in zip(steps, tokens)]
        if temperature == 0 and any(t != s['top5']['candidates'][0]['token_id']
                                    for s, t in zip(steps, tokens)):
            raise ValueError('greedy output is not Top1')
        normalized.append(scores)
        vocabularies.append(vocabulary)
    if vocabularies[0] != vocabularies[1] or actual['request'] != expected['request']:
        raise ValueError('vocabulary or request configuration differ')
    left, right = actual['token_ids'], expected['token_ids']
    first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
    base = dict(exact_match=left == right and actual['text'] == expected['text'],
                token_match=left == right, text_match=actual['text'] == expected['text'],
                first_divergence_token_1based=None if first is None else first + 1,
                compared_steps=len(left) if first is None else first + 1,
                uncompared_steps=0 if first is None else len(left) - first - 1)
    pair = None if first is None else (left[first], right[first], normalized[0][first], normalized[1][first])
    result = _cascade(base, pair)
    result.update(policy_version='generation_cascade_vllm_sampled_20261130',
                  policy_source=dict(POLICY_SOURCE,
                      utils_blob_sha='fd9889d1d88ffef5442e96e662f56f5d1ef78869',
                      scope='returned Top5 union sampled token; mutual membership or near-tie; first divergence'),
                  candidate_scope='first divergence; Top5 union sampled token; minimum over complete returned set',
                  candidate_evidence_format='native_top5_v1+sampled_token',
                  normalization='raw log-softmax over complete vocabulary',
                  returned_logprobs=None if first is None else dict(actual=pair[2], reference=pair[3]))
    return result


def compare_token_ids(actual, expected, count):
    """/**
     * 检查仅包含Token ID的正式入口输出；exact未通过且缺少候选证据时不得猜测接受。
     * @param actual 实际输出Token ID列表。
     * @param expected 同输入及生成配置的参考Token ID列表。
     * @param count 约定输出数量；长度或ID非法属于功能故障。
     * @return 三级规则证据；exact通过即PASS，否则因候选证据缺失而FAIL并保留exact WARNING。
     */"""
    if type(count) is not int or count < 1:
        raise ValueError('invalid expected output length')
    for ids in (actual, expected):
        if not isinstance(ids, list) or len(ids) != count or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError('invalid token IDs or output length')
    same = actual == expected
    first = next((i + 1 for i, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
    return dict(status='PASS' if same else 'FAIL', policy_version='generation_cascade_20261128',
                accepted_by='exact' if same else None, exact_status='PASS' if same else 'WARNING',
                top5_status='SKIP' if same else 'NOT_RUN',
                top5_near_tie_status='SKIP' if same else 'NOT_RUN',
                first_divergence_token_1based=first,
                warnings=[] if same else ['exact: generated token IDs differ'],
                reason='' if same else 'candidate evidence missing; cannot complete generation cascade')
