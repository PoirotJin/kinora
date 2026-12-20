"""Versioned generation recipes. Old outboxes and queued specs keep their backend."""
import math
import json
import hashlib
import os
from pathlib import Path

HY_MODEL = 'HY-Motion-1.0'
KIMODO_MODEL = 'Kimodo-SOMA-RP-v1.2'
KIMODO_ADAPTER = 'soma77-smplh52-tpose-fk-v1'
KIMODO_MAX_SECONDS = 120
KORA2_MODEL = 'Kora-2-Bronze-v2-Preview'
KORA2_ADAPTER = 'kora2-human52-native-v1'
KORA2_MAX_SECONDS = 120
KORA2_RECIPE = {
    'model': KORA2_MODEL,
    'cfg_scale': 4.0,
    'post_smooth': 'savgol-7-3',
    'adapter_version': KORA2_ADAPTER,
}
_KORA2_LEGACY_RECIPE = {
    'model': KORA2_MODEL,
    'cfg_scale': 5.0,
    'adapter_version': KORA2_ADAPTER,
}
_KORA2_RECIPES = (KORA2_RECIPE, _KORA2_LEGACY_RECIPE)
SUPPORTED_MODELS = (HY_MODEL, KIMODO_MODEL, KORA2_MODEL)
REPRESENTATION = 'human_smplh_y_up_v1'
EDIT_VALIDATION_FILES = ('g2h/kimodo_edit.py', 'g2h/kimodo_bridge.py', 'g2h/kimodo_gait.py', 'scripts/collection_kimodo.py')


def recipe_for_model(model=None):
    model = os.environ.get('MOTIONFARM_GENERATOR_MODEL', HY_MODEL) if model is None else model
    if model == HY_MODEL:
        return {'model': model, 'cfg_scale': 5.0}
    if model == KIMODO_MODEL:
        return {'model': model, 'cfg_scale': 2.0, 'constraint_cfg_scale': 2.0,
                'diffusion_steps': 100, 'post_processing': True,
                'adapter_version': KIMODO_ADAPTER}
    if model == KORA2_MODEL:
        return dict(KORA2_RECIPE)
    raise ValueError('Unsupported generation model: ' + str(model))


def current_recipe():
    return recipe_for_model()


def manifest_recipe(data):
    # A pre-switch immutable outbox MUST NOT acquire today's model on replay.
    recipe = data.get('generation', {'model': HY_MODEL, 'cfg_scale': 5.0})
    if not isinstance(recipe, dict):
        raise ValueError('Invalid generation recipe')
    model = recipe.get('model')
    if model not in SUPPORTED_MODELS:
        raise ValueError('Unsupported generation model')
    if model == HY_MODEL:
        if set(recipe) != {'model', 'cfg_scale'} or recipe['cfg_scale'] != 5.0:
            raise ValueError('Invalid legacy generation recipe')
    elif model == KIMODO_MODEL:
        if recipe != {'model': KIMODO_MODEL, 'cfg_scale': 2.0, 'constraint_cfg_scale': 2.0,
                      'diffusion_steps': 100, 'post_processing': True,
                      'adapter_version': KIMODO_ADAPTER}:
            raise ValueError('Unsupported Kimodo generation recipe version')
    elif recipe not in _KORA2_RECIPES:
        raise ValueError('Unsupported Kora 2 generation recipe version')
    return dict(recipe)


def validate_spec(spec):
    model = spec.get('model')
    if model not in SUPPORTED_MODELS:
        raise ValueError('Unsupported generation model')
    duration = spec.get('duration_s')
    limit = KIMODO_MAX_SECONDS if model == KIMODO_MODEL else KORA2_MAX_SECONDS if model == KORA2_MODEL else 12
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 1 <= duration <= limit:
        raise ValueError('Generation duration must be 1..%d seconds for %s' % (limit, model))
    if not isinstance(spec.get('text'), str) or not 0 < len(spec['text']) <= 4000:
        raise ValueError('Invalid generation text')
    for key in ('seed', 'inference_seed'):
        value = spec.get(key, spec.get('seed'))
        if type(value) is not int or not 0 <= value < 2**32:
            raise ValueError('Invalid generation seed')
    cfg = spec.get('cfg_scale')
    if type(cfg) not in (int, float) or not math.isfinite(cfg) or not 1 <= cfg <= 20:
        raise ValueError('Invalid guidance scale')
    if model == KIMODO_MODEL:
        expected = {k: v for k, v in manifest_recipe({'generation': {
            'model': KIMODO_MODEL, 'cfg_scale': 2.0, 'constraint_cfg_scale': 2.0,
            'diffusion_steps': 100, 'post_processing': True,
            'adapter_version': KIMODO_ADAPTER}}).items() if k != 'cfg_scale'}
        if any(spec.get(k) != v for k, v in expected.items()):
            raise ValueError('Incomplete or changed Kimodo recipe')
    elif model == KORA2_MODEL:
        matched = any(
            all(spec.get(k) == v for k, v in rec.items() if k != 'cfg_scale')
            for rec in _KORA2_RECIPES
        )
        if not matched:
            raise ValueError('Incomplete or changed Kora 2 recipe')
    if 'segments' in spec:
        # Planned per-segment prompts are a Kimodo multiprompt feature only.
        if model != KIMODO_MODEL:
            raise ValueError('Segmented prompts require Kimodo')
        from g2h.kimodo_long import check_segments
        check_segments(spec['segments'], round(duration * 30))
    if 'scene' in spec:
        from .human_interaction import check
        if model not in (KIMODO_MODEL, KORA2_MODEL) or 'scene_pipeline' in spec:
            raise ValueError('人体交互场景需要 Kimodo 或 Kora 2 Human52 生成链路')
        check(spec['scene'], round(duration * 30))
    if spec.get('representation', REPRESENTATION) != REPRESENTATION:
        raise ValueError('Unsupported output representation')
    return model


def kimodo_paths(root):
    root = Path(root)
    base = root / 'ckpts/kimodo'
    return {'source': root / '.vendor/kimodo', 'python': root / '.kimodo-venv/bin/python',
            'checkpoint': base / 'models' / KIMODO_MODEL,
            'text': base / 'text_encoders',
            'llama': Path(os.environ.get('MOTIONFARM_LLAMA3_PATH', str(
                base / 'text_encoders/meta-llama/Meta-Llama-3-8B-Instruct')))}


def kora2_paths(root):
    root = Path(root)
    base = root / 'ckpts/kora2'
    kora2_py = root / '.kora2-venv/bin/python'
    python = kora2_py if kora2_py.is_file() else (root / '.kimodo-venv/bin/python')
    return {
        'runtime': Path(os.environ.get('MOTIONFARM_KORA2_RUNTIME_PATH', str(root / '.vendor/kora2_runtime'))),
        'python': python,
        'checkpoint': base / KORA2_MODEL / 'model.pt',
        'qwen3': Path(os.environ.get('MOTIONFARM_KORA2_QWEN3_PATH', str(
            base / 'text_encoders/Qwen3-Embedding-4B'))),
        'ready': base / 'ready.json',
    }


def inference_python(root, model):
    if model == KIMODO_MODEL:
        return str(kimodo_paths(root)['python'])
    if model == KORA2_MODEL:
        py = kora2_paths(root)['python']
        return str(py) if py.is_file() else None
    return None


def kora2_readiness(root):
    """A successful offline smoke run admits the exact installed Kora 2 asset files."""
    from .inference_gateway import gateway_enabled, model_readiness
    if gateway_enabled():
        return model_readiness(KORA2_MODEL)
    paths = kora2_paths(root)
    try:
        receipt = json.loads(paths['ready'].read_text())
        if receipt.get('model') != KORA2_MODEL or receipt.get('smoke_test_passed') is not True:
            raise ValueError('Kora 2 Preview 尚未完成生成验证')
        required = [
            paths['checkpoint'],
            paths['qwen3'] / 'config.json',
            paths['qwen3'] / 'tokenizer.json',
            paths['qwen3'] / 'tokenizer_config.json',
            paths['qwen3'] / 'model.safetensors.index.json',
            paths['qwen3'] / 'model-00001-of-00002.safetensors',
            paths['qwen3'] / 'model-00002-of-00002.safetensors',
        ]
        for path in required:
            stat = path.stat()
            if receipt['files'].get(str(path.resolve())) != [stat.st_size, stat.st_mtime_ns]:
                raise ValueError('Kora 2 asset changed or is incomplete: ' + path.name)
        if not paths['python'].is_file():
            raise ValueError('Kora 2 Python runtime is missing')
        return {'available': True, 'reason': '', 'model': KORA2_MODEL}
    except (OSError, ValueError, KeyError, TypeError):
        return {'available': False, 'reason': 'Kora 2 Preview 模型尚未完成安装与生成验证', 'model': KORA2_MODEL}


def available_generation_models(root):
    """Return user-selectable generation models for clients (/api/topics and /api/harness/capabilities)."""
    default_model = current_recipe()['model']
    kimodo = kimodo_readiness(root)
    kora2 = kora2_readiness(root)
    models = [
        {
            'id': KIMODO_MODEL,
            'label': 'Kimodo',
            'description': '稳定主力模型（英文/改写 + 场景交互）',
            'default': default_model == KIMODO_MODEL,
            'available': bool(kimodo.get('available')),
            'reason': kimodo.get('reason', ''),
            'duration_max_seconds': KIMODO_MAX_SECONDS,
            'supports_scene': True,
            'supports_native_bilingual': False,
            'default_prompt_mode': 'translate',
            'preview': False,
        },
        {
            'id': KORA2_MODEL,
            'label': 'Kora 2 Preview',
            'description': '双语生成预览后端（需单独安装外部推理运行时与权重）',
            'default': default_model == KORA2_MODEL,
            'available': bool(kora2.get('available')),
            'reason': kora2.get('reason', ''),
            'duration_max_seconds': KORA2_MAX_SECONDS,
            'supports_scene': True,
            'supports_native_bilingual': True,
            'default_prompt_mode': 'native',
            'preview': True,
        },
    ]
    if default_model == HY_MODEL:
        models.insert(0, {
            'id': HY_MODEL,
            'label': 'HY-Motion',
            'description': '经典模型（最长 12 秒）',
            'default': True,
            'available': True,
            'reason': '',
            'duration_max_seconds': 12,
            'supports_scene': False,
            'supports_native_bilingual': False,
            'default_prompt_mode': 'translate',
            'preview': False,
        })
    return models


def kimodo_readiness(root):
    """A successful offline smoke run admits the exact installed asset files."""
    from .inference_gateway import gateway_enabled, model_readiness
    if gateway_enabled():
        return model_readiness(KIMODO_MODEL)
    paths = kimodo_paths(root)
    try:
        receipt = json.loads((Path(root) / 'ckpts/kimodo/ready.json').read_text())
        if receipt.get('model') != KIMODO_MODEL or receipt.get('smoke_test_passed') is not True:
            raise ValueError('Kimodo generation has not passed validation')
        required = [paths['checkpoint'] / 'model.safetensors', paths['checkpoint'] / 'config.yaml',
                    paths['llama'] / 'config.json', paths['llama'] / 'tokenizer.json',
                    paths['llama'] / 'tokenizer_config.json', paths['llama'] / 'model.safetensors.index.json']
        required += [paths['llama'] / ('model-%05d-of-00004.safetensors' % i) for i in range(1, 5)]
        for adapter in ('mntp', 'mntp-supervised'):
            folder = paths['text'] / ('McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-' + adapter)
            required += [folder / 'adapter_config.json', folder / 'adapter_model.safetensors']
        for part in ('body', 'global_root', 'local_root'):
            required += [paths['checkpoint'] / ('stats/motion/' + part) / name for name in ('mean.npy', 'std.npy')]
        for path in required:
            stat = path.stat()
            if receipt['files'].get(str(path.resolve())) != [stat.st_size, stat.st_mtime_ns]:
                raise ValueError('Kimodo asset changed or is incomplete: ' + path.name)
        if not paths['python'].is_file() or not (paths['source'] / 'kimodo/model/load_model.py').is_file():
            raise ValueError('Kimodo runtime is missing')
        return {'available': True, 'reason': '', 'model': KIMODO_MODEL}
    except (OSError, ValueError, KeyError, TypeError):
        return {'available': False, 'reason': 'Kimodo 模型尚未完成安装与生成验证', 'model': KIMODO_MODEL}


def kimodo_edit_readiness(root):
    from .inference_gateway import gateway_enabled, model_readiness
    if gateway_enabled():
        return bool(model_readiness(KIMODO_MODEL, require_edit=True).get('available'))
    if not kimodo_readiness(root)['available']:
        return False
    try:
        receipt = json.loads((Path(root) / 'ckpts/kimodo/edit-ready.json').read_text())
        return (receipt.get('passed') is True and all(
            receipt.get('code', {}).get(name) == hashlib.sha256((Path(root) / name).read_bytes()).hexdigest()
            for name in EDIT_VALIDATION_FILES))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
