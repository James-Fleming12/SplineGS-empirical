from .synthetic import SCENES, SceneData, make_scene


def get_scene(key, device="cpu", **kw):
    if key not in SCENES:
        raise KeyError(f"unknown scene '{key}', available: {sorted(SCENES)}")
    return make_scene(key, device=device, **kw)
