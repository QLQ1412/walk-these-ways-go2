"""Terrain callbacks kept local so the selected difficulty affects roughness."""


def curriculum_rough(difficulty, cfg):
    from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain

    amplitude = cfg.noise_range[0] + difficulty * (cfg.noise_range[1] - cfg.noise_range[0])
    actual = cfg.copy()
    actual.noise_range = (-amplitude, amplitude)
    return random_uniform_terrain(difficulty, actual)
