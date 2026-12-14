"""Terrain callbacks kept local so the selected difficulty affects roughness."""


def curriculum_rough(difficulty, cfg):
    from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain

    amplitude = cfg.noise_range[0] + difficulty * (cfg.noise_range[1] - cfg.noise_range[0])
    actual = cfg.copy()
    actual.noise_range = (-amplitude, amplitude)
    return random_uniform_terrain(difficulty, actual)


PAPER_TERRAIN_HEIGHTS = (0., .06, .13, .20)


def _fractal_terrain(difficulty, cfg, amplitude):
    """Generate a four-octave height field at the requested amplitude."""
    import numpy as np
    from isaaclab.terrains.height_field.utils import height_field_to_mesh
    from scipy.ndimage import map_coordinates

    @height_field_to_mesh
    def height_field(_, field_cfg):
        shape = tuple(round(length / field_cfg.horizontal_scale) for length in field_cfg.size)
        if amplitude == 0.:
            return np.zeros(shape, dtype=np.int16)

        rng = np.random.default_rng([field_cfg.seed or 0, int(difficulty * 1e9)])
        grid = np.meshgrid(*(np.linspace(0., 1., samples) for samples in shape), indexing="ij")
        grid = np.stack(grid)
        height = np.zeros(shape)
        for octave in range(4):
            frequency = 3 * 2**octave
            lattice = rng.standard_normal((frequency + 3, frequency + 3))
            height += .25**octave * map_coordinates(lattice, 1. + frequency * grid, order=3)
        height -= height.min()
        edge = np.minimum(grid, 1. - grid).min(axis=0)
        height *= np.clip(edge / .05, 0., 1.)
        height *= amplitude / height.max()
        return np.rint(height / field_cfg.vertical_scale).astype(np.int16)

    return height_field(difficulty, cfg)


def paper_fractal_terrain(difficulty, cfg):
    """Generate a four-octave height field for a paper terrain level."""
    level = min(int(difficulty * len(PAPER_TERRAIN_HEIGHTS)), len(PAPER_TERRAIN_HEIGHTS) - 1)
    return _fractal_terrain(difficulty, cfg, PAPER_TERRAIN_HEIGHTS[level])


def mixed_fractal_terrain(difficulty, cfg):
    """Generate fractal tiles from 6 cm to 20 cm, keeping the flat share separate."""
    amplitude = .06 + min(max(difficulty, 0.), 1.) * (.20 - .06)
    return _fractal_terrain(difficulty, cfg, amplitude)
