# Isaac Lab 默认网格地板资源

录制默认使用 Isaac Lab `GroundPlaneCfg` 中配置的官方网格地板。可将下列 NVIDIA Isaac Sim 6.0 文件下载到本目录，按原相对路径保存，供录制时优先使用本地缓存。

上游目录：<https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Environments/Grid/>

- `default_environment.usd`
- `Materials/Textures/Wireframe_blue.png`
- `Materials/Textures/WireframeBlur_basecolor.png`
- `Materials/Textures/WireframeBlur_blue.png`

文件按上游相对路径保存，未修改资源内容。`OmniPBR.mdl` 由 Isaac Sim 自带材质库解析。

`isaaclab_port/run.py --video-dir ...` 启用此背景。平地通过 `GroundPlaneCfg(color=None, physics_material=None)` 加载，禁用网格资产内的碰撞体，并隐藏原地面的渲染网格。粗糙地形隐藏网格资产的平面，把其世界坐标投影材质绑定到实际起伏网格，保留地形外形。两者都仍与原 `/World/Ground/terrain/mesh` 碰撞，摩擦参数和足端接触过滤路径保持原值。此开关不影响无视频的训练或评估。
