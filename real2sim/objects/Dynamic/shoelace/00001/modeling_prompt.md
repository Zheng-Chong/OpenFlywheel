# RoboDojo 实物资产建模任务 · real-object-v3-deformable-v2
资产：Dynamic/shoelace/00001；登记版本：0b02a802b99a06518146912269e07dd460c0afd76be009903fc57b6f4d6250c7。
先读取 scripts/objects/SKILL.md 和该资产 spec.json；核对确认版本与当前字段/照片一致。过期时停止使用旧 prompt 并重新确认。

## 已确认输入（单位：mm、g；未提供项为 null）
{
  "asset_origin": "physical_object",
  "photo_reference": null,
  "name": "黄蓝鞋带蝴蝶结",
  "name_en": "yellow-blue shoelace bow knot",
  "material": "鞋带（实物材质待核实；仿真为刚性绳段链，材料参数为估计值，未标定）",
  "color": "黄色与蓝色两段",
  "dimensions": "长约160mm，宽约35mm，高约22mm",
  "real_mass": null,
  "real_friction": null,
  "features": "一根黄蓝两色实物鞋带系成蝴蝶结：两耳两尾。模型为 224 个直径 3 mm、节长 3 mm 的刚性绳段，223 个相邻 D6 关节，两处固定锚点（第 99、125 段）连到包内运动学支撑 /rope/anchor_frame；每段圆柱/球外观随刚体运动。",
  "requirements": "沿用 bow-solver-20261104 B 场景 4.5 s 末帧导出的 object.usdz（默认 prim /rope，米制，Z 向上），不重建几何；新编号 00001，不覆盖 Dynamic/shoelace/00000。宿主场景按 physics_requirements 设置。",
  "notes": "实验模型，状态 experimental_known_pull_jitter。已知问题：1) 10 N 拉尾时高频振荡（源试验约 860 Hz 分量）；2) 2026-11-12 桌面静置冒烟测试中位置静止（末 0.5 s 每 20 ms ≤3 µm），但 PhysX 报告的刚体速度一直约 0.28 m/s，与位置不符，原因未查明；3) 材料参数为估计值，未标定；4) 结的穿绕拓扑未独立验证；5) 打包改动（锚点支撑、外观）仅经本次冒烟测试。尺寸取仿真导出包围盒（160.0×35.1×21.7 mm），质量为 224×0.009 g 仿真设定值，均为估计，非实测。",
  "gen": {
    "count": 0
  },
  "estimated_dimensions_mm": [
    160.0,
    35.1,
    21.7
  ],
  "estimated_mass_g": 2.016,
  "reference_source": "实物：黄蓝两色鞋带（登记人确认）。蝴蝶结形态来自仿真运行 bow-solver-20261104 的 B 场景末帧（两耳 3.7 s 松手，4.5 s 状态），不是对实物蝴蝶结的扫描或拍照；本次无实拍照片。",
  "dimension_policy": "estimate",
  "mass_policy": "estimate",
  "physics_requirements": "柔性绳（isaac_physx_rigid_chain，PhysX CPU）。宿主场景必须：TGS、物理步长 0.5 ms、绳段 255 次位置迭代/1 次速度迭代、场景 CCD、physxScene:enableExternalForcesEveryIteration=true、重力 9.81 m/s²、碰撞桌面。测试：项目工厂 SceneManager(dynamic) 加载、桌面静置 2 s、复位、预览渲染；不做拉伸测试。测试要求不代表已通过。",
  "deformable": {
    "family": "rope",
    "backend": "physx",
    "rest_state": "bow-solver-20261104 B 场景 4.5 s 末帧姿态，两处锚点固定到包内运动学支撑",
    "structure": "224 刚性绳段 + 223 D6 关节 + 2 固定锚点（最大坐标链，无 articulation）",
    "measurements": {
      "diameter_mm": {
        "value": 3,
        "source": "estimated",
        "evidence": "仿真绳段直径设定值，未实测"
      },
      "linear_density_g_m": {
        "value": 3.0,
        "source": "estimated",
        "evidence": "0.009 g / 3 mm 仿真设定值，未实测"
      }
    }
  },
  "id": "Dynamic/shoelace/00001",
  "photos": [],
  "existing_model": {
    "size": null,
    "mass": null,
    "generator": null
  }
}
尺寸来源：允许估计并注明依据；质量来源：允许估计并注明依据。

## 几何与外观
以实物照片/官方CAD为依据，统一米制、Z向上、记录原点与包围盒定义；保留可见孔洞、开口、关节、把手和薄壁。截面（圆、方、倒角多边形、收腰）、肩颈比例和盖子结构逐张对照照片，不套用相近物体的现成模板。材质、颜色、粗糙度、透明度逐项与参考核对，输出统一中性光照多视角预览。
只在允许估计时估计，并写明来源；沿用现有值时保留模型参数。估计尺寸/质量不写成实测，未知值保持未知。照片来源与仿真用途分别记录。

## 标签、贴纸与印刷图案
- 实物上的标签、贴纸、logo、文字、花纹必须建成照片贴图：平面从参考照片裁剪并做透视校正，曲面按柱面展开，去掉照片的明暗和反光后作纹理。不得省略，也不得用程序绘制的通用文字、插图或纯色块代替。
- 先在照片上标出每块标签的范围（起止高度、所在面或包角），只贴在实物有标签的位置，不要包满整件；每块单独一个网格（如 label_front、label_back），贴图 ≥ 10 px/mm、文字可读，略高出表面避免闪烁，用不透明的纸/膜材质。透明主体透出的标签背面用纸背颜色，不镜像正面图案。
- 照片没拍到的标签面列出缺的角度，请登记人补拍；补拍前该面写“缺照片”并用纯色底，不编造内容。泛化变体可换虚构品牌的绘制标签，但位置和覆盖范围沿用本体。
- 按参考照片的视角各渲染一张，与照片并排做成对照图；标签缺失、位置或颜色与照片不符，都不算完成。

## 指令名称
- 训练指令里的 <标签> 由物体名称填入。本体和每个泛化变体各写一个大类名称（category，即泛化名称，如 cup / 杯子），再写英文（en）、中文（zh）各 3 个名称，从简到详：类别名（measuring cup / 量杯）→ 加上在同族里区分它的一两个属性（tall clear measuring cup / 高的透明量杯）→ 在所有物体里唯一指认它的完整短语（大小、形状、材质、标签）。大类名称不和 3 个名称重复，也不比第一个长。
- 写名词短语，不带冠词、数量词和句末标点，能直接填进「pick up the <x>」「拿起<x>」；英文小写（品牌等专名除外）。
- 只写模型上看得见的固有属性：不写位置、左右、比较级和任务角色。颜色和标签以生成的模型为准；变体写它自己的属性，大类和第一级通常和本体一致。登记开了运行时换色（rt_color）时，不写会被换色的部件的颜色（metadata.json 的 visual.color_parts，没写就是整件）。
- 写进 scripts/objects/object_names.json（键是资产 id）。每次生成后运行 `python scripts/objects/object_names.py apply <物体根目录>`，写入 description.json 的 names；`object_names.py check` 不通过不算完成。交付说明列出全部名称。

## 柔性专用验收
按 real2sim/prototypes/deformable_assets/README.md 建模；布/衣/袋保留裁片、开口和接缝，绳单独验证弯曲和扭转；薄壳（纸杯、纸盒）保留壁厚和卷边，实心软体（毛绒、海绵）用体网格，两者单独验证压缩和回弹。另用 scripts/objects/render_model.py 渲染单件模型图 preview/00_model.png，测试图文件名写明测试项（drop、suspend、squeeze 等）。
另写 preview/deformable_check.json，包含 mesh_sha256、registration_sha256、material_calibrated 和各项 checks 的状态及证据。
刚体落地检查不能替代柔性验收。实测材料未标定、初始状态恢复失败或证据过期时不得标通过。
reset_state 验证初始位置/速度；diagnostics.replay 单独报告重放偏差，无通用 1 mm 门槛。

## 物理与复用
按登记选择刚体、关节体、布料、绳索或体积软体后端；分开记录显示网格与碰撞网格。关节必须有轴、原点、限位、驱动；柔性物体必须有实际变形求解，材料未辨识时写明假设。
从项目实际工厂加载，验证落地/静置、碰撞通道与实体阻挡、复位/再次加载；按物体类型补开合、悬垂、压缩、卸载恢复或夹持测试。仅报告实际运行项目，保留失败；独立模型/静态渲染不能证明任务可用或实物标定。

## 交付与入库
代码及输入：real2sim/objects/Dynamic/shoelace/00001/spec.json、reference/、生成脚本、参数来源、object_names.json 条目；生成结果（Real2Sim物体库Assets/Object/Real2Sim/Dynamic/shoelace/00001/）：object.usdz、metadata.json、description.json（含 names）、runtime_config.json（适用时）。
用同名 measurements_mm 对照已实测尺寸；估计值独立保存。交付原生报告、模型SHA、多视角渲染和同视角照片对照图。
通过对应类型复用与物理检查后加入基础资产；未通过项留研究资产。统一名称/ID/单位/字段格式。共享库部署遵守用户授权范围，保留备份；更新 ASSETS.md、HANDOFF.md 与平台署名。
