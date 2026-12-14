# RoboDojo 实物资产建模任务 · real-object-v3
资产：Fluid/cola/00000；登记版本：252256587581a11964d876075aede51a1f4643ec72567eb45035f0c8d24c891d。
先读取 scripts/objects/SKILL.md 和该资产 spec.json；核对确认版本与当前字段/照片一致。过期时停止使用旧 prompt 并重新确认。

## 已确认输入（单位：mm、g；未提供项为 null）
{
  "asset_origin": "physical_object",
  "photo_reference": null,
  "name": "可乐",
  "name_en": "cola",
  "material": "可乐（可口可乐，含糖碳酸饮料）",
  "color": "近黑的深棕色液体，倒出的细流呈深棕色，泡沫白色",
  "dimensions": "",
  "real_mass": null,
  "real_friction": null,
  "features": "可口可乐：溶有 3.75 体积 CO2 的深棕色碳酸饮料，没有固定形状。资产是 330 ml 的圆柱形液体（直径 56 mm、高 134.2 mm，放得进 500-550 ml 塑料瓶），加载时在这个体积里填 PBD 粒子；倒出时释放 CO2 形成白色泡沫，泡沫上升、排液、破裂。",
  "requirements": "可倾倒的可乐，用于倒饮料任务：液柱连续光滑，杯中和瓶中的可乐近黑、细流深棕、泡沫白色不透明；泡沫产生量按文献（CO2 含量、倒出时的释放比例）计算，泡沫的运动由 PhysX 计算，液体守恒；渲染能实时用于生产（不做离线重建）。",
  "notes": "流体，带泡沫模型（env/cola）：非刚体，建模流程按 scripts/objects/SKILL.md 的约定，同水（Fluid/water/00000）。质量 343 g 由密度 1.04 g/ml x 330 ml 估计；尺寸是资产液体的形状，不是实物测量。外观材质 Material/Fluid/Cola_Stream.mdl（细流）、Cola_Bulk.mdl（杯中和瓶中）、Cola_Foam.mdl（泡沫）。",
  "gen": {
    "count": 0,
    "requirements": "",
    "rt_color": false,
    "rt_scale": 0,
    "color": false,
    "material": false,
    "size": false,
    "shape": false
  },
  "estimated_dimensions_mm": "圆柱液体 直径 56，高 134.2（330 ml）",
  "estimated_mass_g": 343,
  "reference_source": "无照片；按可口可乐的物性（密度约 1.04 g/ml、CO2 3.75 体积）和文献（Liger-Belair 2010 倒出时的 CO2 损失、Teclis FOAMSCOPE 可口可乐零度泡沫排液与衰减、Manica 2016 气泡上升速度等，资产 metadata 的 physics.cola.sources 里逐项列出），外观和物理按用户确认的 v4 物理与 E2 外观（白色泡沫）。",
  "dimension_policy": "estimate",
  "mass_policy": "estimate",
  "physics_requirements": "流体：PBD 粒子，平台 FluidObject 可直接加载；物理步长 0.5 ms（1.0 mm 粒子、16 次迭代、最大速度 2 m/s）。泡沫是第二套 PBD 粒子（3 mm），由 env/cola 加上（CO2 源、跟随液面的支撑柱、排液与液体守恒、自顶衰减、等值面渲染）。验证：用瓶子倒进杯里，可乐大部分进杯、泡沫生成并能溢出、液体守恒。",
  "id": "Fluid/cola/00000",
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

## 物理与复用
按登记选择刚体、关节体、布料、绳索或体积软体后端；分开记录显示网格与碰撞网格。关节必须有轴、原点、限位、驱动；柔性物体必须有实际变形求解，材料未辨识时写明假设。
从项目实际工厂加载，验证落地/静置、碰撞通道与实体阻挡、复位/再次加载；按物体类型补开合、悬垂、压缩、卸载恢复或夹持测试。仅报告实际运行项目，保留失败；独立模型/静态渲染不能证明任务可用或实物标定。

## 交付与入库
代码及输入：real2sim/objects/Fluid/cola/00000/spec.json、reference/、生成脚本、参数来源、object_names.json 条目；生成结果（Real2Sim物体库Assets/Object/Real2Sim/Fluid/cola/00000/）：object.usdz、metadata.json、description.json（含 names）、runtime_config.json（适用时）。
用同名 measurements_mm 对照已实测尺寸；估计值独立保存。交付原生报告、模型SHA、多视角渲染和同视角照片对照图。
通过对应类型复用与物理检查后加入基础资产；未通过项留研究资产。统一名称/ID/单位/字段格式。共享库部署遵守用户授权范围，保留备份；更新 ASSETS.md、HANDOFF.md 与平台署名。
