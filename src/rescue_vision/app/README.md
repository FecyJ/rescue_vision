正式 match 在 D1 优先朝地图上的己方安全区中心转。完整框一入镜就制动，停稳后用完整框的新帧标定。
D1 短观察窗口内缺完整候选框时，日志记录 `no_complete_own_zone_bbox`，到期用
`safe_zone_calibration_viewpoint` 闭爪原地调整，停稳后复看。限时扫视用尽后换位，校准成功后驶向 D2/D3。
闭爪换观察点用 `safe_zone_calibration_reposition_align` 原地对准，再用 `safe_zone_calibration_reposition` 沿固定航向行驶，
巡航上限沿用 D1→D2，转向和直行共用换位截止时间。
投递视角换位用尽后，`safe_zone_center_retry_start` 开始闭爪回中央，折线的各段也先转停再直行。
`safe_zone_center_resume_transport` 带原载荷重试。
D1 接受几何合法且拟合为己方的完整颜色待定框。
正式配置已关闭 D2 接近中的颜色冲突检查和对方区纠偏。
使用 `configs/runtime.match.yaml`，重启生效。位姿沿用场地 mm/rad，采集和结果时间保留原单调 ns。
[流程及验证边界](../../../docs/正式流程设计.md#安全区视觉纠偏)

`match.near_supply_inventory_enabled` 控制爪口进出累计与冻结载荷覆盖；正式配置已关闭。
关闭后沿用近场观测、投票和载荷规则；场上余量仍按初始总数减已交付和当前任务载荷计算。
[配置与日志语义](../config/README.md#近场库存载荷计数开关)

启用近场库存时，正式 match 的抓取复核与运输消费 `SupplyEntryWindow` 建立的闭爪物资数量。
`GripperWidthPickupSequence.step()` 和 `confirm_observed_cargo()` 接收可选的 `entry_counts`，
顺序为绿、黑。计数由任务层按夹爪命令及 near 观测的采集时刻计算，坐标为原图 `RawPixel`，时间为单调 ns。
`near_cargo` 日志的 `closed_supply_inventory_green_black` 与当前帧 `observed` 可用于复核闭爪包络擦边。
使用 `configs/runtime.match.yaml`，HSV 和模型复用现有相机、近场线程与释放顺序。
[正式流程](../../../docs/正式流程设计.md#闭爪载荷计数)

`configs/runtime.match.yaml` 的 `--near-preview` 从 `MatchSequence.carried_target_classes` 读取
当前任务载荷，并将该不可变元组与同帧近场原图/观测交给现有后台预览线程。
叠加复用观测的原图像素与采集单调时间，线程随窗口退出关闭。
[近场载荷读数](../../../docs/近场相机识别验收.md#近场载荷读数)

正式 `match` 在 D1 校准后由 `d3_delivery.py` 检查本趟目的分区入口外、以分区 x 中点为中心的条带。
蓝块可触发，运输单橙时也检查伤员区入口条带内的橙块。
触发后走对应分区的侧面 D3 路线，
到点停稳后保持闭爪完成0°/180°航向对准，再复用D2的闭爪、半开、定时推入及停稳状态。D3 推入和推入制动保持 transport 半夹。
D3不触发前推延时全开，交回搜索后由搜索阶段决定夹爪姿态；普通D2可通过[闭爪推进开关](../config/README.md#d2-闭爪推进开关)切换末段爪姿，D3不受影响。
D3跳过到点预张爪和张爪等待，额外未来推入线检查不再中途撤销投递。
推入停稳后切到平行夹爪并按配置距离开环倒车，保持平行至退区停稳。随后闭爪并等待 `motion.gripper.full_travel_time_s` 对应的机械行程，再以最短转角对准返回航向。
地图航向为红方 −90°、蓝方 +90°。转向停稳后，闭爪按编码器朝场地中间前进配置距离，再开始搜索。
直达路线和折线路线分别读取D3坐标；直达斜线受阻才切折线，中间点取折线D3的x和D1实际y，最终到达折线D3。
生产入口为 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()`，
`match.d3_delivery` 的坐标、距离及装配说明见[配置](../config/README.md#d3侧面投递)，
流程权威见[正式设计](../../../docs/正式流程设计.md#d3侧面投递)。
点使用场地 `FieldPoint`/mm，采集/发布/控制仍各自为单调ns；不增加硬件、线程或资源生命周期，真机未验证。

正式 match 的非侧边投递在开环倒车退区后，依据底盘反馈确认真实停稳，当次决策直接转向搜索；
完成要求的转运趟数时停稳结束。退区计时沿用主机单调时钟，详见[退区流程](../../../docs/正式流程设计.md#近场爪内误夹检查)。

`MatchSequence.observe_collision(CollisionEvidence)` 接收UART消费路径提供的碰撞证据；
`step()`在同次决策进入`COLLISION_RETREAT`，用独立相对动作控制器后退、停稳，再恢复原状态/动作目标。
原任务、载荷、截止时间保持；恢复中不等待新图，原规则/路径检查在续作时继续消费。
碰撞退离及完成/受阻/超时交接周期统一`CLOSED`且不带角度覆盖，不复用上一任务的半开/张开角度；
恢复完成后，正常任务重新决定抓取/投放开度。
`GripperWidthPickupSequence.resume_after_retreat(timestamp_ns, cumulative_distance_m)`按实际倒退重算同一目标的剩余行程，
尚未提交关爪的停车重新进入前进；已提交关爪的机械事实保留。旧近场入爪图不能用于倒退后的提前闭爪。
`collision_ramp_exempt`仅标识D2末段定时推送，运行层据此暂停两种检测。
使用`configs/runtime.match.yaml`，参数见[碰撞恢复配置](../config/README.md#碰撞检测与恢复)；
采集/遥测/碰撞证据均为主机单调ns，编码器行程m、场地点FieldPoint/mm；不新增设备或线程。
默认启用、重启生效，无迁移；真机未验证，详见[正式流程](../../../docs/正式流程设计.md#碰撞检测与短退续作)。

正式match误夹微退复核和全开后的倒车允许从已有安全区膨胀范围向最近边缘退出，复用
`breakup_planner.relocation_segment_clear(..., zone_margin_mm=...)`；场界余量与安全区余量分别使用现有运行配置。
`_near_field_segment_clear(..., allow_safe_zone_exit=True)` 只在这两处退离消费，其他抓取路径仍按原规则排除安全区。
没有前移或倒车解时结束本次误夹恢复并重新搜索。使用 `configs/runtime.match.yaml`，无需配置迁移，重启生效；
FieldPoint/mm、采集及遥测单调ns与资源生命周期不变。软件回归已验证，真机退离和时延未验证，
行为与日志依据见[误夹倒车边界恢复](../../../docs/正式流程设计.md#误夹倒车边界恢复)。

`MatchSequence.start(timestamp_ns)` 随发车起点航向重设清除准备期的航向纠正标记及断档时间，
首次合法夹获后正常前往 D1；发车后的 `observe_heading_gap(timestamp_ns)` 仍中断绝对路线并搜索地标。
时间均为主机单调 ns。使用 `configs/runtime.match.yaml`，无需配置迁移，重启生效；真机效果未验证。

正式运输前往 D1 的直线段首次进入距离容差或越过终点后锁存零速，编码器/IMU确认真实停稳即
以实际落点进入视觉校准，不倒回补偿或继续终点航向微调；途中航向闭环与提前制动继续生效。
前往 D2 仍执行距离及航向修正。使用 `configs/runtime.match.yaml`，无需配置迁移，重启生效；
采集/遥测单调ns、场地mm及设备生命周期不变，真机耗时和落点未验证。

近场明确误夹先在 `MISGRASP_OPEN` 内执行微退复核：制动并使用配置的 transport 舵机开度，
真实停稳且微开行程结束后反馈式后退，再停稳的当次控制周期立即关爪，不等新图。
闭爪机械行程结束后只消费新采集的近场图，合法实测载荷替换微退前数量并交接运输；连续三张空爪重选。仍违规、退路受阻或短窗口无结果
才转入原全开释放及后续恢复，不递归重试微退。半夹运动失败的原退出路径保持其原语义。
生产入口 `configs/runtime.match.yaml`；距离/速度及默认值见[误夹微退复核](../config/README.md#误夹微退复核)。
不新增设备或线程；raw_pixel及采集/发布单调ns语义不变。重启生效，真机未验证。

橙色多件违规只采用可用已分离实例的数量下界，多个 `unresolved_contact` 轮廓只保留类别存在；
`NearCargo.classes` 仍保留原始轮廓组合，`count_resolved=False` 不变，不冒充确认抓获。
非法半夹短退重夹后实际爪内组合合法即可闭爪续运；迟到的新非法半夹先停稳再短退，同次截止不续期。
双橙可靠实例、已计数异类和蓝色仍检查，见[20:13/20:50诊断](../../../docs/match2050载荷与橙色释放诊断.md)。

补夹动作完成后，任务预期与 `SupplyCargoPeak` 实测峰值分开。三件计划若被有效合爪后近场确认未夹够，
按实际容量重新尝试任意绿黑补夹，只有全场绿黑合计余量不足以补满时直接运输；已经实测判满仍保留少计容错。
完整更多实例、实际违规和三帧空爪仍消费；早期问题见[20:50诊断](../../../docs/match2050载荷与橙色释放诊断.md)，
当前行为以[补夹和运输边界](../../../docs/正式流程设计.md#补夹和运输边界)为准。

近场相机、检测、预览、数据集JPEG及误夹原图/标记图现统一820×616，运行时不做近场缩放。
近场RawPixel为820×616原图坐标，采集及发布时间仍是单调ns；帧源和检测/写盘线程沿原生命周期关闭。
profile删除 `processing_width`，面积参考及固定PNG空爪参考须同步，重启生效。
迁移与真机测量见[近场820×616](../../../docs/近场相机识别验收.md#2026-10-17-统一820616原图)。

正式硬件装配在感知线程启动前，将OpenCV共享线程池限制为最多2线程，保留外部已有的更低设置。
两路相机和主路Hailo静态并行实测中，近场采集代理到发布P50/P95约123/153 ms，主路约15 FPS；
1线程会把主路降至约11 FPS，因此默认采用2线程。函数收尾后恢复进入前的线程数，异常路径同样恢复。
无需配置迁移，重启match生效；运动中完整流程、预览/写盘负载及传感器曝光到动作时延未验证。
测量方法和分位数见[近场延迟复核](../../../docs/近场相机识别验收.md#opencv线程竞争复核)。

主/近场固定快门由运行 YAML 的 `camera.exposure_time_us` / `near_camera.exposure_time_us`
装配，正式流程、NB、策略配置主路为2000微秒（1/500秒），近场为3333微秒（约1/300秒）。重启进程生效，
资源仍由 `match_runtime.py` 启停；曝光设置不改变原图像素或采集单调ns时间语义。
参数、自动增益及自定义配置说明见[固定快门](../config/README.md#固定快门)，真机效果未验证。

横向双橙贴靠恢复由 `GraspPreparationSession.update()` 在现有准备线程中完成：
`touching_horizontal_oranges()` 读取模型橙色对应的去畸变 ROI 掩码，只识别近似平行横向矩形、
前后边缘接触且横向重叠的布局。单框还要求两个外轮廓凹口或两个分离组件，
分割后的两块矩形尺寸相近、形状相符且有明显横向错位；面积、宽框、单条表面色缝、普通凸轮廓和上下阴影带不单独触发。
抓取拒绝原因是 `orange_horizontal_contact_track:<id>`；已有合法抓取仍优先，否则复用橙色
闭爪短解团和退离，停稳后立即重选。行程沿用运行配置 `misgrasp_breakup_*`，不增加确认帧或观察窗口。
单框双轮廓不虚构第二个 K0，接触仍以原 K0 和配置物理尺寸证明；推移净空覆盖两个实体的范围。
新布局进入已锁定橙色时也复核，重复帧不重复累计确认，动作及任务截止沿用现有流程。
无需配置迁移，重启生效；合成不同速率回归已验证，主相机真实误判率、分离效果和目标设备端到端时延未验证。
近场保存图的轮廓回放只验证布局算法，不能代替抓取前主相机 ROI 验收；看不清两个实体时不推定为双橙。

航向断档或 D1 缺区时，`MatchSequence` 从当前位置朝己方安全区中心转，日志动作为 `safe_zone_nominal_heading`。
转到后保持闭爪接收新图，等待日志包含 `search_observing_own_zone`。
`observe_heading_gap(timestamp_ns)` 仍由 UART 消费调用，保留载荷并取消失效绝对路线；
无己方定位时按实际航向扫视，到转角上限或动作截止后换位。运动帧只用于收转，定位使用停稳新图。

近场绿／黑载荷数量统一按固定闭爪包络内同色占据面积除以各自参考面积确认，
未解部分先计完整参考面积，余量达到80%才进位：≥0.80／≥1.80／≥2.80依次估1／2／3件。
`instances_resolved` 已分离且入爪的绿/黑实例直接各计1件；未解剩余部分才累计面积，
`unresolved_contact`、`occluded_or_irregular` 等保留为原始质量诊断，不另设组件数量下限。
`NearCargo.count_resolved` 表示规则数量可用，不表示检测器已分离实例；橙色／蓝色契约保持。
载荷复核、容量、补夹、入爪与半夹共用 `NearCargo.supply_counts`，帧号、raw_pixel和采集／发布ns保持。
自定义profile迁移及生产参考面积以[面积计数](../config/README.md#近场物资面积计数)为准；
重启match／近场预览生效，资源生命周期不变，真机效果与端到端时延未验证。

02:27近场无方案退出不再就地切换贴靠成员；空载远离中心时完成回中心换位，
已在中心时复用 `misgrasp_backup_distance_m` 闭爪后退并以编码器/IMU完成。
补夹失败记在当前交接/执行核心，不使用旧任务入口；换号及新帧不能解除本趟未变几何失败。
`GraspPreparation.recovery_rejections` 返回解团拒绝原因元组，`grasp_scene_exit` 输出抓取和恢复原因；
等待日志保留确认进度、采集/准备年龄、静止起点与截止。线程、采集时间和坐标契约不变。
生产入口仍为 `configs/runtime.match.yaml` / `MatchSequence.step()`；不新增资源或配置键，重启生效。
详见[无方案退出](../../../docs/正式流程设计.md#抓取提交与证据失败1932-回归)。

正式近场准备的 `GraspPreparationWorker.submit()` 返回是否接受当前会话的新采集帧。
`match_runtime.py` 仅在返回 `True` 时调用
`MatchSequence.record_grasp_planning_submission(snapshot, timestamp_ns)`，锁存首个提交的
输入帧、采集时刻和主机单调ns计算截止，使用 `near_field_grasp.alignment_timeout_ms`
（生产 `configs/runtime.match.yaml` 为1200 ms）。同一停稳场景的新帧不续期；新会话不沿用旧截止。
真实动作后的 post-settle/scene-floor 新场景可启动新的固定计算截止，整个任务截止不变。
首个可用动作结果返回才启动确认窗口；短暂无效遥测暂停提交，已接受计算仍受原固定截止约束。
返回结论优先于更新帧的 pending；没有新图仍能提交有效抓取或解团，计算超时记录
`planning_timeout` 并沿现有重选路线退出。线程、资源生命周期及地面坐标语义不变。
等待日志增加 `planning_frame`（首个提交帧）、`planning_elapsed_ms`、
`planning_capture_age_ms` 和 `planning_deadline_ns`。预算权威见
[延迟、预算和旁路](../../../docs/正式流程设计.md#延迟预算和旁路)。

正式解团 `BREAKUP_FORWARD/BREAKUP_BACKWARD` 的 `MatchDecision.angular_velocity_rad_s`
统一为0，接触后的航向变化不再产生交替差速；线速度及编码器行程沿用当前配置。
冻结计划先消费连续编码器/IMU收转证据，收转后的残差在接触段开始前修正，
不要求新图或重新规划；时间、坐标和资源生命周期不变。
生产入口仍是 `configs/runtime.match.yaml`，行为见[解团恢复](../../../docs/正式流程设计.md#解团恢复与重新抓取)。

抓取历史失败区域不再封锁新帧候选，取消40 mm排除圈和100 mm解锁条件。
同帧失败输入按实际入口观测去重，邻块及新帧仍可选择，原任务截止不续期；
日志使用 `failed_scene_reused`，历史记录仅作诊断，安全区路线重选不记为物理失败。
不同速率软件回归已验证，真机末段推进与实际抓获未验证；重启生效，无配置迁移。

安全区图像框排除现只比较同一帧、同一采集时刻的物块和安全区观测；
滑行旧框不与新安全区框比较，已选目标仍按采集位姿补偿地面几何及原截止时间推进。
不同速率软件回归已验证，18:43末段循环的真机改善未验证；重启生效，无配置迁移。

23:39单橙重夹复核现与运输中的计数不确定处理一致：`step()`消费闭爪后新采集的原图观测，
已有单橙仍只见一个爪内橙色且无违规/可用半夹时，闭爪进入伤员区运输，保留数量未确认诊断；
闭爪后数量未确认直接沿用任务，旧帧/无帧不因复核截止释放；双橙/混夹/危险及真实半夹按实际证据处理。
不新增硬件资源，raw_pixel、采集/发布单调ns及固定尝试截止语义保持；详见[半夹修正](../../../docs/正式流程设计.md#合爪后的半夹修正)。

正式match的实际载荷违规恢复由 `match.grasp_load_violation_checks_enabled` 控制，当前生产配置已重新开启。
合爪交接、失败入爪复核、运输载荷更新及重夹后的混夹/超量检查共用该开关，蓝色危险保留；
半夹几何判定及原修正方向仍执行。开关、首趟范围和分区映射见
[夹取载荷违规检查开关](../config/README.md#夹取载荷违规检查开关)。重启生效，真机未验证。

主相机爪内排除已统一在 `TargetPoseDetector` 的固定去畸变图像区域执行；
match 搜索、补夹、成团、解团及库存不再按 `K0.x` 距离判断已携带。
`grasp_excluded_observation_indices()` 只标记已交付成员，保留其障碍证据；
近场载荷、危险和半夹消费不变。生产配置、实拍范围及验证见
[主相机爪内排除](../../../docs/主相机爪内固定区域排除.md)。

正式接近与普通退离不以物块、残留轨迹或缺物块几何阻挡导航。
远场候选和粗接近检查到近场交接点的路径。近场规划返回后，`near_field_plan_path_clear()` 按计划航向和行程检查车心路径。
接近和张爪前退离使用安全区实际边界。近场抓取同一块远场已确认位于紫边外的物资时，`near_field_plan_path_clear()` 只验场界。
解团起点和其他路径的外扩量见[配置说明](../config/README.md#安全区路径外扩量)。
近场夹爪扫掠、单橙/首趟单绿/容量与明确危险违规检查保留，D1/D2投放流程保持原样。
控制仍消费当前编码器/IMU与采集位姿历史，不修改帧时间；配置/命令无迁移，真机推进效果未验证。
详见[导航接触策略](../../../docs/正式流程设计.md#抓取任务与动作顺序)。

# `app`：可运行应用装配

安全区视野恢复仅要求bbox完整入镜并有配置余量，不要求框居中或精确朝90°/−90°。
大转角与局部转向中，新采集的完整框触发收转，取消剩余角度及反向精修；
该运动帧不参与校准，连续编码器/IMU停稳后另取新图。完整框仍无定位解时有界换位，
不继续追名义航向；明确目的区身份冲突仍走纠错。配置/命令及资源生命周期不变。
软件回归已验证，真机摆头次数、带载制动和端到端时延未验证。

安全区裁剪恢复的大转角按IMU朝目的区，局部视角动作最多0.25 rad并反馈停稳；
`safe_zone_bbox_turn_max_angular_velocity_rad_s` 是局部动作上限，不再产生持续盲扫。
迟到/重复帧不重启动作或区域预算，无新图仍消费反馈推进；速度配置见[配置说明](../config/README.md)。

正式 `MatchSequence` 的搜索成团、解团瞄准、首趟、补夹与已选目标接近复核，
对己方、对方和身份未确定的安全区统一处理。仅当物块框与安全区识别框相交时，
检测物块框下方近车侧区域；可见围栏紫色才按安全区框重叠和对应场地坐标排除候选，
未见紫色则认为物块在围栏外。远离安全区识别框时跳过紫色采样，场地坐标判定照常执行。
`match.safe_zone_opponent_target_exclusion_enabled` 仍控制场地坐标中的对方区候选排除，
默认开启，正式 YAML 当前开启；实际路径检查、危险与障碍证据不变。紫色阈值及采样区见
[安全区框重叠比例](../config/README.md#安全区框重叠比例)；HSV 初值依据用户截图区分围栏与夹爪垫，
目标相机实拍效果仍待验证。

正式比赛流程由 `MatchSequence` 提供纯逻辑状态机，由 `match_runtime.py` 负责相机、
TensorRT、UART、夹爪、观察发布和资源生命周期。纯逻辑对象不创建硬件资源；硬件旁路只
提交最新观测，不阻塞运动控制循环。

远场接近优先保留仍新鲜的当前轨迹，外围目标不因入口锚点排名更近而接管；
安全区框擦边不再令目标失鲜；候选排除使用配置化面积比例，见[配置说明](../config/README.md#安全区框重叠比例)。
接近中短暂缺K0使用最近可靠场地点和当前里程位姿继续已检查路线，固定采集截止不随轮询续期，
到期直接重选。该复用不产生新的测量或近场计划；完整路径、安全区与新危险仍检查。
远场对准/接近转入近场时统一复核已选目标的当前 K0，旧或空交接先验不能跳过距离判定；
仍新鲜的已确认滑行轨迹保留交接身份。采集位姿缺失时不能把最初场地锚点解释成新 K0；
缺 K0 时缓存仍可用于接近，但到缓存终点需等有效测量或按已有固定截止退出，重复轮询不续期。
对准使用 IMU 实测角速度、命令响应时间和减速度预测收转后的航向；惯性仍会越过
可达容差时先收转速，不固定停车等图。接近角速度按实际线速度与轮距限制，内侧轮
至少保留车体速度的20%，避免低速接近变成反向双轮旋转。
生产入口仍是 `configs/runtime.match.yaml` / `MatchSequence.step()`，无配置迁移。
新增可选 `match.safe_zone_target_overlap_min_ratio`，默认0.60；已有配置省略时采用默认值，重启进程生效。
软件不同速率回归已覆盖，真实转向惯性、曲线路径和抓获效果未验证。

控制循环先消费 UART 回复再检查轮速应答超时，维持40 ms刷新和100 ms真实应答失联
判据。`motion/wheel_feedback.py` 从设备时间差计算实际轮速，编码器有效位短暂闪烁
时仅在 `motion.action_profile.max_telemetry_age_s` 内沿用最近有效测量；不读取无效计数，
不修改采集/遥测时间。持续失效、重复设备样本、IMU无效仍拒绝控制，真实停稳证据
仍独立接收每条原始遥测。资源生命周期不变；运动等待日志新增轮速测量年龄、样本
递增状态及同步触发原因，需真机检查固件有效位和应答延迟。

普通物资及单橙到已检查近场终点后，编码器／IMU确认停稳即在当轮闭爪并交接既有任务。
终点入爪、数量或轮廓质量未确认不进入独立等待，不暂停补夹，不因复核超时释放或记录抓取失败。
`capture_confirmed` / `observed_count_resolved` 只描述实际观测证据；合爪提交不冒充实测抓获。
合爪后的有效新帧继续更新载荷；蓝色、单橙混入异类、明确超量及三帧空爪仍按既有规则处理。
规则计数复用 `near_gripper.near_cargo_violation()`：不规则或残缺的同类轮廓可能来自同一物块，
只保留类别存在，不增加该类独立物块数量；完整分离组件仍提供数量下限，接触未解不抹去这一证据。
碎片帧不确认精确数量、不覆盖已确认全爪组合，也不阻塞运输。蓝色、伤员混夹和可靠超量仍恢复；
证据与回归见[17:38诊断](../../../docs/match1738合法物资误夹诊断.md)。
这条退出检查使用既有 `step()` 和相机线程，ns 时间与资源生命周期不变；
规则与有界窗口见[正式流程设计](../../../docs/正式流程设计.md#动作时间和规则消费)。

运动下发由 `match_runtime._apply_match_motion()` 消费 `MatchDecision`，返回连续制动标志；
一次制动只发送一次 `SOFT_BRAKE`，日志内容与状态切换不触发重复同步。调用方仍每周期
处理 UART 并调用 `controller.update()`，以确认应答及刷新零轮速心跳，真实停稳使用编码器/IMU。
解团终点已锁存，里程回落不会重新驱动；停稳失败超过截止时间后以
`breakup_stop_unconfirmed` 保持可恢复制动，有效静止证据恢复后自动推进，不锁死比赛流程。
正式 `match` 的动作超时及近场编码器失败均可恢复：回中心超时制动后恢复搜索，
近场动作失败则退出本次尝试并重选。非接触动作不再执行目标、场界或安全区的通用扫掠碰撞
门禁；D1、D2、重定位、转向及显式倒车均直接采用运动控制器输出，持续可见的物块不得阻塞
动作。只有赛前检查失败、明确急停/事故/失控等直接安全终止，以及完成规定运输次数，仍保持
锁存停车。

正式 `match` 搜索转满一圈后，`RELOCATE_FORWARD` 优先闭爪前往 `FieldPoint(0, 0)`。
使用现有坐标点动作、单调 ns 和运动反馈，启动及行进不检查路线净空，到点停稳后恢复目标选择。
生产入口仍读取 `configs/runtime.match.yaml`，重启生效，无需配置迁移或新增资源。
参数、日志及验收见[回中心搜索](../../../docs/正式流程设计.md#回中心搜索)。

2111 补夹会话循环已修复：明确阻挡立即重选，整次补夹复用原抓取预算，换目标不续期。
1932 录屏对应的补夹/解团衔接已补回归：已提交抓取由执行阶段接管，迟到规划和爪内
候选排除不再中断合爪；证据失败不封锁物理目标，补夹扫描单独累计实际扫描时间，
同目标尝试截止时间保留。误夹释放区允许一个当前可见目标作为短距离解团接触点，
失败后避免立即重抓。D1 几何有效的两角点视觉不再被航位跳变幅度拒绝。
生产调用仍使用 `configs/runtime.match.yaml` 和 `MatchSequence.step()`，时间为同一单调时钟的 ns，
视觉几何按采集位姿对齐；无新增硬件资源或线程。完整契约见[正式流程设计](../../../docs/正式流程设计.md)。

正式 match/NB、独立抓取、运动预览和手动采集共用 `build_camera_pipeline()`；
帧源使用运行 YAML 的 `camera.csi_port` 选择 Pi 5 物理 CAM/DISP0/1，当前主相机接0。
该设置只选择主感知相机；match 必须配置 `near_camera`，复用它进行近场独立检测、可选采集和显示。
主相机仍提供选组和路径几何，正式单块抓取由90%近场占据触发关爪、制动；多块及带载补夹按类别凑齐已有和计划数量，每块达到90%也可提前关爪，运输中持续复核；契约见
[正式流程设计](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。
换接口时保留同一主相机的标定条件，并按[配置说明](../config/README.md#相机物理接口)
同步系统传感器 overlay。相机 start()/stop() 生命周期及采集单调 ns 时间不变。
离线诊断可用 `build_camera_pipeline(config, source=frame_source)` 注入 `FrameSource`，
并复用 YAML 几何与 `prepare()` 的坐标转换。调用方负责帧源的 start()/stop()，
输入时间戳应与结果和读取时间使用同一单调时钟。

## 常用入口

| 入口 | 配置和用途 |
| --- | --- |
| `rescue-vision-match` | 使用 `configs/runtime.match.yaml` 运行正式流程；支持 YAML 定义位姿的 `--start-area 1/2/3/4`、本地预览、observe-only perception 图传和流程日志 |
| `rescue-vision-grab-transport` | 使用同一配置，从 `(0,0,+90°)` 搜索绿色单物块，并在安全区末端保持张爪推送，不执行解团 |
| `rescue-vision-cluster-breakup` | 赛外固定解团试验，不是正式比赛入口 |
| `rescue-vision-manual-capture` | 受监督手动驾驶、图传和数据采集 |
| `rescue-vision-green-grab` | 无地面标定时的绿色像素居中抓取试验 |
| `rescue-vision-gripper-width` | 受监督的绿黑多目标或单橙色近场收拢；合爪后保持，不掉头 |
| `rescue-vision-motion-sequence` | 独立的受监督 TUI 定距动作试验（不负责 `match_nb` 开场） |
| `rescue-vision-teach-replay` | 手推示教时记录编码器/IMU JSONL，并按左右轮轨迹受监督回放 |

## `rescue-vision-motion-sequence` 使用方法

该入口默认只打开配置中的 UART 和底盘控制器；增加 `--local-preview` 后，会启动相机和
TensorRT Pose，并在 OpenCV 窗口显示最新 perception 识别叠加帧，不启动远程服务。启动前必须
确认车辆处于架空/安全测试环境，物理急停可用，并由操作员全程监督：

```bash
rescue-vision-motion-sequence \
  --config configs/runtime.match.yaml \
  --distance-m 1.5 \
  --supervised-physical-stop-ready \
  --local-preview
```

TUI 输入 `a1`、`a2`：单位均为 m/s²，`a2` 输入正的减速度幅值。`--distance-m` 配置
目标路程，默认 1.5 m。程序按目标路程自动计算三角速度曲线的峰值速度、加速时间和减速
时间，并逐周期下发目标速度。
该入口不采用 `motion` 配置中的最大速度、最大加速度和最小非零速度限制，但仍拒绝超过
STM32 线路 int16 可编码范围的轮速；运行中按 `q` 或 `Esc` 会软刹车退出。该入口是赛外受监督
动作试验，不是正式比赛流程；真车动作前仍需验证轮距、轮向、加速度、制动距离和急停。

## `rescue-vision-teach-replay` 使用方法

该入口打开 UART 后保持软刹车，只读取 100 Hz 编码器/IMU。手动缓慢推动车辆，按 Enter
或 `Ctrl+C` 结束录制；程序把每个原始样本、设备/本机时间戳和质量位写入独立 JSONL，
先打印日志路径，再等待输入 `REPLAY`。确认后按约 50 ms 窗口计算左右轮平均速度并回放；
回放中按 Enter 可随时软刹车：

```bash
rescue-vision-teach-replay \
  --config configs/runtime.match.yaml \
  --log-dir logs \
  --supervised-physical-stop-ready
```

以后可直接复用日志；`--speed-scale 0.5` 会把速度减半、时间加倍，轮行程保持不变：

```bash
rescue-vision-teach-replay \
  --config configs/runtime.match.yaml \
  --replay logs/teach_replay_YYYYmmdd_HHMMSS_ffffff.jsonl \
  --speed-scale 0.5 \
  --use-gyro \
  --supervised-physical-stop-ready
```

日志会绑定编码器每转计数、左右轮半径和陀螺仪方向；当前配置不匹配、编码器质量无效、
采样溢出、设备时间倒退或派生轮速超过配置上限时，程序在电机动作前拒绝回放。
`--no-use-gyro` 是默认行为，只按编码器差分开环回放；`--use-gyro` 会积分日志与回放现场的
Z 轴角速度，用相对航向误差对左右轮作有界差速修正，修正仍受运行配置的角速度和单轮速度
上限约束。日志中的零散无效 IMU 样本会被明确计数并跳过；回放现场短暂无效时暂停
航向修正并重新建立积分基线，连续不可用超过 200 ms 或设备时间不递增才软刹车。地面打滑、
零偏变化、人工推动速度尖峰、电机死区和控制器加速度限制仍会
造成路径误差，该入口不能代替完整定位或无人监督运行。

## `rescue-vision-gripper-width` 使用方法

该入口在近场自动选择 1～3 个绿色/黑色物资，或单个橙色目标，执行「选择当前可达目标 → 静止复核
→ 张爪 → 编码器定距前进 → 合爪 → 完成」。正式 `match` 在 450 mm 近场交接后复用
同一状态机，并按运输趟次把首轮策略限制为单个绿色物资；最近绿色的前进走廊被
蓝色危险/橙色/黑色目标阻挡时先尝试其它安全绿色候选，没有合法抓取方案才进入局部解团。正式流程远场对准和接近保持闭爪，
进入近场后才按计划的实际舵机映射张开；本独立入口不处理运输或交付。
完成仅表示合爪动作指令提交，`capture_confirmed=False`；不等待固定舵机行程。
近场编码器定距的最后 50 mm 按
`match.pickup_terminal_speed_gain_s_inv × 剩余距离` 收速；默认增益 `1.0 s^-1`，
最低目标速度为 `0.005 m/s`。该字段也用于正式流程进入近场前的精细接近。

```bash
rescue-vision-gripper-width \
  --config configs/runtime.match.yaml \
  --supervised-physical-stop-ready \
  --local-preview \
  --log-dir logs/near_field
```

合爪后底盘保持静止，夹爪保持最后角度，不自动掉头、不搜索下一组。`--once` 在完成后
退出；普通模式等待 `q`、`Esc` 或 `Ctrl+C`。停稳后复核帧数只从 YAML 的
`near_field_grasp.confirmation_frames` 读取，正式配置为 1。旧 CLI 的 `--clearance-mm`、
`--min-mask-pixels` 已迁入 `near_field_grasp.clearance_mm`、
`min_mask_pixels`；不保留第二套参数来源。`--log-dir` 指定按分钟命名的
`gripper_width_YYYYmmdd_HHMM.log` 目录，默认是当前目录下的 `logs`；日志同时保留在终端。

准备线程在候选几何状态变化时立即记录 `grasp_candidate`，稳定状态最多每秒汇总一次，包含 `track_id`、类别、帧号、
采集时间、是否可选、`x0_mm`、`x1_mm`、`depth_mm`、`k0_x_mm`、`opening_mm`、
`target_final_x_mm`（贪心补夹时使用 `greedy_target_final_x_mm` 的实际生效值）、`corridor_start_x_mm`、`corridor_end_x_mm`、
`corridor_half_width_mm`、`forward_distance_mm`、对准角和拒绝原因。`x0_mm`、`x1_mm`、
`depth_mm` 仅用于诊断优先颜色掩码或 bbox 底边形成的纵向投影，不再表示目标自身的
硬容纳门禁；缺少 `GroundProjector` 时几何字段为 `none`。

### 选组与试验几何

配置权威为 `near_field_grasp`，近场半径是单次实际收拢的接管条件，不是补夹的全场发现半径；
正式 match 可按现场标定调整，最多 3 个物资。远场补夹目标先沿正常入口接近，进入该半径后
再由近场收拢接管。
为限制后台枚举量，最多从最近 12 个可选物资建立组合（可配置为不超过 20 个）；
其余所有检测仍参加障碍检查或顺带纳入，不会因候选截断而被忽略。

单目标测量优先通过唯一 `GroundProjector` 投影 ROI 颜色掩码；颜色不足或歧义时使用
bbox 底边横向边界，并包含模型 K0 或 bbox 底边中点兜底。整组宽度取
候选包络最左至最右边界的跨度，包含空隙。近场先在当前朝向计算左右边界、独立开度、真实
前进行程和扫掠走廊。普通偏侧可直接抓，单侧所需开度接近极限时以
`near_field_grasp.side_turn_opening_margin_deg` 决定是否优先朝目标组转一次。
默认总开口余量 4 mm；左爪尖位置为
`max(左爪最大内收位置, y1 + clearance_mm/2)`，右爪尖位置为
`min(右爪最大内收位置, y0 - clearance_mm/2)`，开口宽度是两个实际爪尖位置之差。
物块完全偏在一侧时，另一只爪只需覆盖它，不要求精确贴边；两侧分别反解舵机角度。
内收角来自 `motion.gripper.max_inward_angle_deg`，正式配置默认5°，设置0°可限制到闭爪零位。
几何反解后，每侧按 `near_field_grasp.extra_open_deg` 再向外张开至多 7°（默认），
左右各自受标定全开端点限制。计划开口、完整扫掠和诊断均使用加偏置后的实际爪尖位置。任一侧边界
超过安全舵机行程时直接淘汰，不截断，也不通过超出真实边界的开度伪造可抓候选。必要转角
由 IMU 闭环执行一次有界粗转，停稳后用当前几何确认机械可达和全路径。同一抓取任务用过一次转向后，
`MatchSequence.near_field_policy` 通过 `allow_alignment=False` 请求准备线程只检查当前朝向；
独立收拢入口也按本次动作是否转过设置该字段。没有新计划
时不会持续按上一帧视觉角旋转，`alignment_continue_max_age_ms` 只作为无运动历史时的短
动作上限。
近场粗转现在按 IMU 剩余转角收速，复用相对动作的延迟/制动角速度上限，减少
转够角度才高速刹停造成的过冲和第二次等图。`GripperWidthPickupSequence` 的
`alignment_motion_profile` 由生产装配传入 `config.motion.action_profile`（减速度已从 motion 全局解析）；角减速度单位
rad/s²、命令刷新/执行响应单位 s，遥测年龄由样本的主机单调 ns 计算。进入
`near_field_grasp.fine_alignment_zone_rad` 后使用该模块现有精细轮速下限，避免全程
抬升粗转轮速；结束仍按真实转角与连续停稳后的当前几何确认。独立 gripper-width、
match 和策略入口复用此动作控制。使用 `configs/runtime.match.yaml`，采集与发布保留单调 ns，资源沿用原生命周期。真机收益未验证。
候选通过后立即制动；
转向结束先在 `stationary_wait_timeout_ms` 内等待编码器/IMU物理停稳，连续达到
`stationary_confirm_ms` 后才启动 `alignment_timeout_ms` 首帧/异步提交窗口。
采集时间必须晚于停稳确认时刻；这一张当前帧重新执行原始包络、危险、走廊和静态路径门禁，通过后直接
开爪。已确认且当前可达的方案优先提交，之前的转向次数与旧观察截止时间不再否决提交。
正式抓取的选目标→对准、对准→接近和近场交接已取消固定动作间隔；
真实停稳后的首个有效确认方案返回，即在当前控制周期提交开爪。
真实运动、无效遥测、停车前旧图和当前危险仍拒绝提交；停稳失败或首帧失联会有界退出。选不出方案的空等由
`no_plan_wait_ms` 单独限制；正式配置
`confirmation_frames=1`，不再执行额外中心确认。停车视野中经tracker去重、类别和地面几何
可用的黑绿彼此不受框重叠限制，首帧即可形成组合；含伤员的独立确认仍用IoU阈值0.20。
颜色不足或歧义不影响类别、候选资格和确认进度；模型类别始终是类别权威，明确蓝色危险
仍按危险路径处理。

### 正式流程抓取与恢复

`MatchSequence` 持有跨搜索、接近、稳定规划、解团和再抓取的 `GraspTask`。
解团是当前物理抓取任务的恢复动作，前推、后退分别停稳后接回该任务；执行次序、规则与时间预算统一见
[正式流程设计](../../../docs/正式流程设计.md#抓取任务与动作顺序)。
抓取受阻恢复按空行程和接触后预留距离规划普通前推，首选行程受阻时可缩短到有效接触。
计算规则见[解团恢复](../../../docs/正式流程设计.md#解团恢复与重新抓取)。后台调用
`plan_breakup(..., approach=False, compensate_contact_gap=True)`，`BreakupPlan.forward_distance_mm`
为已检查、冻结的最终总行程（mm），日志以 `contact_gap_mm` 记录接触前的估算行程。
后台上下文额外携带可用的实测安全区边线，沿用采集位姿和现有观测有效期。
动作层在抓取和解团前推期间用最新边线复核，解团收速使用实测轮速和响应延迟。

编码器/IMU 确认前推停稳后，普通解团按独立的 `breakup_backward_distance_m` 闭爪后退，再确认停稳并重新观察。
前后退速度上限均读取 `breakup_forward_speed_m_s`，完整前后退路径在规划时统一检查。
`grasp_task.marked_targets` 持有团内得分物块
的类别、最后实测 `FieldPoint`、采集时间（ns）与可选主 tracker ID；采集位姿补偿与唯一关联
在解团期间持续更新，前后退停稳后以新观测交接同一物块。预览只高亮同帧关联框，日志保留标记及年龄。
补夹先用当前可执行的绿/黑组合；交接先验只参与排序，不强制保留原成员。
没有直接抓取方案时，`grasp_recovery_context()` 向同一后台准备器提供闭爪解团输入，
复用普通解团的接触、路径和编码器/IMU执行链，全程闭爪且保留已有载荷。
前后退停稳以 `greedy_breakup_complete_replan_supplies` 开启自由选组，按剩余容量抓取，
不等待原瞄准点/ID，也不续期 `GraspTask.deadline_ns` 或本趟扫描进度；
已提交前推先完成制动停稳，再按原截止决定重抓或返程。无方案仍有界扫描/返程。
生产入口使用 `configs/runtime.match.yaml`，行程取值与旧 YAML 行为见[解团参数](../config/README.md#解团参数)。
`FieldPoint`、采集/结果/准备时间（单调 ns）沿用原契约；真机带载解团和时延未验证。
单绿运输联调不开放解团。

### D1 twist

生产入口仍为 `configs/runtime.match.yaml` / `MatchSequence.step()`；
`match.twist_enabled: false` 默认关闭。开启后，D1 停稳/观察/校准后且 D2 直行尚未启动时，
前方当前帧物块可接管为 `MatchState.TWIST`，执行左轮1 rad、右轮2 rad、左轮1 rad。
`MatchDecision.wheel_speeds_m_s` 下发主动轮速度和另一轮零速，闭爪保持本趟载荷。
完成或有界失败返回 D1 校准，同趟不再触发 twist/门前横移；退区结束后重置。
触发范围、危险和边界检查的权威见[正式流程设计](../../../docs/正式流程设计.md#d1-twist动作)，
开关与全局速度用法见[配置说明](../config/README.md#d1-twist开关)。

`MatchSequence.observe_wheel_odometry(left_distance_m=..., right_distance_m=...)` 现为正式、NB
共用入口；生产循环在每个遥测样本经既有 `EncoderTravelTracker.submit()` 后提交左右累计
轮里程，单位m。控制轮询同时传真实左右轮速，`observe_grasp_motion()` 提供编码器/IMU连续停稳
证据；这两个入口不打开硬件，资源生命周期仍由 `match_runtime.py` 管理。
动作不等待每轮新图；采集、发布和控制时间保持主机单调ns，不改旧图采集时间。
日志 `twist:` / `twist_wait:` 含轮段进度、采集年龄、静止起点、动作年龄、原因和固定截止。
真机转角、控制周期、端到端时延和带载净空未验证。

### 实验性门前清障

`match.gate_clearance.enabled` 控制夹取后、投放前的门前路线。正式 `match`、`match_nb`、
策略运行配置已设为 `true`；`runtime.example.yaml` 保持关闭。只有到达 D1、
单帧两角点视觉校准成功且 D2 直线尚未开始时才检查。当前帧 K0 场地点在己方物资区
门前检出橙色、伤员区门前检出绿色/黑色，或任一分区门前检出蓝色时触发。
`front_edge_inset_mm`、`front_depth_mm`、`lateral_inset_mm` 定义门前触发条带。

触发后先等编码器/IMU证明真实停稳。红方绿/黑从 D1 到 `(-450, 1022.5) mm`，橙色到
`(450, 1022.5) mm`；蓝方绕场地原点中心对称。绿/黑转到 `0°`、橙色转到 `180°`，闭爪前进
900 mm、倒退 600 mm，再转到己方安全区方向（红方 `90°`，蓝方 `-90°`）。随后交给正常
D2 投递状态机张爪、对准，确认底盘停稳后闭爪完成，按 `safe_zone_d2_to_final_keep_closed` 选择全程闭爪或原半开及延迟全开的推进流程，以 `safe_zone_d2_to_final_speed_m_s` 按 `safe_zone_d2_to_final_duration_s` 配置时长前进（默认1.1秒）；完成后
切到平行夹爪并复用正常 `safe_zone_exit_distance_m` / `return_backup_speed_m_s` 倒车与停稳流程，
作为一次有效运输计数。

横移期间持续检查当前危险目标，并在移交正式 D2 投递前检查 200 mm 推入线段；如果推移包络
可能进入任一安全区或越出场界，则放弃清障路线并从当前位置恢复普通安全区运输。
`attempt_timeout_s` 从触发起限制门前横移，
到倒车完成并移交正式 D2 投递为止；之后由正式投递状态机完成推入和退出。动作日志以
`gate_clearance:` 开头。软件动作链已启用，但固定路线、D2 推入距离及真车效果仍待验收。

选择器依次把不同物资作为最远 X 锚点，分别生成不同长度的扫掠走廊；橙色目标不参与
多成员组合，只生成单目标计划。每个走廊会把实际进入其中的合法物资闭包纳入。通过
危险、容量、开口和边界硬门禁后，先最大化成员数量，再按配置权重比较净空、行程和对准角。
前进行程先按对准后最前成员 K0 和普通/补夹/橙色配置终点计算，单绿/单黑仍消费各自缩放与额外40 mm（本次较原20 mm再加20 mm）。
单橙配置K0终点现为88.8 mm，较原实体检查后的约108.8 mm再前进约20 mm。
随后逐成员以底面K0、配置实体外接半径、闭爪尖端及 `clearance_mm` 计算必要揽入行程，取最大值。
`CandidateGeometry.target_final_x_mm` 记录最终有效终点，扫掠和执行使用同一完整行程。
计划与已有载荷合计单块时按正式配置的90%近场占据立即关爪、制动；多块及带载补夹须按类别凑齐已分离且达到90%的轮廓，同样立即关爪、制动；未触发则定距停稳后关爪；
已检查的几何终点为推进上限，额外物块仍参加危险与路径检查。
生产入口仍使用 `configs/runtime.match.yaml` 和同一 `GraspPreparationWorker` / `GripperWidthPickupSequence`，
不新增设备或线程，采集/发布时间保持单调ns语义，现有资源关闭方式不变。
配置语义见[近场收拢配置](../config/README.md#近场收拢试验配置)，
证据见[20:20诊断](../../../docs/match2020夹取偏浅诊断.md)。真机深度和抓获未验证。
橙色不使用
上表面颜色投影的最近端加跨度（`x0 + d`）：颜色掩码的纵向拉长不是真实前进深度，
可靠底面中心 K0 才是权威。这允许目标在揽入过程中相互滑动/转动；
`max_forward_distance_mm` 仍限制底盘动作时长。危险检查使用单个矩形走廊，纵向范围为
`[corridor_start_x_mm, max(left_tip.x, right_tip.x, corridor_start_x_mm) + forward_distance]`，
即前端包含按实际开口反解出的夹爪末端前伸距离；横向范围为
`[right_tip_y - corridor_lateral_margin_mm, left_tip_y + corridor_lateral_margin_mm]`。
`grasp_candidate` 诊断的 `corridor_end_x_mm` 与执行走廊共用同一公式。走廊只覆盖夹爪
张开宽度将要扫过的区域，不再覆盖车体或夹臂的历史全扫掠包络。

伤员/危险邻物保留目标 K0 周围 10 mm 检查，黑绿彼此贴靠可直接成组。蓝色仍按实际扫掠走廊判定——仅检查 K0
是否进入夹爪开口将要扫过的矩形；没有其它安全方案时正式路由进入解团。
明显前后错开的目标不触发邻物门禁。纯绿黑目标在通过路径、开度和本趟容量检查时，允许最多
三个成员的多目标计划。

蓝色危险目标 K0 进入走廊时直接拒绝，不能用评分抵消；不再按实体半径或完整物体轮廓扩大
扫掠阻挡范围。四类目标缺失模型 K0 时统一使用 bbox 底边中点，因此走廊判断
仍有明确地面锚点；橙色只能
作为单目标计划，不能作为额外成员加入绿黑组合。伤员/危险邻物位于目标地面中心周围 10 mm 内时拒绝，黑绿彼此不受此门禁限制；其它
目标未观测或没有当前地面点时不无条件推定其位于禁区。扫掠门禁只判断目标 K0，完整物体
外轮廓不扩大阻挡范围；额外绿黑的 K0 落入走廊时加入组合并
重新检查数量和横向开口；蓝色危险目标只在静止规划阶段影响选组。最终确认通过并提交计划后
不再用运动中的检测重检走廊。规划停车后的近场走廊门禁只使用当前帧 K0 或 bbox 底边
中点地面点；已经
失观的历史轨迹不参与该走廊阻挡，避免侧方静态目标的历史膨胀包络制造幽灵障碍。全局
tracker 仍保留短时历史，明确危险证据也继续在轨迹存续期内保留，但二者不替代近场停车
窗口所需的当前空间证据。

橙色从候选生成阶段起只形成单目标方案；绿/黑只彼此组合。橙色落入绿黑走廊、或绿黑落入
橙色走廊时都只作为阻挡物，不能顺带加入另一类方案。远场 handoff prior 只唯一匹配关联门限内
K0 最近的局部目标；首轮单绿优先合法交接目标，也可选择其它合法单绿。一般阶段在通过
容量、机械开度和 K0 扫掠检查的组合中，依次优先成员数量、黑色数量、规则总分、单橙优先级、
交接匹配及净空/行程/对准代价。绿黑并列可共同收拢时优先多抓，橙色仍严格单独转运。
补夹阶段的 handoff prior 则是锁定入口目标：全场绿/黑候选按机器人地面距离优先，目标确认
后不因新出现的更近目标改选；锁定目标失观或本次动作明确失败后才接管下一个候选，并重新走同一对准、接近
和近场确认链。

| 次级特征 | 默认权重 | 特征值 |
| --- | ---: | --- |
| 单橙优先 | 0.55 | 单橙为 1，其余为 0 |
| 数量 | 0.10 | 数量 / 3 |
| 净空 | 0.15 | 扣除余量后的最小净空 / 100 mm，上限 1；无邻近障碍取 1 |
| 距离 | 0.12 | `1 − 行程 / 最大行程`，截断至 `[0,1]` |
| 对准 | 0.08 | `1 − |转角| / (π/2)`，截断至 `[0,1]` |

### 可复用接口、时间与生命周期

`measure_target_envelope()` 输出单目标 `TargetGroundEnvelope`，不做居中或规则选择。
`NearFieldGraspSelector.select()` 输入带 tracker ID 的目标和可选的
`NearFieldGraspPolicy`，输出 `GraspSelection`，包含
可选 `NearFieldGraspPlan` 和拒绝原因。计划包含成员、帧号、采集时间、对准点、组合边界、
开口/最大开口、舵机角度、行程、评分分项和动作区域。所有地面点为机器人系 `GroundPoint`，
单位 mm；时间为相机与应用共用的单调时钟 ns。`bounds` 是计划对准后的机器人系，
`regions` 是该计划采集帧的机器人系，不能当作场地坐标。

正式 match 对伤员/危险邻物检查目标 K0 周围 10 mm，黑绿之间允许贴靠组合；路径仍独立
检查前进走廊、场界和安全区。当前帧没有橙色证据时直接选择黑绿候选；新帧重新看到橙色时
恢复橙色优先，非独立橙色走短距离瞄准轻撞解团。后续转运、补夹及独立单绿运输入口保持原策略。

`GraspPreparationSession` 串行处理固定场景；首次合法选组自动持有核心并计入当前帧，
消费者无须回传锁组后追要另一帧。`locked_ids` 可约束已经冻结的核心，省略时沿用准备器
持有的核心；更换任务或恢复后的新场景由 worker 的 `begin(session_id)` 隔离旧结果；普通抓取转角后的采集仍由连续静止证据校验。
核心短暂出视野后按当前同类目标重关联，距离只用于择近，不以旧 ID 或固定位置差拒绝。
黑绿多块组允许当前成员在黑/绿之间变化，使用当前模型类别重建完整方案；橙色仍单独转运。
同类缺少当前 K0、危险侵入、不可达或不合法路径仍不能提交，旧确认计数不替代当前几何。
`GraspPreparation.action` 返回 `grasp`、`motion`、`recovery`、`observe` 或 `exit`。
正式受阻场景可传 `recovery_context=sequence.grasp_recovery_context(snapshot)`，
在同一后台请求中调用 `breakup_planner.py`；独立近场入口不提供恢复能力。

采集时间不改写。硬件循环先用真实编码器/IMU更新 `StationaryMotionEvidence`，
再检查 `near_field_observation_window_open(now_ns)` 和 `grasp_scene_capture_valid(snapshot, now_ns)`。
使用 `latest_snapshot()` 保留迟到结果，不用通用流的采集年龄提前过滤静止计划。
连续静止场景可容纳超过800 ms的处理延迟，但采集年龄仍受提交预算限制、结果发布后的
失联年龄受通用观测上限约束，真实运动、遥测无效或更新的危险/核心缺失仍阻止提交。
静止判定使用进入阈值、退出阈值和持续运动确认时长；一次小角速度或编码器量化抖动只在
pending 期间关闭采集门，不重写已有静止起点。`stationary_reason` 区分编码器运动、旋转、
无效传感器、重复设备样本、遥测断档和当前运动确认状态。
完整时间与失败语义见[正式流程设计](../../../docs/正式流程设计.md#延迟预算和旁路)。

生产装配见 `gripper_width._run()` 和 `match_runtime._run_hardware()`：从
`configs/runtime.match.yaml` 构造唯一几何对象、
`GraspTargetTracker(config.tracking.build_tracker(), projector, config.near_field_grasp)`、
`NearFieldGraspSelector` 和 `GraspPreparationSession`。后两者不打开硬件。准备器放在
单个后台线程串行调用 `update(snapshot, locked_ids=..., handoff_prior=...,
excluded_observation_indices=..., recovery_context=...)`。正式 match 解团退稳后立即开启近场准备，
标记成员作为 `handoff_prior` 参与排序。负责运动的 `MatchSequence` 继续校验新图采集时刻及当前路径。
索引只改变候选资格，完整观测仍保留在 `targets`，
因此已携带/已交付物资和蓝色危险仍参加扫掠障碍检查。索引在同帧去重和锁定 ID
空间映射后仍绑定对应物理观测。
队列只保留最新一帧。全候选诊断独立线程使用一个最新结果槽，最多每秒计算一次；
退出上下文时唤醒并回收准备/诊断线程。正式流程还会校验准备结果的近场会话 ID，迟到结果不会跨运输轮次
驱动动作。运动层在自己的循环调用
`GripperWidthPickupSequence.step(now_ns, preparation, cumulative_distance_m=..., heading_rad=...)`，将返回的
速度/角度意图交给已装配的控制器。构造 `GripperWidthPickupSequence` 还需注入
`target_geometry=config.perception.target_ground_geometry`；`opening_retreat_distance_m` 取运行配置，
`opening_retreat_clearance_mm` 取 `config.near_field_grasp.clearance_mm`。
制动预测 `deceleration_m_s2` 取 `near_field_grasp.braking_deceleration_m_s2` 与
`motion.max_linear_deceleration_m_s2` 的较小值；正式、策略及独立收拢入口共用，
默认0.5 m/s²，字段及调参关系见[配置说明](../config/README.md#近场制动预测减速度)。
`step(..., opening_retreat_path_clear=...)` 由任务层校验后退路径；返回闭爪后退意图，
不创建相机、UART 或控制线程。坐标使用机器人地面 mm，所有采集/发布/控制时刻仍为单调 ns。
`OPENING_RETREAT` 和 `OPENING_RETREAT_STOP` 完成定距和真实停稳后释放原执行计划，
重用准备线程消费停稳后采集的几何；旧帧不能直接张爪。详细配置见
[张爪前避让](../config/README.md#张爪前避让)。`GripperWidthPickupResult` 返回成员 ID/类别、完成时间、
最终舵机命令及未确认收拢标志；旧单目标 `GripperWidthPickupPlan` 已替换为多目标计划。

开爪提交时冻结唯一确认窗口形成的执行计划，不再把运动中的目标检测送入走廊或成员包络复核，
因此运动模糊、颜色证据不足或目标遮挡不会单独打断已提交动作。编码器仍按动作计划定距，
并保留关键里程计不可用、编码器方向错误和持续无前进进度时的退出保护；明确急停、硬件
健康故障和进程异常仍走软刹车路径。张爪与前进同时开始，期间消费独立近场结果，计划及已有载荷满足入爪判据即锁存关爪和制动；否则在已检查行程内按冻结
计划前进。动作退出后必须用退出之后采集的新证据重新选组，不能直接
重放旧计划。
正常抓取张爪与已检查的前进同周期下发；单块、多块及补夹近场视觉触发时立即关爪、制动，未触发视觉时终点停稳后关爪。
真实停稳即发布 `GripperWidthPickupResult(capture_confirmed=False)` 并交接运输/补夹扫描，不等舵机计时或首帧。
普通 D2 在到点全开、转向红方 +90°／蓝方 −90°并停稳后闭爪，等待 `motion.gripper.full_travel_time_s`。
正式配置已开启 `match.safe_zone_d2_to_final_keep_closed`。随后直接闭爪推进，推进和制动期间保持闭爪，真实停稳后切到平行夹爪倒车退区。
该开关关闭时，下发 transport 半开、仅间隔10 ms开始前推，再按 `match.safe_zone_d2_to_final_open_delay_s` 延迟全开。
D3仍使用原半开推进和半开退出。开关用法见[配置说明](../config/README.md#d2-闭爪推进开关)。
该时间只改变爪姿，不改变前推截止、速度或制动，也不等待半开/全开机械行程或 `match.action_settle_time_s`。
半开角度复用 `motion.gripper.transport_left_angle_deg` / `transport_right_angle_deg`，全开复用 `open_left_angle_deg` / `open_right_angle_deg`，全开触发后推进及制动停稳期间保持全开；
延迟参数及超出前推/退区时刻的行为见[配置说明](../config/README.md#d2推进后的全开爪延迟)。
D2 张爪指令提交后固定保持零速100 ms，再转向对准；该等待独立于
`match.action_settle_time_s` 和舵机全行程配置，从提交时刻按主机单调 ns 计时，无新图也能到期推进。
张爪推送联调入口复用同一推进时序并保持张爪，运动意图的轮速下限与轮级命令原样传给共用控制层。
`completed_timestamp_ns` 为合爪动作提交的主机单调 ns，表示动作提交完成，不代表机械抓获。
近场复核只消费该时刻加 `motion.gripper.full_travel_time_s` 之后采集的有效图；
这一采集下界只排除机械开合过程中的旧图，后续载荷、半夹和违规检查在运动中进行。
短杠及主相机爪内固定区域已删除；近场爪内违规复用任务层误夹恢复。
只有连续三张有效合爪后新帧确认闭合区域为空，才清空本趟载荷并重新进入抓取搜索；
重复帧不计数，重新看到爪内目标（包括数量未分离）或证据失效时清零。
正在进行的补夹扫描、对准、接近和收拢拥有动作优先权，不累计空爪重选确认；
补夹结束后恢复三帧复核，明确危险、混夹和超量仍按原规则处理。
`confirm_observed_cargo(now_ns, observation, first_delivery=..., capacity=...)` 只更新实际载荷证据，
可靠可分且规则合法才置 `capture_confirmed=True` 与 `observed_count_resolved=True`，
结果 `observed_classes` 为全爪实际组合（含原载荷）。未确认结果不改变既有任务，
不增加运输/补夹门禁；计划成员数不冒充观测数。
正式流程用它替代计划累计数量及目的分区，容量满即返程；计划成员ID/类别仍单独保留。
结果时间为合爪动作提交时刻，额外物块不伪造ID。
新增近场机会补夹触发：合爪后确认全爪有 1～2 个绿/黑且计数可分时，仅D1校准之前运输途中可接管
现有补夹链。原有触发、270° 扫描、选组、开度、终点和失败退出保持；新机会不重复空场扫描。
三件计划未夹够后的再次补夹使用全场绿黑合计余量检查缺口；其他补夹保持原资格。[触发与边界](../../../docs/正式流程设计.md#补夹和运输边界)、
[库存 YAML 参数](../config/README.md#机会补夹配置)分别是行为和配置权威。
`load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 不打开硬件；
NB 及策略正式阶段继承，单绿运输仍禁用。`match_runtime` 管理双相机/线程的开启和释放；
近场为 `raw_pixel`，规划仍用 `GroundPoint`/`FieldPoint`，采集与发布保留单调 ns。
`near_field_grasp.entry_confirmation_enabled` 默认 `true`，`entry_min_inside_fraction` 默认0.60，正式match显式配置0.90。
两者装配到 `GripperWidthPickupSequence`；计划及已有载荷合计一块时，正式match中同类轮廓90%入闭爪包络即关爪、制动，
无需数量、实例质量或参考面积计数确认。多块及带载补夹按类别凑齐已有载荷和计划数量，
每个独立轮廓占据达到门限即同周期关爪、制动；不等多帧投票，不用面积把一个轮廓估成多件。
看不清数量或占据不足时继续定距，终点停稳关爪；不需要主相机新图。
几何行程仍是已检查的最大行程；到终点停稳即闭爪并交接任务，实际载荷在运动中复核。
合爪后仍消费原图载荷、危险、违规、半夹和空爪证据，当前近场profile的完整入爪判定同步使用90%占据；
图像采集下界、资源生命周期及坐标不变。自定义配置将显式 `false` 改为 `true` 并重启。
详见[开关配置](../config/README.md#关爪前近场入爪确认开关)。
`rx_degraded` 只保留在日志诊断中。

`GraspPreparation` 的 `confirmation_progress`、计划的 `capture_timestamp_ns` 和
`prepared_timestamp_ns` 分别用于确认进度、计划年龄和准备结果年龄，
`result_timestamp_ns` 保留推理结果的真实完成时刻；
两种年龄均来自单调时钟，不能由控制循环改写。

相机/推理、规划、预览和有界终端日志均在旁路。GUI 或日志失败被报告并隔离；规划或感知
不可用时由动作层根据剩余有效证据决定退出当前动作；运行会话按下文契约恢复。
正常完成或明确结束时先软刹车，再结束准备线程、相机、UART 并恢复信号处理器，
夹爪保持最后一次显式命令。预览标记成员 ID、禁止卷入目标、
动作包络、开口、最大开口和评分；不代表已经验证无碰撞。

运行前必须检查相机标定、TensorRT 模型、UART、双舵机安全端点、里程计和轮距。
4 mm 总开口余量、普通/贪心的 `target_final_x_mm` 与 `greedy_target_final_x_mm`、
`corridor_start_x_mm` 和 10 mm 横向走廊余量都是
试验初值。掩码含离地表面、真实夹臂厚度、车头形状、目标滑动和有效前进行程尚未实测
验证，不能用这些近似几何证明真实抓取安全。实物收拢效果、真机控制响应时间、夹持成功率、
解团效果、危险类表现和目标设备延迟均为**未验证**；验收步骤见 `manual_tests/README.md`
的近场收拢章节。

两个正式流程入口继续使用显式的物理急停和全程监督确认；当前固件已删除通信看门狗。
正常完成和信号进入软刹车及资源释放路径；运行故障
按下文的控制恢复契约处理，旁路故障隔离上报。

正式流程的可选训练集采集由 `match_runtime` 装配 `MatchDatasetCapture`，使用
`configs/runtime.match.yaml` 顶层 `match_capture` 配置采集参数。命令行添加
`--capture-dataset` 才启用，不传则关闭；PA11 或 Enter 放行后提交
同帧未叠加去畸变图和模型结果，采集时刻遥测决定是否保存。资源随比赛退出关闭，
采集异常独立上报，不改变 `MatchSequence`。完整配置、格式和复核流程见
[采集手册](../../../docs/数据采集工具使用.md#match-流程中的可选预标注采集)。
`--capture-near-dataset` 单独开启近场原图 JPEG 采集，使用 `near_camera` 帧源和
`match_capture.output_dir`，固定每 2 秒一张，不按车速或遥测筛选；
定时采集不加载主相机标定、不额外推理、不生成 JSON，默认关闭。
同时自动启用全部误夹事件的同帧原图、标记图和证据 JSON 留证，不受 2 秒间隔限制；
微退复核前的初判也保存。文件名含 `misgrasp_原因类别`，证据写入日志对应的 `misgrasp/`，
不提供日志流时写入 `output/<运行标识>/misgrasp/`；完整格式见下文误夹留证说明。
`NearCameraCapture` 在后台读取最新帧，放行前采集的帧不写入；退出释放相机和写盘线程。
两路可同时启用，近场输出目录加 `_near` 后缀，完整命令和时间语义见同一采集手册。

正式 `rescue-vision-match` 的 `--capture-raw-dataset` 保存主相机去畸变前原图 JPEG，
复用同一相机帧源及 `match_capture` 后台写盘；默认关闭，可与上述两种采集并用。
`CameraPerceptionPump(retain_raw_frame=True)` 在准备前保留最新只读输入，
`latest_raw_frame()` 非阻塞返回原始帧号、采集单调 ns 时间和 `raw_pixel`；
默认不保留，停止时清空。放行后提交，异常独立上报，退出关闭写盘线程；
输出目录加 `_raw`，不生成标注、不增加推理或渲染。详见
[主相机原图采集](../../../docs/数据采集工具使用.md#主相机原图对照采集)。

## `rescue-vision-match` 使用方法

先确认 `configs/runtime.match.yaml` 已按当前车辆填写，并满足以下装配条件：

- `match.enabled: true`；
- `motion`、`motion.odometry` 和 `motion.gripper` 已启用并完成机械标定；
- `geometry.ground_mapping_enabled: true` 且地面标定与当前相机分辨率匹配；
- `tensorrt.enabled: true`，引擎及 manifest 匹配设备上的 TensorRT 版本；
- `remote.enabled: true` 时使用 `role: server` 与 `access_mode: observe_only`。

主路预览/图传默认绘制框、类别和关键点，不叠加HSV掩码；几何观测仍保留完整掩码。
只有`--local-preview`或健康连接的远程perception客户端触发主路绘图。
仅开启远程监听、`--near-preview`或各数据集采集不会启动主路渲染；远程失联/图传失败
会撤销图像需求并继续由旁路健康检查报告。本地预览仍可独立显示，运动层继续消费感知。
动态启停、调试API和资源/时间语义见[感知渲染约定](../perception/README.md#配置与装配)。
重启生效，CLI/YAML无迁移，Pi性能及GUI/TCP实测未验证。

在仓库根目录安装后运行：

```bash
python -m pip install -e '.[dev]'

rescue-vision-match \
  --config configs/runtime.match.yaml \
  --start-area 2 \
  --team-color red \
  --local-preview \
  --log-dir logs
```

参数含义如下：

| 参数 | 作用 |
| --- | --- |
| `--capture-dataset` | 启用后台训练集采集；YAML `match_capture` 仅配置输出目录、频率和速度阈值 |
| `--capture-raw-dataset` | 保存同一主相机去畸变前原图 JPEG；复用 `match_capture`，输出目录加 `_raw` |
| `--capture-near-dataset` | 每 2 秒后台保存近场原图 JPEG，并自动保存全部误夹事件证据，文件名标明误夹原因；定时采集目录复用 `match_capture.output_dir` |
| `--near-preview` | 在同一后台 GUI 线程显示近场四类外观轮廓与夹爪尖端；需要 YAML `near_camera`，可与主路 `--local-preview` 同用 |
| `--near-preview-profile PATH` | 近场原图检测参数，默认 `configs/near_camera.white_board.yaml`；不复制运行配置中的相机设置 |
| `--near-empty-reference PATH` | HSV 模式下覆盖近场 profile 的固定空爪参考；省略时读取 profile 的 `empty_reference_path` |
| `--config PATH` | 正式流程 YAML，默认 `configs/runtime.match.yaml` |
| `--team-color {red,blue}` | 覆盖 YAML `world.team_color`；省略时读取 YAML。切换红蓝方时将物资/伤员运输终点绕场地原点中心对称变换；起点位姿保持由 `--start-area` 选择 |
| `--start-area {1,2,3,4}` | 启动区域；依次为地图左上、右上、左下、右下；省略时读取 `match.start_area`。初始位置、航向和融合不确定度直接读取 YAML `match.start_poses`；红蓝方及安全区路线由独立 YAML 字段配置 |
| `--local-preview` | 打开本地 OpenCV 预览，显示最新感知帧、状态、动作原因及左下角四类场上余量估计；按 `Q`/`Esc` 退出 |
| `--log-dir PATH` | 按时间写入流程日志和 D2 遥测，默认 `logs/`；传入 `--log-dir /dev/null` 不适用，需使用有效目录 |

正式match省略 `--config` 和 `--near-preview-profile` 时分别使用
`configs/runtime.match.yaml` 和 `configs/near_camera.white_board.yaml`，可直接运行
`rescue-vision-match --team-color red --start-area 2`。
共享match装配不再接收急停监督确认参数；准备期预检通过后仍等待PA11或Enter发车。
原有三个CLI参数已删除，旧命令须移除；图传质量和最小发送间隔改读
[`remote.jpeg_quality` / `remote.observer_image_interval_s`](../config/README.md#比赛观察图传)。

正式及精简 match 通过运行 YAML 的 `near_detection.mode` 选择 HSV 或近场接缝模型。
两者都在独立最新帧线程发布原图坐标的观测，预览和抓取控制消费同一结果。模型资产在启动时加载，
退出时先停检测线程，再释放引擎。用法见[正式 match 近场检测模式](../config/README.md#正式-match-近场检测模式)。

`--team-color` 同样适用于 NB、策略和 `grab-transport` 入口。覆盖在创建状态机、
定位器和远程观察发布器前完成，所有消费者使用同一份生效配置；不改写 YAML 文件。
切换颜色不会改动静态场地图、四区起点或开场动作，也不增加硬件资源或线程。
启动日志中的 `team_color` 为本次生效颜色；比赛计时从 PA11 或 Enter 放行开始。

`--near-preview` 只增加显示旁路，默认关闭，不改变主相机任务类别、几何和抓取终点。
近场参数、空爪参考、原图时间/坐标语义及相机/GUI 生命周期见
[match 近场检测预览](../../../docs/近场相机识别验收.md#match-运行中显示近场检测)。

### PA11 与 Enter 发车

流程启动后先完成配置装配、UART 零速同步、相机/TensorRT 首帧、遥测和预检。
`MatchPreflight.controller_status_received` 要求已收到可解析的控制器状态，取代旧的
`watchdog_armed` 检查；`watchdog_timeout_ms=0` 及命令年龄未提供都不阻止启动。
零速同步、急停、遥测、首帧和地面映射检查继续执行。失败日志的 `preflight_checks`
及 `preflight_failed:<字段>` 列出实际缺失项，附看门狗字段和无效帧数量。
预检通过后保持零速心跳等待。现有 UART 接收循环消费 `START_REQUEST`（`0x83`），不另开串口或进程。
终端显示 `start_gate=ready` 后，按 PA11 开关或直接按 Enter 启动比赛计时和状态机。
准备期间收到的首个有效请求保留到预检通过后放行，包括 STM32 上电已接地的请求；
因此准备完成后可能立即出发。运行中再次按键只记录 `ignored_already_started`，不会
重启比赛、切换任务或解除急停；结束后重新运行命令才能开始下一轮。
准备和发车等待期间，重复采样时间、`SAMPLE_OVERRUN` 或双编码器有效位不全的帧
不更新轮速和 IMU 反馈。PA11 或 Enter 请求在等待期间保留，恢复到有效且未过期的
运动反馈后放行。日志 `start_gate=waiting_for_motion_feedback` 给出遥测序号、设备采样时间、
有效位、反馈年龄和恢复截止时间。持续 5 秒无法恢复，或设备采样时间倒退，退出并软刹车。
等待期间仍持续检查 UART、急停、相机、预览和观察发布，失效时拒绝发车；取消优先于请求。
手动运行命令完成预热，等待阶段非阻塞读取交互终端；空白 Enter 行和 PA11 都能放行，
输入其它文字不放行。无交互终端时仍可用 PA11，同时触发只启动一次（日志归于 PA11）。
结束仍用 Ctrl+C、SIGTERM 或预览窗口 Q/Esc；开关不停止或重启任务。
放行日志包含 `source=pa11 sequence=N` 或 `source=enter`，
时间为树莓派单调 ns，计时从实际放行开始，不从按钮帧接收时刻开始。
按钮线路与去重/重启契约见[通信协议](../../../docs/树莓派与单片机通信协议v3.md#54-pa11-启动请求-start_request0x83)。
运行配置和 CLI 参数无迁移，两种方式共用发车入口；固件需实现新版 230400 DMA 消息，真机起步延迟未验证。
空载开场不执行爪内违规释放、半夹、空爪重选或载荷更新，保持闭爪执行配置转向/直行，
近场预览继续更新，诊断为 `check_phase=disabled_during_opening`。新一轮闭爪的采集下界
从放行及机械行程计算，准备期图不能作为合爪后载荷证据；开场结束后恢复原载荷检查。
依据为 `logs/match_20261011_2118.log` 的放行后首帧 `near_cargo_blue_danger` 抢占开场。
不同速率回归已覆盖实际非零转向及开场完成，真机闭爪与开场效果未验证。
正式及精简 match 运行中识别到已被放回出发区，会自动按当前选定的出发位姿重新出发。
触发条件和日志见[放回出发区后继续比赛](../../../docs/正式流程设计.md#放回出发区后继续比赛)。
等待期间的陀螺数据只用于保持链路活跃；Enter 放行时会把场地航向重新锚定到配置的
初始航向，等待期累计的陀螺零偏不会带入比赛航位。
正式match的初始位置与航向直接读取 `match.start_poses`，航向积分、动作角速度、近场转向
制动和共享停稳证据使用 `motion.odometry` 的Z轴零偏；噪声参与停稳进入阈值。
原始遥测保持不变，定位融合不参与这条控制链路；启动日志 `match_gyro_calibration` 输出
实际参数。字段、计算和迁移以[Z轴标定说明](../config/README.md#正式match的z轴标定)为准。
放行后立即执行启动转向/直行和目标搜索，输入其它文字不会误触发。
搜索态的机会检查使用固定
`TRANSPORT` 夹爪包络的前向走廊：首轮按距离尝试单个绿色 K0；若候选走廊被蓝/橙/黑目标阻挡，先尝试其它安全绿色，只有没有合法抓取方案才进入局部解团；一般阶段支持绿/黑物资组或单个橙色伤员快速入口。固定走廊外的合法目标先生成
近场直接可达性预览；当前方向没有合法方案时才继续目标团解团，不再增加一次近场旋转。远场和近场等待阶段保持 `CLOSED`，不会先发固定开口；近场
计划 ready 后才发送动态开度。规划期间的同帧画面叠加半透明走廊：黄色为对准预览、
青色为复核、绿色为 ready、红色为阻挡；match 中任何已从多个候选中选出的远场目标、解团目标团或近场成员框，
均以橙色粗线和 `SEL#track_id` 标记，
组中心显示十字并沿对准方向画箭头。本地预览和观察图传使用同一叠加帧。终端状态行包含当前状态、动作原因、
编码器距离、航向、目标轮速、绿色走廊诊断、安全区阶段和 D2 遥测丢弃计数。观察图传、
地图状态和本地预览只读取最新数据，不参与运动决策。

安全区纠偏仍按 bbox 图像位置优先选对侧两点（偏左 K0/K2、偏右 K0/K1）；
框和所选两点上沿允许贴到 0 px；左右及下沿保留 `safe_zone_bbox_edge_margin_px` 余量，
所选两点可靠即可停稳取样，不因上沿小于原配置余量额外倒退或扫描。
默认首个有效停稳帧通过既有几何、目的区身份及场界检查，当轮推进 D2。
多个候选框时按采集位姿与定位器选出能解出目的区的几何，同帧缓存选择；
HSV `unknown` 仍参与消歧，明确对方颜色仍排除。
身份冲突每个区域最多纠正一次目的区朝向，仍冲突就换位置；大角度复用 IMU 定角控制并提前制动，
策略变体保留自身转速上限。其它缺视野才扫描或局部倒退，迟到图不截断已冻结动作。

没有定位方案时固定观察处理延迟加约两帧间隔；多帧确认另计，拟合失败不占满确认预算。
同区域的 `safe_zone_calibration_attempt_timeout_s`（正式 6 s）跨停稳、局部倒退和转向保留。
到期闭爪前往另一 D1 偏移线，实际到位才允许一次新预算；再失败朝目的区对准、倒退退出，
进入 `calibration_evidence_required`，只由新有效定位恢复 D2，不再自动重复观察/换视角。
载荷与交付计数保持；关键反馈不可用或路径有明确危险/场界阻挡时报告具体原因并等其恢复。
生产仍调用 `MatchSequence.step()`，不新增硬件资源；采集/发布/遥测使用同一单调 ns，
几何为 `GroundPoint`、目标为 `FieldPoint`、定位为 `FieldPose2D`。字段和完整恢复条件统一见
[正式流程设计](../../../docs/正式流程设计.md#安全区视觉纠偏)，真机耗时及退离净空未验证。

安全区 d1、d1→d2 使用 match 开场相同的编码器/轮速/IMU 严格闭环动作；
只有确认目标距离、航向和真实停稳后才切换到下一阶段。D2→末段统一使用
`match.safe_zone_d2_to_final_speed_m_s` 请求前进，持续 `match.safe_zone_d2_to_final_duration_s`
配置的秒数（默认1.1）；角速度请求为0，绿/黑及单橙共用速度与时长。
从首次下发前进决策的主机单调时刻计时（ns），重复旧图、里程越过原终点不缩短或重启时限。
到期持续请求零速。经真实编码器/IMU确认停稳后，普通 D2 当轮切到平行夹爪并倒车。
原单橙独立速度、末段制动距离缩短量与固定过冲字段不再控制此段；配置格式无需迁移。
生产装配仍用 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()`，纯逻辑对象
不打开硬件；`match_runtime` 管理相机、UART和线程生命周期，坐标继续使用场地mm及机器人系。
门前路线与张爪推送联调复用这段定时推进，真实行程受加减速度及载荷影响，真机入区与轮子净空未验证。
解团与 D2→末段分别通过
`match.breakup_max_{linear,angular}_{acceleration,deceleration}_*` 和
`match.safe_zone_d2_to_final_max_{linear,angular}_{acceleration,deceleration}_*`
逐项覆盖四项车体限制，`null` 表示继承 `motion` 对应全局值。
普通 D2 末段推进停稳后，同一控制周期提交平行夹爪和退区倒车目标，退区制动期间保持平行。

PA11 或 Enter 放行后的控制循环保留当前 `MatchSequence`、载荷与任务进度：活动更新超过
200 ms 时，`MotionController` 先软刹车并清除旧轮速；`match_runtime` 捕获
`MotionControlTimingError`，下一轮继续消费 UART/停车 ACK 和异步观测，再由当前
任务提交新动作，不关闭相机、不重新执行开场，也不把停顿累计成一次大幅加速。
其它运行异常按发生阶段记录 `match_control_retry` 并重试；运动更新、决策或动作
下发失败时执行一次软刹车，显示/诊断旁路失败不自行停车。恢复后的完整控制周期
记录 `match_control_recovered`；持续故障去重上报，每轮仍保留 5 ms 轮询间隔。
`MotionStallError` 从 UART 消费传播至恢复处理：停车后等待 1 秒，再按当前任务与
完整路径检查提交动作；仍堵转则再次停车并等待 1 秒，期间继续处理遥测和感知。
急停、运动同步未完成、左右编码器或 IMU 无效、轮速反馈缺失，或遥测年龄超过已有
`motion.action_profile.max_telemetry_age_s` 时，只暂停运动，不调用任务终止分支。
暂停期间保留任务、载荷和原截止时间；不重写采集时间，也不以零速代替真实静止证据。
下位机 `SYSTEM_STATUS` 报告硬件急停解除后重新软刹车同步；只有新的停车 ACK 和
有效反馈恢复才继续当前任务，上位机不发送解除急停命令。同步回复缺失时按 100 ms
间隔重试软刹车，不阻塞等待。日志为 `match_motion_hold` / `match_motion_resumed`，
包含具体原因、遥测年龄、sensor flags 和堵转/同步重试时间（本机单调 ns）。
规则终止仍保持零速，但 `TERMINAL_STOP` 不关闭会话，继续遥测和诊断；
任务正常完成的 `FINISH_STOP`、`Ctrl+C`、`SIGTERM` 或预览 Q/Esc 仍正常清理。
启动装配与预检失败仍拒绝出发。上述恢复共用于 match、NB、策略和运输联调入口，
没有 CLI/schema 迁移；串口/设备持续不可用时不会伪造恢复，真实硬件恢复和时延仍未验证。

启用 `--log-dir` 时，启动/运行失败的完整异常链会在日志关闭前写入当前
`match*.log`。`runtime_phase` 标明打开 UART、序号同步、等待相机、首帧、预检或
控制阶段；`uart_sync_attempt` 记录同步失败原因、次数和单调时间截止点（ns）。
制动或关闭 UART 再次失败时作为原异常的附注保留，仍尝试关闭通道。
启动阶段若底层异常链明确包含 PySerial `SerialTimeoutException`，会最多重开 UART
并重新执行零速同步 3 次；成功后继续启动，失败仍按原异常退出。普通打开失败、设备断开
和队列溢出不做无条件重试。排查偶发启动失败仍应查看该次日志末尾的底层异常，而不是
仅凭 `UART reader failed` 推断原因；该恢复路径的真机成功率尚未验证。

如果只需联调绿色物块夹取、末端张爪推送和安全区运输，使用 `rescue-vision-grab-transport`；该入口复用
同一配置，从 `(0,0,+90°)` 直接搜索固定 `TRANSPORT` 走廊内的单个绿色 K0，不执行目标团解团。

## `rescue-vision-grab-transport` 使用方法

该入口用于在目标已经摆散时单独联调绿色物资夹取、d1 视觉纠偏、安全区末端张爪推送和退出。
车辆按正式流程先夹取并运输。末段保持全开把物块推入安全区，推进停稳后切到平行夹爪退出。
该入口使用与正式流程相同的
TensorRT、地面映射、UART、里程计和夹爪标定；配置检查仍使用
`match.enabled` 以及同一组运动安全限制。
末端推进不再重复闭合夹爪；前段夹取、d2 张爪、车辆停稳、视觉校准和路径安全门禁仍按原流程保留。

```bash
rescue-vision-grab-transport \
  --config configs/runtime.match.yaml \
  --local-preview \
  --log-dir logs
```

入口会覆盖本次联调的受限初始位姿：场地 `FieldPoint(0, 0)`、航向 `+90°`，跳过正式
流程的固定启动转向/直行，预检通过后立即进入绿色目标搜索。只接受固定 `TRANSPORT`
开口前向走廊内的单个绿色 K0，并继续检查安全区和场地边界；搜索不到合格目标时保持原地搜索，
不会转入目标团解团。

命令行参数与 `rescue-vision-match` 的通用参数相同；`--start-area` 仅用于正式比赛入口。
`--config` 指定正式流程配置，`--local-preview` 打开本地预览，
观察图传读取同一YAML的 `remote.jpeg_quality` / `remote.observer_image_interval_s`，
`--log-dir` 指定流程日志和 D2 遥测目录。运行异常复用上文的控制恢复契约；正常完成、`Ctrl+C` 或信号均
使用同一软刹车和资源清理路径。

## 正式流程行为

2010 实拍对应的误夹释放已取消蓝框单独触发，正式 match 的颜色 ROI 前沿扩至 v=0.68，
覆盖单橙前端额外夹入的绿块；模型标签保留给路径检查，颜色结果仍按所属快照的采集时间消费。

搜索、接近、静止规划、抓取、补夹和解团恢复的权威说明见
[正式流程设计](../../../docs/正式流程设计.md#抓取任务与动作顺序)。
`MatchSequence.grasp_task` 提供当前物理任务上下文，`grasp_task_diagnostic(now_ns)`
输出身份、入口、核心、恢复进度与总截止时间；不要把 `near_field_session_id` 当作新物理目标。
`approach_seed_diagnostic(now_ns)` 逐个列出新鲜目标被远场入口淘汰的第一个门禁，与
`_find_approach_seed` 共用同一判据，用于区分「没看见」和「看见了但被否决」；它随每次
状态决策写入日志的 `approach_seed=` 字段。

正式 `match` 的开场可在 `configs/runtime.match.yaml` 的 `match.opening_actions` 中按顺序
配置独立的 `turn` / `straight` 动作；每项的角度/距离和速度都只作用于正式流程。动作完成后
由相对动作控制器确认停稳，再按该项的 `settle_time_s`（省略时使用 `action_settle_time_s`）
切换到下一项，最后进入 `SEARCH_CLUSTER`。它与 `match_nb` 的 `nb_opening_actions` 是两套
互不复用的开场配置和状态机。

连续直行沿同一条场地线路纠偏，`turn` 完成后从新位姿建立下一条线。线路与日志约定见
[正式流程设计](../../../docs/正式流程设计.md#抓取任务与动作顺序)。

当前正式配置在开头冲撞前进停稳后直接进入搜索，已删除末尾0.2 m倒车段。
后续普通解团和误夹恢复的退离仍由各自参数控制，重启生效。

```yaml
opening_actions:
  - type: straight
    distance_m: 0.5
    speed_m_s: 1.0
    settle_time_s: 0.01
  - type: turn
    angle_rad: 0.5
    angular_velocity_rad_s: 2.0
  - type: straight
    distance_m: 1.0
    speed_m_s: 1.5
    settle_time_s: 0.01
  - type: turn
    angle_rad: -0.8
    angular_velocity_rad_s: 2.0
```

正式开场字段以[配置说明](../config/README.md)为准：每一段转角按出发编号统一乘符号，
上述配置在 1/4 号出发时依次转 `0.5`、`-0.8` rad，2/3 号依次转 `-0.5`、`0.8` rad；角速度幅值均为 `2.0` rad/s。
`distance_m` 前进为正、倒车为负，速度均为正的幅值。若 `opening_actions` 省略，纯逻辑调用方仍使用原有两段
`startup_turn_*` / `startup_forward_*` 启动。策略入口的 `startup_*` 配置保持独立。

NB 仅替换自身入口的开场；策略变体的正式阶段显式委托同一基类，删除了与基类相同的方法副本。
单绿运输联调保持原有动作能力限制。

## 纯逻辑装配

```python
from rescue_vision.config import load_runtime_config

config = load_runtime_config("configs/runtime.match.yaml")
flow = config.build_match_sequence()
```

联调入口的类型和装配方法为 `GrabTransportSequence` 与
`config.build_grab_transport_sequence()`。它覆盖初始场地位置和航向，仍复用正式流程
配置、跟踪器、夹爪标定和安全区视觉纠偏。

`MatchNBSequence` 与 `config.build_match_nb_sequence()` 对应
`rescue-vision-match-nb`。它直接继承当前 `MatchSequence`，只替换开场：从所选 YAML 起点
按配置的 `turn` / `wheel_turn` / `straight` 动作顺序执行，完成指定动作后可张爪，随后进入正式目标团搜索。
当前发布配置恢复为历史的 `turn → straight → turn → straight → reverse` 路线；`wheel_turn`
仍可作为单独配置动作使用。四区初始位姿同样读取该入口 YAML 的 `match.start_poses`。

普通转向使用 IMU 的相对航向进度和角速度，普通直行使用编码器累计路程并以动作开始时冻结的路线
航向做保持。两类动作都由 `motion.relative_action.RelativeActionController` 按
“高速运行 → 提前减速 → 低速闭环收尾”输出目标；制动区包含实际遥测年龄、底层 40 ms
轮速命令刷新周期和可标定执行响应。几何误差达标后仍需实测轮速/角速度足够小，以及
`StationaryMotionEvidence` 观察到连续的新遥测停稳，才会切换或张爪。越过目标后直接
输出按剩余距离成比例的反向修正，由底层加减速度斜坡自然过零；
`motion.action_profile.correction_linear_kp_s_inv` 默认 2.0 s⁻¹，
`fine_linear_speed_m_s` 默认及仓库配置为 0.03 m/s 下限，仍受巡航/制动限制；
坐标点回退复用同一曲线，见[motion 说明](../motion/README.md)。不会插入“先停稳再修正”的门禁，
位置达标后的航向微调同样直接保持闭环；两者都不会因局部修正幅度或时间单独结束比赛流程。动作序列放在
`configs/runtime.match_nb.yaml` 的 `match` 节中：

`wheel_turn` 是连续轮速开头动作：前一段正向 `straight` 到达目标时直接交接，不发送全车零速；
右轮保持 `right_wheel_speed_m_s`，左轮按 `left_transition_acceleration_m_s2` 降到
`left_wheel_hold_speed_m_s`。左右轮里程差累计到 `angle_rad` 后，左轮以同一斜坡升到
`left_wheel_final_speed_m_s`，双轮以轮速闭环前进 `post_turn_distance_m` 后刹车并确认停稳。
如果停稳时角度或距离仍有残差，进入低速轮级闭环修正，重新停稳确认后再完成；不会因为
该局部误差直接把 NB 开场改成 `terminal_stop`。该动作已经包含转后正向距离，后面不能再接
正向 `straight`；倒车等后续动作可以继续配置。

```yaml
nb_opening_actions:
  - type: turn
    angle_rad: -1.0
    angular_velocity_rad_s: 0.5
  - type: straight
    distance_m: 1.2
    speed_m_s: 0.4
  - type: turn
    angle_rad: 1.0
    angular_velocity_rad_s: 0.4
  - type: straight
    distance_m: 1.0
    speed_m_s: 0.3
nb_opening_gripper_after_action: 2
```

配置字段（`match` 节，动作列表中每项均可独立配置）：

| 字段 | 单位 | 说明 |
| --- | --- | --- |
| `nb_opening_actions[].type: turn` | — | 原地转向；`angle_rad` 左正右负，`angular_velocity_rad_s` 为正速度幅值 |
| `nb_opening_actions[].type: wheel_turn` | — | 左轮斜坡/右轮恒速的轮里程定角度、里程定距动作；包含转后正向距离和残差修正 |
| `wheel_turn` 的 `right_wheel_speed_m_s` / `left_wheel_hold_speed_m_s` / `left_wheel_final_speed_m_s` | m/s | 右轮保持速度、左轮转向阶段速度和恢复后的双轮速度 |
| `wheel_turn.left_transition_acceleration_m_s2` | m/s² | 左轮降速和升速共用的固定主机斜坡 |
| `wheel_turn.post_turn_distance_m` | m | 左轮恢复后双轮共同推进的距离；刹车点由实测速度、遥测年龄和有效减速度计算 |
| `nb_opening_actions[].type: straight` | — | 直行；`distance_m` 前进正倒车负，`speed_m_s` 为正速度幅值 |
| `nb_opening_gripper_after_action` | 1-based 序号 | 完成该动作并停稳后张爪；`null` 表示不自动张爪 |
| `nb_opening_gripper_left_deg` / `nb_opening_gripper_right_deg` | deg | 张爪左右角度 |
| `nb_opening_turn_tolerance_rad` | rad | NB 开场动作的转向进度完成误差；不影响正式流程 |
| `nb_opening_heading_tolerance_rad` | rad | NB 开场动作的航向保持/残差误差；不影响正式流程 |
| `nb_opening_distance_tolerance_m` | m | NB 开场动作的直行完成误差；不影响正式流程 |
| `nb_opening_settle_time_s` | s | 连续新遥测的停稳确认时长，不是固定 sleep |
| `nb_opening_turn_timeout_s` | s | NB 动作诊断截止时间；动作超时只记录并保持开场状态，不把局部动作误差切成 `terminal_stop` |
| `motion.action_profile` | 多单位 | 共用时延/收尾参数；减速度继承 motion 全局值，阶段容差由各自的 `match` 字段配置 |

开场最后一个动作完成后，`MatchNBSequence` 清理 NB 相对动作控制器并进入
`SEARCH_CLUSTER`；后续解团、抓取、运输和返回全部调用当前 `MatchSequence` 实现。
因此开场使用 `nb_opening_turn_tolerance_rad`，正式流程的目标团对准使用
`cluster_align_tolerance_rad`，普通非接触转向使用 `noncontact_heading_tolerance_rad`，
三者可以分别调节。

车端诊断：`MatchNBSequence.nb_opening_route_phase` 返回当前动作，`nb_opening_diagnostic`
返回一行「动作 / 配置量 / 实际进度 / 航向 / 制动距离 / 延迟 / 停稳证据」。`match_runtime`
在动作变化时打印一次，例如：

```
nb_opening=action=1/5 angle=-1.156rad progress=0.000/1.156rad \
  speed=0.500rad/s heading=-90.0deg cumulative_distance_m=0.0
```

开场结束后两个属性都返回 `None`，不会在解团/运输阶段产生误导读数。

## 蓝色优先策略变体

`MatchStrategySequence`（`app/match_strategy.py`）是 `MatchSequence` 的**子类**，
入口为 `python -m rescue_vision.app.match_strategy --config configs/runtime.strategy.yaml`
（当前没有 console script）。它分两个阶段：

- **策略阶段**（`_strategy_formal_phase is False`）：开场两段反向冲刺（右转短冲 →
  左转长冲，转角与速度来自 `startup_turn_*` / `cluster_relocate_*`），随后**只搜蓝色
  危险物块**；能直接夹取则单块转运，否则对全蓝目标团执行动态解团。两趟分别放到对面
  安全区左右 D2 点（`safe_zone_fallback_target_field` / `safe_zone_injured_target_field`），
  在 D2 释放而不推进到安全区深处。
- **正式阶段**：第二趟返回结束（共享实现给出 `FINISH_STOP`）时由 `_step_return_backup`
  拦截并调用 `_begin_formal_match_after_strategy`，恢复己方 y 方向的 D2 端点、重新打开
  首轮单绿机会、复位旋转预算与解团失败记忆，然后进入正式绿块搜索。

继承与委托的边界：正式阶段通过 `_SharedMatchSequence.<method>(self, ...)` 显式委托回基类，
策略阶段使用本地实现；`__init__` / `start` 只 `super()` 委托后追加 `_strategy_*` 字段，
不再复制基类字段清单。策略阶段 `near_field_enabled` 返回 `False` 并临时把
`_near_field_pickup` 置空（真身存在 `_strategy_saved_near_field_pickup`），蓝色近场计划
由 `_strategy_blue_grasp_preparation` 在控制线程内直接生成；翻转时恢复。

`_step_align_green` 是唯一按相位显式分派的对准入口：共享实现在 `_near_field_pickup`
不为 `None` 时会改走 `_step_formal_green_align`，而蓝色运输恰好会重新暴露该序列，
因此变体在 `_strategy_blue_transport` 期间固定走 `_align_green_legacy`（真机验证过的
历史对准路径），其余阶段才走共享实现。

## 可复用但未接入的模块

`scan_target_memory.py` 保存带场地点和老化时间的可靠目标，可在未来正式流程明确采集
时刻位姿策略后接入；当前不参与任何运动决策。`field_target_cluster.py` 提供带身份的
`FieldPoint` 连通聚类，也只保留为可复用逻辑。两者均有独立 pytest，不能被解释为已接入
正式比赛能力。

## 只执行比赛流程

在仓库根目录运行以下入口，不需要重新安装命令脚本：

```bash
.venv/bin/python -m rescue_vision.app.match_run \
  --config configs/runtime.match.yaml \
  --start-area 2 \
  --team-color red
```

安装当前项目后亦可使用 `rescue-vision-match-run`。省略config使用
`configs/runtime.match.yaml`；省略红蓝方/出发区读取同一YAML。
入口只解析这三项参数，调用原 `_run_hardware(..., observers_enabled=False)`；
不另建状态机、标定或配置，不改写YAML。

该模式强制关闭主/近场/原图数据集采集、误夹留证、本地双路预览、远程图传、
终端和文件日志、D2遥测写盘，以及相机/感知/控制周期的指标收集和打印。
即使YAML开启remote，仍不创建服务器。控制线程跳过进度日志文字拼装、
状态横幅、观察绘图、渲染结果缓存及图传；不创建日志、感知指标或抓取诊断线程。
UART遥测消费、两路相机感知、后台抓取准备、定位、夹爪和底盘动作均保留。
帧采集/结果发布时间、状态机动作原因及有效反馈属于流程契约，继续保留；
没有把stdout简单重定向到空设备来冒充关闭计算。

预检完成后仍等PA11或Enter发车，运行不显示准备完成提示；Ctrl+C或SIGTERM沿原流程
停车并释放相机、模型、UART和规划线程。不能用缺少终端输出判断是否预检成功，
未处理的启动/退出异常仍传播给调用方。日常排障使用原 `rescue-vision-match` 入口。
软件已验证旁路不创建、非零指令提交和正常释放；Pi实际控制周期、端到端时延和完整比赛效果未验证，
步骤见[人工验收](../../../manual_tests/README.md#只执行比赛流程验收未验证)。

`GraspPreparationWorker(..., diagnostics_callback=None)` 不再创建诊断线程，仍以最新帧
后台准备并发布结果；有回调时保留原诊断旁路，资源由上下文退出统一回收。
`CameraPerceptionPump(report_timing=False)` 跳过采集/准备耗时累计及打印，仍按原生命周期采集。

## 观察与日志

库存估计保留。三件计划未夹够后的再次补夹要求全场绿黑合计余量够补满缺口；其他补夹仍按本趟载荷与现场合法候选选组。

`match_observers.py` 提供不修改原帧的本地叠加和 observe-only 远程发布；
本地预览左下角按库存账本显示绿、黑、橙、蓝四类场上余量，不按当前画面数框；

场上余量只按四类初始总数减去累计已交付载荷与当前载荷，最低为零。
远场安全区中的检测框、类别、地面投影、跟踪 ID 和定位修正均不改变这份计数。
尚未抓取的候选不扣数；当前载荷使用任务认可的数量，不直接采用近场单帧波动。
交付完成同一周期把本趟载荷累加至已交付，并清空当前载荷，倒车退区不再重复扣数。
误夹释放或空爪重选没有交付事件，因此不增加累计已交付。
这份余量只反映本车载荷账，不推算对手已转运数量，也不靠远场图像纠正载荷误计。

`field_inventory=(remaining=...,carried=...,delivered=...,last_delivery_ns=...)`
在既有每秒进度日志中独立记录四类余量、当前载荷、累计交付及最近交付的主机单调 ns；
尚无交付时最后一项为 `None`，近场暂时不可用也保留诊断。
统计不增加等待阶段，使用原相机、UART 和预览资源生命周期。
生产配置 `configs/runtime.match.yaml` 与命令不变，重启生效；
真机计数、控制周期与端到端时延未验证。

`session_log.py` 将stdout/stderr的终端输出与流程日志写盘分别交给两个后台线程。
控制线程只收集文本并提交队列，不执行终端/文件的write或flush；终端堵塞时文件仍可记录。
每个队列最多256条、每个文本片段最多16384字符，满时丢最旧片段并累计数量；
输出恢复后记录 `session_log_dropped sink=console|file records=N`，退出时记录
`session_log_status sink=console|file dropped_records=N` 的累计丢弃数（零丢弃省略）。
终端丢弃汇总还提交文件队列；文件恢复后由自身线程输出最终计数。输出异常在仍可用的另一输出端记录
`session_log_error` 并禁用失效端，不请求停车。

原CLI、文件命名与日志里的单调时间字段保留。运行仍使用
`rescue-vision-match --config configs/runtime.match.yaml --log-dir logs`，
无需配置迁移，重启生效。`print(..., flush=True)` 只立即提交文本，不承诺已经显示或落盘；
日志文本的格式化仍在调用线程，目标设备实际控制周期与时延未验证。
正常/异常退出先恢复标准流，再给两路后台合计最多0.5 s排空；文件由后台线程关闭。
任意阻塞的输出调用无法由Python强制取消，超时的daemon线程在输出恢复后自行收尾，
进程退出可丢失尚未写出的尾部日志。相机、UART和停车的生命周期仍由原运行入口管理。

程序调用 `_begin_time_named_log()` 现在始终返回日志会话；`session.name is None` 表示
不创建文件的后台终端模式，不能再用返回值是否为None判断有无文件。
调用者须在 `finally` 中执行 `_end_time_named_log(session, stdout_before, stderr_before)`；
直接写入会话的异常链也经过文件队列。后台关闭后再读取文件，不能用flush作同步落盘屏障。

D2 到安全区末段的
`D2TelemetryLogger` 逐帧记录编码器/IMU 原始数据、时间差、阶段和丢弃计数，旁路队列
拥塞时不阻塞运动循环。

正式流程设计、状态顺序和视觉纠偏验收见 [`docs/正式流程设计.md`](../../../docs/正式流程设计.md)。

### 2315 现场问题的软件回归

`tests/test_match2315_grasp_task.py` 使用实际准备器覆盖单稳定帧、300–1500 ms准备延迟、
5/10 ms轮询、250/400 ms帧间隔、同任务解团后再抓取并交接运输、危险侵入与入口失败归属。
这些合成回归不能证明真实推移效果、危险类指标或 Pi/Hailo 控制周期；真机验收见
[manual_tests](../../../manual_tests/README.md#2315-抓取任务整链验收未验证)。

1818 日志修复：正式入口在缺准备结果时继续传入 IMU，转向完成时间只记录一次；抓取开爪时冻结航向并用于前进纠偏。远场交接继续已检查的接近，局部退出优先接管可见合法替代目标。证据与迁移见 [1818 诊断](../../../docs/match1818诊断与修复.md)。

正式流程按完成的夹取会话累计 `MatchSequence.carried_target_count`，本趟2个最多补1个、3个直接运输。
爪内规则改为消费 `MatchSequence.step(..., near_observation=...)` 的独立近场观测，
日志分开记录 observed 和 planned。具体包络、计数质量、时间和末段投放边界统一见
[正式流程设计](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。
复核确认误夹后（含首轮单绿），后退停稳的当次决策直接闭爪并进入正前方释放区短解团，
不再搜索其他单绿或重新比较抓取方案；等待、前推、退离期间不重新转入近场抓取。
短解团接触计划成立时保存释放足迹内实测得分物块为 `GraspTask.marked_targets`，
退离真实停稳后复用普通解团的目标找回与近场交接：优先抓当前规则允许的标记成员，首趟仍只取单绿。
找回要求停稳后采集的新图，短窗口到期重选，不续期原任务截止；蓝色仍只作危险证据。
无需新增配置；行为和不同速率回归见[误夹解团后重抓](../../../docs/正式流程设计.md#近场爪内误夹检查)，真机效果与时延未验证。
释放航向上限为 30°；前推配置距离是上限，完整路径检查不通过时可选择仍穿过
接触盘的较短安全行程；危险物、场界和安全区检查仍执行。
短解团前推/退离使用各自的 `misgrasp_breakup_*_distance_m` 和
`misgrasp_breakup_*_speed_m_s`，不影响普通解团速度；取值见
[config README](../config/README.md#match-的关键语义)。

### 误夹留证

使用 `--record-misgrasp` 可记录每次任务层触发误夹恢复时消费的近场判定帧；
`--capture-near-dataset` 自动启用同一留证器，两者同时传入也只记录一次；两者都不传时关闭。
match、NB、策略和末端运输入口均支持。无需开启近场预览或数据集采集：

```bash
rescue-vision-match --config configs/runtime.match.yaml --record-misgrasp --log-dir logs
```

输出位于对应日志同名目录下的 `misgrasp/`，例如
`logs/match_20261006_1800/misgrasp/`；不提供日志流的程序调用使用 `output/<运行标识>/misgrasp/`。
每个事件保存全尺寸近场 `_raw.jpg`、`_marked.jpg` 和 `.json`，文件名前缀为 `misgrasp_原因类别_`，
其后为判定单调时间 ns、近场帧号和采集单调时间 ns；数量等完整原因仍在 JSON 和标记图中。
全部误夹原因均保存，包括微退复核前的初判及复核失败后的再次释放，不受定时采集间隔限制。
标记图写明帧号及原因，并用红色加粗轮廓标出涉事目标：
蓝色危险仅标爪内蓝块，混夹/数量违规标爪内组合，半夹恢复标跨尖端物块。
JSON 保留原图像素 `raw_pixel` 轮廓、占据比例、质量和涉事索引，供复核；不改变输入原图。
`misgrasp_record` 日志写明原因、帧号、采集/发布时间、采集年龄、涉事类别和标记图路径，
`status=queued` 表示提交，`status=saved` 才表示原图、标记图及 JSON 全部保存完成。
后台线程编码和写盘，最多排队四个事件；队列满、缺帧、帧不匹配或写盘失败均明确记录，
不阻塞运动或触发额外停车。关闭时等候排空最多 2 s，超时记录未完成数。
普通本地/远程预览继续显示最新感知帧。配置 YAML 无迁移，Pi 写盘延迟及真实误夹标记效果未验证。
启动仍使用 `configs/runtime.match.yaml` 和本页命令，
资源由 `match_runtime` 的现有上下文与 `finally` 管理。退区停稳后立即转向搜索，取消退区安全区校准；
两点校准、累计数量、时间语义与现场限制统一见[正式流程设计](../../../docs/正式流程设计.md)。

近场准备线程的 `submit()` / `GraspPreparationSession.update()` 现在接收可选
`capture_pose: FieldPose2D` 和 `stationary_since_ns`。正式 match 用
`grasp_capture_pose(snapshot.capture_timestamp_ns)` 和 `grasp_stationary_since_ns(now_ns)`
从现有编码器/IMU历史提供；位姿属于曝光时刻，ns 使用同一单调时钟，不改写原始观测时间。
真实运动后只重建局部图像关联，锁定核心按采集位姿变换并重验完整新场景；
独立静止调用可省略两项。线程仍由原有上下文管理器停止和回收，无新增资源。

安全区停稳校准先检查完整bbox四边的配置余量，再在首帧检查两组实际角点：对侧点缺失或几何不通过时，另一组通过既有定位器即可进入确认；同帧选对缓存，多帧配置期间锁对。
侧边裁剪先向缺失侧转动，大航向误差优先朝目的区90°/−90°完成IMU转向；局部点可见不能绕过框检查或提前停转。转向结束后取真实停稳新图，不续期区域预算。
生产仍调用 `MatchSequence.step()`，不新增资源；采集和发布使用单调 ns，几何为 `GroundPoint`，成功定位为 `FieldPose2D`。真实校准耗时未验证。

校准的整次尝试由 `match.safe_zone_calibration_attempt_timeout_s` 限制（正式配置 6 s）；阶段切换不续期，截止时有效帧满足所需确认数时优先提交。失败闭爪向另一 D1 点实际换位，每趟最多重试一次；再失败退离并等待新有效定位，日志包含截止与实际换位目标。真机换位净空、制动和时延收益未验证。

单橙抓取入口在近场闭合占据区域内要求恰好一件且计数可靠；合爪后单个橙色轮廓暂时数量未解不触发误夹释放，也不补造计数确认。正常合爪提交即运输并在运动中持续复核，不等待舵机计时、首帧或多帧精确数量确认。
终点未确认入爪的合爪检查也覆盖后续趟数的单个爪内橙色轮廓数量/质量未确认：闭爪运输并持续复核，
终点入爪未确认已统一为正常动作交接；具体证据及违规处理见[近场接入](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。

安全区 `safe_zone_calibration_confirmation_frames` 默认 1；当前有效停稳帧满足完整bbox及所选角点边缘检查、两角点几何及目的区身份后，当轮切到 D2。配置多帧时仍使用独立采集帧和有界确认窗口。小转向或局部倒退不重启区域预算；只有另一个 D1 地点实际到位才允许本趟的一次重试。正式抓取/相对动作/安全区停稳确认均为 30 ms，不放宽采集年龄或使用无效遥测。

运输中 `count_resolved=False` 只表示当前计数证据不足；保持既有单橙计划、载荷与闭爪路线，不追加停稳等待或释放。`capture_confirmed` 不因该帧升级，已确认结果不回退。额外独立爪内物块仍构成数量下界，双橙、混夹和蓝色继续触发恢复。近场日志的 `cargo_quality` 逐项记录外观、实例可分性和目标质量，区分接触与部分轮廓。

2148 搜索死锁已修复：换位无路时继续闭爪扫描，同帧不重复八方向搜索，新目标仍可接管。
换位允许向内脱离已有场界余量/安全区包络重叠，仍检查完整障碍扫掠；
机器人系障碍按相对候选航向投影。入口仍为 `configs/runtime.match.yaml` 与
`MatchSequence.step()`，无新增资源；证据与真机限制见[2148诊断](../../../docs/match2148流畅性诊断.md)。

近场首次交接的停稳截止时间独立于观察窗口（复用 `stationary_wait_timeout_ms`）。
刹车尾段重新发生运动后，以新物理停稳区间重开帧级观察窗口；总抓取任务预算不续期。
等待日志包含 `stop_deadline_ns`、确认进度及采集/准备年龄；无需改变调用方或资源生命周期。

正式日志新增 `uart_overflow_dropped_frames`，统计本次 UART 打开以来队列丢旧帧数。
队列拥塞后持续消费新遥测；遥测断档仍使静止/关键运动状态失效，不改写旧样本时间。
UART 的生命周期继续由现有上下文及 `finally` 管理，协议应答/急停语义不变。

近场实际载荷监测覆盖无已登记载荷的搜索/换位/解团及到达 D2 前的运输；
有效且合规的实例组合更新容量和目的地，违规触发任务层恢复。动作输出跟踪实际张爪/闭爪命令，
张爪或机械行程中的旧采集帧不参与载荷规则，检测器不直接发运动命令。
`MatchSequence._near_cargo_checks_enabled()` 统一控制爪内违规、半夹、空爪重选及载荷更新：
到达 D2、进入张爪前停稳阶段后暂停，覆盖 D2 张爪/转向、末段重新合爪推进及倒车退出；
退区完成恢复搜索时重新启用。D3 从最终直线进入到点容差的同一周期暂停，并保持到退区返回结束；折线中间点沿用途中设置。
对准并驶向 D1/D2/D3 时，`MatchSequence.step()` 按所选运行 YAML 的
[`match.suspend_near_cargo_recovery_en_route`](../config/README.md#投递途中近场恢复开关)
决定是否暂停近场误夹开爪及半夹修正。正式配置设为 `false`，按实测轮速门限消费有效帧。
D1 校准及恢复、D1 扭转、门前横移正常复核。抓取位置已越过 D1 同样检查有效闭爪图，不追加确认等待。
`check_phase=disabled_after_d2` 和 `check_phase=disabled_at_d3` 分别标记 D2 和 D3 到点后的暂停，保留原始观测及采集/结果年龄、检查采集下界供诊断。
近场观测使用 raw_pixel，采集和发布时间使用主机单调 ns；相机和检测线程由现有运行入口管理。
近场预览及采集继续运行，流程边界见[正式流程设计](../../../docs/正式流程设计.md#近场爪内误夹检查)。

## 所有近场检测的共用速度条件

正式match、NB、策略及精简入口共用 `MatchSequence.near_detection_gate`。
硬件装配将同一 `NearDetectionGate` 注入 `NearCameraWorker`，逐条实测轮速更新准入；
控制层在 `MatchSequence.step()` 消费近场图前过滤缓存和采集下界，覆盖全部近场动作入口。
高速/反馈不可用时不启动检测，迟到结果丢弃；降速后新采集图才恢复，整个控制循环继续运行。
已提交的定时/定距动作不因检测暂停重新规划或停车，主相机危险检查继续。

`GripperWidthPickupSequence.step()` 的 `wheel_speeds_m_s=(left,right)`（m/s）和
`near_detection_max_wheel_speed_m_s`（默认0.02）同样过滤全部入爪/复核观测和延伸计划。
纯逻辑/离线调用可省略速度；硬件入口启动时显式禁用检测，反馈有效后恢复，不能用离线默认冒充实车证据。
时间均为主机单调ns，保持图像采集/发布时刻；共享门禁只有短锁，不持锁推理，线程和设备生命周期不变。
纯载荷合法性继续使用 `near_gripper.near_cargo_violation()`，速度过滤由观测入口统一负责。
配置、日志及旧参数迁移见[近场检测速度限制](../config/README.md#近场检测速度限制)。

## 近场半夹修正

`near_gripper.SupplyCargoPeak` 维护一趟内最高有效黑绿整帧组合，后续少分割不降数量，
不累加各类别在不同帧的峰值；实际释放、新空载抓取、确认空爪和伤员运输清除，
补夹和合法微张爪保持。调用仍在 `MatchSequence` 中验证原始采集下界和年龄，
没有新设备、线程或坐标转换；原图与观测不改写。已确认全绿的连续闭爪运输
后来出现黑色时只过滤未解/质量不足的黑色阴影；已分离且达到计数占据的可靠黑块保留，单橙运输也保留新出现黑色，参与混夹检查；
新抓取/补夹、实际半夹收进及已有黑色不使用这个过滤。
`SupplyCargoPeak.filter_unexpected_black(observation, carried_classes=...)` 由match传入当前实际载荷；
省略时只按物资峰值过滤，单橙不记入物资峰值。蓝色、新绿和额外橙色继续参与规则检查。
`near_cargo` 日志增加 `supply_peak`、`black_shadow_ignored`，原始观测仍可诊断。
行为和边界见[18:46诊断](../../../docs/match1846近场黑色干扰与峰值计数.md)。

`near_gripper.near_cargo_violation()` / `legal_observed_cargo()` 和
`GripperWidthPickupSequence.step()` / `confirm_observed_cargo()` 接受
`load_violation_checks_enabled=True`；match传入运行开关，独立入口省略时沿用原检查。
它们仍只消费注入的 `RawPixel` 观测，以采集ns下界及年龄检查合爪后图，不创建设备。

`NearCargo.present_classes` 保存闭合包络内或跨入包络的类别集合，独立于 `classes` / `supply_counts` 的数量估计。
蓝/橙的局部跨入即保留类别，不用多数面积占据门槛删去混入证据；未充分入爪的轮廓不确认精确载荷数量。
绿/黑未解部分面积不足一件时仍保留目标并标记数量未确认，不作为空爪；伤员混夹只消费
`_cargo_rule_classes()` 的实际计数组合，计数为0的异类不触发释放，已有至少一件计数则检查混夹。
蓝色危险及首趟异类检查继续消费类别集合，容量使用计数。`near_cargo_violation(..., expected_classes=(ORANGE_INJURED,))`
及 `legal_observed_cargo(..., expected_classes=...)` 允许当前单橙任务在橙块暂时被遮挡时
仍检查新出现且已有计数的绿/黑，以及任何爪内蓝色；正式任务和抓取复核传入实际任务类别。蓝色不依赖数量或实例分离，
原有载荷检查开关继续只控制非蓝色规则。纯橙数量不确定不构成混夹。
爪外目标保留在原始观测，不冒充已夹入载荷；原采集时间、新旧帧门禁及运动层恢复职责保持。

`near_gripper.half_clamped_adjustment(observation, first_delivery=..., capacity=..., illegal_retreat_distance_m=...)`
返回全爪组合规则对应的名义有符号位移（合法 `+0.03 m`、非法为 `-illegal_retreat_distance_m`，默认 `-0.06 m`），无可用候选返回 `None`。
方向仅依据注入的近场实际爪内载荷及全部可用半夹候选；移除主相机相交预测载荷参数。
主相机仍负责危险实体路径检查，普通张爪入爪延伸流程保留原有规则。
`MatchSequence` 在机械闭爪后的各流程拦截，在 `NEAR_CARGO_ADJUST` 中停稳、半开爪、定时单向运动、
停稳闭爪、新近场帧复核并按实际载荷启动运输/搜索。触发与复核使用同一可用近场半夹候选判据：
实例未分离、不规则或残缺轮廓的半夹标记不单独触发动作或释放；检测框与夹臂重叠不算半夹。
运行配置删除 `match.half_clamp_mixed_check_distance_mm`，自定义YAML同步删除；重启进程生效。
半夹日志删除 `half_swept_classes` / `half_mixed_check_distance_mm`，当前候选和质量仍保留。
合法目标保持半开爪小幅前进收拢，动作使用100 mm/s，合法前进固定300 ms；非法后退使用 `match.half_clamp_illegal_retreat_distance_m`，默认60 mm/600 ms，
不调用定距/反向精调控制器，不因编码器误差重置计时或变换方向；场界、危险和关键控制状态仍检查。
`from_app_config()` 复用现有夹爪标定的运输开度作微张爪角（当前63°/117°，每侧相对闭爪17°），
不再取全开/闭端点中点。纯逻辑构造可用
`gripper_half_open_servo_angles_deg=(left_deg, right_deg)` 注入同一标定导出的微张爪角；未提供时不启用半夹修正，
不猜测硬件角度。等待半开/半闭行程使用原标定机械时间的一半；整个尝试截止时间和静止起点不因轮询重置。
停稳等待更新可用闭爪近场组合，迟到图以采集时刻判断是否在半开命令前；
开合过程中采集的图不重新建立闭爪半夹证据。已有前进脉冲不会因新图改变为反向脉冲，
新违规进入释放恢复，空帧或外围轮廓闪烁保留动作核心。
等待诊断增加 `reference_frame` 和 `reference_capture_age_ms`，可区分当前显示图与实际规则依据。
抓取搜索/对准/规划等待期间已有机械闭爪证据也检查半夹和违规；实际张爪收拢至机械合爪完成之前仍不消费旧帧。
正常抓取合爪提交即开始运输/扫描，在运动中消费机械合爪后采集的有效近场图；
缺帧仍按冻结载荷推进，半夹、违规和精确数量复核不以首帧等待阻塞运动。动作、时间与缺几何边界以
[正式流程设计](../../../docs/正式流程设计.md#合爪后的半夹修正)为准。
微调及共用的张爪入爪延伸路径检查按蓝块K0到两条夹臂扫掠的直接距离阈值执行，
读取 `match.half_clamp_blue_sweep_threshold_mm`，不叠加蓝块半径或通用安全余量。
抓取前张爪及自动退让读取 `near_field_grasp.opening_blue_sweep_threshold_mm`；
`GripperWidthPickupSequence(opening_blue_sweep_threshold_mm=...)` 消费同一装配值。
单位、边界和生产YAML见[蓝块扫掠阈值](../config/README.md#蓝块夹臂扫掠距离阈值)。
已移除蓝块与车体圆形扫掠相交的门禁。
场界、安全区和近场爪内蓝色检查继续执行；运动中只检查固定脉冲的剩余路程，
不把解团前伸半径或已经走过的30 mm再次计入前方路径。半夹恢复按原因选择：
路径受阻（含蓝块夹臂扫掠）改为释放、后退停稳后闭爪尝试短解团，重新验证完整路径；
到期或半夹组合不合法仍释放后重选，明确爪内违规继续复用误夹解团。
退出前记录已有物理目标失败证据，误夹日志带 `breakup_requested`，半夹诊断带实际微开角及碰撞位置/剩余路程。
`near_cargo` 诊断记录 `half_candidates=(类别, 前侧面积比例, 后侧面积比例, 边界来源)`、
全部目标的 `half_geometry`、本次修正是否已使用、机械闭爪采集下限及两个实测尖端像素，
以区分面积未达标、尖端遮挡和任务阶段门禁。目标遮挡尖端时的闭爪包络近似边界约定见感知模块；
22:01实拍遮挡帧离线回放已识别半夹，修改后真机动作与开环实际位移未验证。
近场profile增加 `half_clamped_min_side_fraction: 0.05`，坐标/结果字段见
[感知模块](../perception/README.md#近场爪内占据)，CLI及运行YAML不变。

## 2201 单绿开度修正

正式抓取准备器将 `near_field_grasp.green_max_half_width_mm`（默认32 mm）传入
`measure_target_envelope()`，每个绿块以自己的底面 K0 限制左右边界，并在候选
转向的机器人坐标下重验。单侧邻块混入 HSV 不再无限拉宽单绿开度；多成员组仍
按真实间距合并，机械余量另计。运行入口、采集单调ns及后台准备线程生命周期不变。
第373帧保存照片离线回放得到正前方单绿合法计划；不同速率回归已覆盖异步发布
无新图时开爪和前进。修正后实车抓获、K0误差与双相机端到端时延未验证。

## 误夹倒车边界恢复

`MatchSequence.step()` 在误夹释放后的倒车路线进入场界余量或安全区余量时，
按当前 `FieldPoint`、IMU航向和剩余行程求最小前移量，再增加直行到位容差
（最多10 mm）与 `match.safety_margin_mm`；当前默认余量共20 mm。
前移复用编码器/IMU的相对直行动作，速度取误夹倒车上限与0.1 m/s的较小值，
真实停稳后从新位置完成原剩余倒车。不是仅检查中心点或继续执行越界路径。
前移及倒车均检查当前蓝色危险实体；关键遥测无效仍拒绝，动作超时退出重选，
重复图不阻止编码器进度。释放物块的场地位置仍保留，资源由原运行时管理。
配置schema、CLI和 `step()` 返回契约无迁移；详见
[正式流程](../../../docs/正式流程设计.md#误夹倒车边界恢复)。

正式运行的 `WheelFeedbackWindow` 在 `motion.action_profile.max_telemetry_age_s` 内容忍短暂 IMU
有效位闪烁。主机单调 ns 分别记录轮速和有效 IMU 年龄；采样时间不改写。
`match_runtime` 将 `SAMPLE_OVERRUN` 保留在原始遥测与静止证据中，轮速反馈继续按上一次有效样本计龄。
航向用恢复后的累计轮差补过短暂超限区间。反馈过期、未标记超限的重复设备样本或陀螺仪饱和仍暂停。
D2/D3 仅在关键反馈不可用或航向需要视觉纠正时触发推进断档保护。
无新增配置、命令或资源；重启 match 进程生效，实际轮滑误差和真机平顺性未验证。
轮速输出保持40 ms周期，不因单条ACK丢失等待旧回复；新目标确认替代旧待回复项。
连续失联仍按原100 ms门限同步停车。该修复覆盖车体速度与NB轮级动作，无需改运行YAML。

## 补夹扫描的每趟预算

正式 `MatchSequence` 在本趟第一次实际补夹扫描时锁存 `greedy_trip_scan_started`，
扫描完成、空载重选和近场载荷重新识别不重置；投放退出、误夹开爪释放和新轮次重置。
再次进入补夹只接管当前新鲜且完整检查通过的爪外绿黑目标，无候选即恢复运输，
以 `greedy_return:scan_already_used` 标明原因；期间不重复空场旋转。
原有图像采集时间、准备发布时间、近场合爪下限和资源生命周期不变；配置/CLI无迁移。

## 正式流程的推理输入

`configs/runtime.match.yaml` 的 `match.raw_inference_enabled: false` 保持去畸变推理；
改为 `true` 并重启可切换原图模型输入。match、NB等共享 `match_runtime` 的入口均适用。
原图模式复用pipeline的CameraModel，相机泵直接提交原帧；模型框/点转换到现有画布，
HSV及地标精修按需采样ROI。控制只消费同坐标观测；采集时间不改写。
渲染完整去畸变在显示旁路线程，预标注JPEG完整去畸变在采样写盘线程，均由原生命周期关闭。
`match_inference_input` 日志报告实际模式；配置及实测限制见
[推理输入切换](../../../docs/原图Pose对照测试.md#match-推理输入切换)。


近场绿/黑物资使用单一计数：已分离且达到计数占据 `inside_supply_count_region` 的实例直接计1，
该证据来自profile的 `supply_min_count_overlap_fraction`（当前0.50），不把完整入爪0.90作为已知实例的计数门限。
连续闭爪载荷峰值只压制未解面积增长，可靠新实例仍可增加数量并触发超量；纯绿历史不得删除这类黑块。
未解剩余部分按包络内同色面积、
`single_supply_area_px` 及 `supply_count_round_up_fraction` 估计。已计实例面积不重复计算，组件ID不另设数量下限。
`NearCargo.classes` 是估算组合，`targets` 保留原始轮廓，`supply_area_ratios` 保留全体面积诊断；
类别存在性独立发布；数量不足一件仍保留原始证据，但不触发伤员混夹。蓝色危险不依赖计数。
初夹、补夹、运输和半夹预测共用此入口；配置迁移与严格面积边界见
[面积计数](../config/README.md#近场物资面积计数)，本批回放见
[1017验收](../../../docs/近场相机识别验收.md#2026-10-17-首版调试数据集与实例计数)。
日志 `supply_count_method=resolved_instances_then_unresolved_area` 同时记录原始组件和参考面积。
相机尺寸与安装变化须重核像素面积及包络，不解释为地面mm；资源生命周期及时间ns语义不变。

重夹复核的新闭爪帧仍有合法半夹时，`MatchSequence.step()` 继续同次修正的下一段30 mm前进，
逐段复核路径与载荷规则，保留整次原截止及真实停稳证据。重复旧帧不重开动作；
新危险、违规、路径受阻及原截止耗尽沿用有界恢复。慢感知回归已验证连续两段后转入运输，真机未验证。

D1安全区候选选框、选对及最后提交均调用同一定位器的 `approach_from_field=True`。
入口背面180°镜像解在先验排序前排除，不让小残差覆盖接近侧事实；入口/中心坐标均来自静态地图。

D1提交后，投递路线锁定至交付退出或实际新抓取；D2对准/前进不再调用补夹候选接管。
`configs/runtime.match.yaml` 已关闭 `match.safe_zone_opponent_relocalization_enabled`，省略该字段同样关闭。
开启后，D1 完成标定的 D2 直行新帧只有明确对方区且点对可定位时才触发停稳复查。
有 D1 对方区备选位姿时，停稳后直接接上累计位移和转角，闭爪返回己方 D1。缺少备选位姿时才用停稳新图纠偏。
生产用法和迁移见[开关说明](../config/README.md#对方安全区重定位开关)。
D2 保存本次直行采集下界；转向旧图、颜色待定或末段推进期间的框不触发此恢复。
`safe_zone_diagnostic` 记录 `opponent_relocalization_enabled`、`calibration_prior`、`calibration_point_roles` 和 `detected_zone_color_evidence`。

`SupplyCargoPeak.note_completed_pickup()` 只登记黑色获取动作已完成，不增加观测峰值数量；
新动作/实际黑色观测允许后续黑色证据，释放/空爪清除。纯单绿没有黑色获取动作时仍过滤阴影。
已校准物资投递中的区内橙块须同时有主相机K0位于安全区、框覆盖和近场外观证据，才能作背景处理；
事实绑定未打开的同次闭爪，外围ID闪烁不清空，实际重新开合即失效。新获取、无区内证据、已有橙载荷及蓝色仍检查。
日志将 `black_shadow_ignored` 和 `safe_zone_background_orange_ignored` 分开记录。

`GripperWidthPickupSequence.step()` 在剩余编码器行程进入终点容差时进入 `STOPPING`。
预计停车距离用于诊断，响应与减速度继续约束前进速度；未到终点提前停下仍继续原计划剩余行程，不等新图或重规划。
到位后编码器／IMU静止证据有效且实测轮速已降至停稳范围，便在当前轮询给出闭爪角度。
已移除 `WAIT_ENTRY`、`entry_extension_plan()`、`step(entry_extension=...)` 及
`NearFieldGraspPlan.with_forward_distance()`，生产调用方已同步，外部调用方须删除合爪前扩展入口。
单块、多块及补夹满足各自入爪判据即立即关爪、制动，未触发则定距停稳夹取；`STOPPING` 保持已闭爪角度，停稳后发布动作结果并交接任务，`VERIFY_CARGO` 被动消费新证据。
已删除 `failed_entry_check` 分支；入爪/数量未确认及复核超时不影响运输或补夹，不将计划数量当实测抓获。
`near_entry_diagnostic()` 保留采集／发布年龄、确认进度、静止起点及截止，删除终点观察起点字段。
生产仍用 `configs/runtime.match.yaml` / `MatchSequence.step()`；
不新增设备、线程或配置，GroundPoint/mm、RawPixel及单调ns采集／发布时间语义和原资源释放方式保持。

00:31三绿运输误释放：近场profile面积进位容差改为0.20，3.20计三块，严格超过才计四块。
字段、原图面积单位及重启用法见[面积计数](../config/README.md#近场物资面积计数)，真机未验证。

单橙到终点收进未确认时保留原计划，真实停稳即合爪并消费合爪后新采集的载荷。
单个未解橙色轮廓不阻塞既有任务；旧帧/缺帧直接忽略，三帧空爪或明确违规按实际证据处理。
流程及资源/时间契约见[近场复核](../../../docs/正式流程设计.md#近场相机抓取终点与复核)，无新增线程或配置，重启生效，真机未验证。

## D1 左右交换

`MatchSequence` 及复用其运输流程的入口按类别读取独立的 D1 x 配置：
`match.safe_zone_d1_fallback_x_mm`（绿/黑）和 `match.safe_zone_d1_injured_x_mm`（单橙）。
生产仍通过 `load_runtime_config("configs/runtime.match.yaml").build_match_sequence()` 装配；
当前 YAML 已设为原终点 x 的相反数，自定义配置省略字段时也取该值；修改后重启生效。
D2 与最终投递位置继续读取原终点，y 偏移和时间契约保持原样。
不新增设备或后台资源；坐标为 `FieldPoint`（场地 mm），资源生命周期继续由 `match_runtime` 管理。
完整坐标及校准行为见[安全区视觉纠偏](../../../docs/正式流程设计.md#安全区视觉纠偏)。

`MatchSequence.near_field_plan_path_clear(plan, heading_rad, *, cumulative_distance_m=None)`
在OPENING/FORWARD阶段用冻结计划及当前编码器只检查剩余行程，STOPPING只复核当前位置；
提交前仍检查完整计划。正式runtime传本轮`EncoderTravelTracker.distance_m`，省略时取最近控制里程。
缺里程返回None，原图采集时间、资源生命周期和K0深度权威不变。重启生效，见
[22:22诊断](../../../docs/match2222载荷与抓取行程诊断.md)。

蓝色可靠半夹在部分闭爪占据时也优先微开短退，`observe_near_cargo(exclude_half_clamped_blue=True)`
仅供半夹修正的完整入爪违规检查使用；原始类别存在、预览和诊断仍保留蓝色。
短退沿用 `configs/runtime.match.yaml` 的 `match.half_clamp_illegal_retreat_distance_m`，
复核仍受同次原截止约束；完整入爪蓝色不豁免。无配置、坐标、采集时间或资源生命周期迁移。

`SupplyCargoPeak.reconcile_closed(cargo)` 以已有实测同类峰值约束未分离轮廓的面积增量，
保留当前原始目标、类别存在、面积和已分离实例；`MatchSequence` 只在同次闭爪后已经实测载荷时消费。
新获取/半夹调整和重新闭爪后的首次载荷仍直接检查；原始面积不能通过载荷更新或半夹前置检查绕回释放。
生产配置/CLI无需迁移，重启match生效；不新增设备和线程，原图像素、单调ns及资源释放契约保持。
日志的 `closed_transport_observed` 是规则消费组合，`observed` 和 `supply_area_ratios` 继续报告原始估计。

`near_cargo_presence_targets()` 按观测携带的 `blue_min_closed_overlap_fraction` /
`orange_min_closed_overlap_fraction` 过滤爪外蓝色/橙色微小擦边，`observe_near_cargo()` 与误夹留证红框共用。
两值默认均为0.05，已入爪目标继续保留；数量未解不豁免达到门限的类别存在。
载荷 `present_classes` 因此可不含爪外蓝/橙，原观测的 `danger_present` 与日志 `blue_visible` 仍为真。
`configs/runtime.match.yaml` 继续装配同一近场profile；自定义profile须按
[蓝色误夹占据范围](../config/README.md#近场蓝色误夹占据范围)迁移并重启。
蓝、橙半夹使用跨尖端和实例质量判定。`exclude_half_clamped_blue=True` 排除可用的蓝色半夹。
没有新设备、线程或相机生命周期变化，轮廓为RawPixel，采集/发布时间仍分别保留单调ns。

近场 `GripperWidthPickupSequence` 的张爪前进按剩余制动距离收速，取消总行程比例增益和最低速度爬行。
`stop_tolerance_mm` 从 `config.near_field_grasp.stop_tolerance_mm` 注入，默认及正式值2 mm；
`step(..., wheel_speeds_m_s=...)` 使用实测左右轮速预测停车，累计距离为编码器m，时间仍为单调ns。
响应时间复用动作profile的指令周期、执行响应并加遥测年龄；正常 `STOPPING` 请求零目标且 `soft_brake=False`，
未触发视觉关爪时保持张爪直到真实停稳，不补足余量。视觉触发立即关爪、`soft_brake=True`，其余路径风险继续检查。
`MatchSequence.motion_acceleration_limits` 在前进／正常停稳期间将预测减速度同步到底盘，退出后恢复原配置。
独立 `gripper-width` 入口复用 `WheelFeedbackWindow` 从遥测计算轮速并装配同一减速度，无新增线程或设备。
仅提供距离的纯逻辑调用方无法预测提前停车，但仍受速度包络及终点容差限制；合爪必须提供 `observe_motion()` 真实停稳样本。
生产入口仍用 `configs/runtime.match.yaml` / `MatchSequence.step()`；新增容差可省略，重启生效。
公式、正式参数及验收边界见[抓取速度与制动](../config/README.md#近场抓取速度与制动)。

视觉提前关爪的实际提交时刻由 `GripperWidthPickupSequence._close_command_ns` 独立保存；
`completed_timestamp_ns` 与近场机械行程采集下界都沿用该时刻，真实停稳不改写它。
停稳日志包含 `check_phase=closing_wait_stop`、采集/发布年龄、关爪提交时刻、静止证据和截止；
单块、多块及补夹的视觉触发与定距终点契约见[近场闭合判据](../../../docs/正式流程设计.md#近场相机抓取终点与复核)。

## 正式流程的电脑端对方车辆检测

`match_runtime` 按 `configs/runtime.match.yaml` 的 `opponent_remote` 复用主相机提交不可变帧，
正常模式复用既有去畸变，原图模式在网络工作线程调用同一 `CameraModel`。
工作线程按最新帧限频上传。远程客户端启动失败、服务连不上或连接中断时，本场自动关闭远程检测，控制循环继续执行本地任务。下一次启动重新连接。
正式match的本地预览及每两秒日志显示数量、采集/准备年龄和失联原因；`match-run` 保持静默。
正式控制循环把有效观测交给 `MatchSequence.observe_opponent(observation, projector, image_size)`，
其中 `image_size` 是标定分辨率。它用原帧采集时刻的位姿更新场地坐标；
`step()` 在空爪选团、远场粗接近和带货 D1 路段消费最近轨迹。
参数、命令和真实联调状态见[远程连接](../../../docs/对方车辆远程连接.md#本仓库的正式接入)。

## Jetson 正式 match 装配

`match` 和 `match-run` 默认使用 `configs/runtime.match.yaml`。
`build_camera_source()` 按各自配置创建远场和近场相机，后台感知线程通过
`AppConfig.build_inference_backend()` 创建和关闭 TensorRT 后端。
近场原图检测输出 `RawPixel`，主路使用 `CameraModel` 处理像素坐标。
观测保留各自的采集和发布时间，控制线程读取最新已发布结果。
历史 NB 配置仍含已退役字段，当前运行加载器会提示迁移。
日常命令、模型版本及真机验收见[Jetson 部署](../../../docs/Jetson部署.md)。

正式 match 以本趟 `supply_load_full` 保存物资实测判满事实，后续绿黑少计保留满载组合，不能腾出补夹容量。
`planned_full_supply_load` 单独记录三件计划；有效合爪后近场确认不足时按实际数量释放容量，场上绿黑合计够补满缺口才再次补夹，任意绿黑组合均可。
未满时允许多次补夹；不增加确认、等待或修改抓取门限。实际投放退出、误夹张爪释放或新一轮启动重置。
配置与入口不变，重启生效；蓝色、伤员混夹和超量仍按实际近场证据检查。
