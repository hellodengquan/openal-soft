# 辅助效果槽路由拓扑与混音时序分析

> 场景对应：把回声槽（Echo 效果所在的 auxiliary effect slot）先接到混响槽（Reverb 槽），
> 再改接另一条返回母线（另一个效果槽或设备干声母线）。
> 本文基于当前工作区源码分析，所有结论均给出 `文件:行号` 依据。

---

## 1. 路由模型：两类连线、两级对象

OpenAL Soft 的效果路由由两种性质完全不同的连线构成，必须先区分开：

| 连线 | 建立方式 | 数据结构 | 指向 |
|---|---|---|---|
| **源发送（source send）** | `alSource3i(…, AL_AUXILIARY_SEND_FILTER, slotID, sendIndex, …)` | `Voice::mSend[i].Buffer`（每设备最多 `NumAuxSends` 条） | 目标槽的 **Wet 缓冲** |
| **槽目标（slot target，本扩展）** | `alAuxiliaryEffectSloti(slot, AL_EFFECTSLOT_TARGET_SOFT, targetID)` | `EffectSlot::mTarget` → `EffectSlotBase::Target` | 另一个槽；为 0 时表示设备母线 |

两级对象：

- **API 对象** `al::EffectSlot`（`al/auxeffectslot.h:51`）：持有 `mTarget`（intrusive_ptr 引用计数，`al/auxeffectslot.h:55`）、增益、脏标志等。
- **混音器对象** `EffectSlotBase`（`core/effectslot.h:51`）：持有实际的 `Wet` 混音缓冲（`core/effectslot.h:61`）、原子属性更新指针 `Update`（`core/effectslot.h:54`）和内部 `Target` 裸指针（`core/effectslot.h:65`）。

API 线程不能直接改混音器状态，而是通过无锁属性容器投递：
`EffectSlot::updateProps()` 把当前 `mTarget->mSlot` 等快照写入 `EffectSlotProps`，
再用原子交换挂到 `mSlot->Update` 上（`al/auxeffectslot.cpp:894-928`，关键行 `912`：
`props->Target = mTarget ? mTarget->mSlot.get() : nullptr;`）。
混音线程在下一渲染批次的 `CalcEffectSlotParams()` 中取走并应用（`alc/alu.cpp:597-675`）。

槽目标为 0（无下游槽）时，效果输出落到设备母线：

```cpp
// alc/alu.cpp:666-672
if(auto *const target = slot->Target)
    return EffectTarget{&target->Wet, nullptr};          // 下游槽的 Wet
auto &device = context->mDevice;
return EffectTarget{&device.Dry, &device.RealOut};       // 设备干声母线/真实输出
```

各效果在自己的 `update()` 里把该目标固化为 `EffectState::mOutTarget`
（如 `alc/effects/echo.cpp:129`、`alc/effects/reverb.cpp:1317`）。

---

## 2. 改接（reroute）的校验与提交：什么情况下"遭拒"

全部逻辑在 `alAuxiliaryEffectSloti_()` 的 `AL_EFFECTSLOT_TARGET_SOFT` 分支
（`al/auxeffectslot.cpp:520-555`）。

### 2.1 两种拒绝情形

1. **目标名无效**（`value != 0` 但 ID 不存在）：`LookupEffectSlot` 抛 `AL_INVALID_NAME`
   （`al/auxeffectslot.cpp:523` 配合 `148-153`）。异常被函数尾的 `catch(al::base_exception&)` 吞掉并存入上下文错误状态（`al/auxeffectslot.cpp:628`）。
2. **成环**：从候选目标起沿 `mTarget` 链向上走，若回到本槽则抛 `AL_INVALID_OPERATION`
   （`al/auxeffectslot.cpp:527-535`）。即只允许 **DAG/森林**，禁止任何有向环，
   自指（A→A）也在首跳即被拦截。

### 2.2 拒绝时为什么旧目标原样存活

拒绝点全部发生在任何写入**之前**：

- 异常抛出时，`slot.mTarget` 尚未被赋值；局部变量 `targetref` 随栈展开释放，
  不会留下引用（`al/auxeffectslot.cpp:537` 的 `targetref = target.newReference()` 在环检测之后）。
- 没有调用 `updateProps()`，因此 `mSlot->Update` 上没有新属性容器，
  混音器侧的 `EffectSlotBase::Target`、`mOutTarget` 都不会被触碰。
- 随后 `alGetAuxiliaryEffectSloti(…, AL_EFFECTSLOT_TARGET_SOFT)` 仍读回旧目标 ID
  （`al/auxeffectslot.cpp:727-732`）。

**旧目标的存活条件**（满足其一即持续保持路由）：

1. 改接调用返回错误（无效名或成环）——本调用不产生任何状态变更；
2. 调用值与当前目标相同：非零相同 ID 在 `al/auxeffectslot.cpp:524-525` 直接 `return`；
   已无目标时再设 0 在 `539-540` 直接 `return`；
3. 即便改接**成功**，只要旧目标对象还被其他引用持有（其他源发送、其他槽的 `mTarget`），
   它就不会被删除——删除在引用计数非零时本身就会被拒
   （`al/auxeffectslot.cpp:428-430`、`445-447`）。

### 2.3 接受时的两种提交时机

```cpp
// al/auxeffectslot.cpp:542-554
if(slot.mTarget) {            // 旧目标存在（含改到 0 / 改到别的槽）
    slot.mTarget = std::move(targetref);
    slot.updateProps(context);                       // 立即投递，强制下一混音批次生效
} else {                      // 此前无目标
    slot.mTarget = std::move(targetref);
    UpdateProps(slot, context);                      // 受延迟更新模式约束
}
```

- **替换/摘除旧目标**走 `updateProps()` 立即投递（注释说明是为了防止旧目标即将被删除，
  `al/auxeffectslot.cpp:543-546`）；
- **首次挂接**走 `UpdateProps()`：非延迟模式立即投递；延迟模式（`mDeferUpdates`）
  只置 `mPropsDirty`（`al/auxeffectslot.cpp:356-364`），等到 `alDeferUpdatesSOFT`/
  `alProcessUpdatesSOFT` 触发的 `Context::applyAllUpdates()` 统一刷新
  （`alc/context.cpp:316-340`，其中 `333` 行调 `UpdateAllEffectSlotProps`，
  见 `al/auxeffectslot.cpp:938-954`）。

混音线程拿到属性后，若发现 `Target` 变化，会把排序数组首项置空，强制本批次重新拓扑排序
（`alc/alu.cpp:603-607`），随后用新的输出目标回调效果状态的 `update()`
（`alc/alu.cpp:666-673`）。

---

## 3. 一个渲染批次内，干声与各级湿声何时抵达目标

设备每次渲染一个批次（`DeviceBase::renderSamples()`，`alc/alu.cpp:2458-2505`），
严格按下列顺序执行。"一批音频"指这一次 `SamplesToDo` 采样块。

### 阶段 0：清缓冲

- 设备 `MixBuffer` 整体清零，干声母线 `Dry` 在其中（`alc/alu.cpp:2463`）。
- 进入上下文处理后，**所有活动槽的 Wet 缓冲先全部清零**
  （`alc/alu.cpp:2242-2245`），早于任何声源混音。

### 阶段 1：属性提交（参数面，不搬采样）

`ProcessParamUpdates()`（`alc/alu.cpp:2200-2222`）依次处理上下文参数、
各槽 `CalcEffectSlotParams`（含目标变更与重排序标志）、各 voice 的 `CalcVoiceParams`。
voice 在此刻把发送缓冲指针绑定到目标槽的 Wet：

```cpp
// alc/alu.cpp:1772-1787（CalcAttnVoiceParams，另见 1714-1724 非衰减版本）
sendslots[i] = props.Send[i].Slot;
if(!sendslots[i] || sendslots[i]->EffectType == EffectSlotType::None) {
    sendslots[i] = nullptr;
    voice->mSend[i].Buffer = {};          // 空发送或 NULL 效果：不送
} else
    voice->mSend[i].Buffer = sendslots[i]->Wet.Buffer;
```

### 阶段 2：所有 voice 混音——干声与"一级湿声"同时刻产生

`ProcessContexts` 遍历全部 voice 调 `Voice::mix()`（`alc/alu.cpp:2247-2253`）。
每个声道在 `DoMix()`（`core/voice.cpp:962-1012`）内：

1. **干声**：滤波后 `MixSamples` 累加进 `voice.mDirect.Buffer`（即 `device.Dry.Buffer`，
   `core/voice.cpp:972-992`；HRTF/直通模式下指向 `RealOut`，见 `alc/alu.cpp:1644,1652`）。
2. **每条发送的湿声**：同一批采样、同一循环内，分别滤波后 `MixSamples` 累加进
   `voice.mSend[i].Buffer`——也就是第 i 个目标槽的 Wet（`core/voice.cpp:995-1008`）。

因此，**干声与送入回声槽的一级湿声在阶段 2 内同时抵达各自的第一落点**
（Dry 缓冲 / 回声槽 Wet 缓冲）；二者只是写往不同缓冲，没有先后依赖。
混音是纯累加语义：`out += in * gain`（`core/mixer/mixer_c.cpp:182,200`），
为多条支路汇入同一缓冲提供了物理基础。

### 阶段 3：拓扑排序，然后逐级跑效果——各级湿声按层级依次抵达

排序保证"槽排在其目标之前"（`alc/alu.cpp:2255-2297`）：

- 先把无目标槽分区到数组末尾，再从末尾向前逐层把"指向下一层已排序槽"的槽分区出来
  （`2267-2296`）。无环前提（见 §2.1）保证该排序一定成立，且至少有一个无目标槽
  （`Ensures`，`2272`）。
- 然后按排序顺序逐槽 `state->process(SamplesToDo, slot->Wet.Buffer, state->mOutTarget)`
  （`alc/alu.cpp:2299-2303`）。

对"回声槽 E → 混响槽 R → 设备母线"这条链，本批次内的抵达时刻为：

| 时刻 | 动作 | 数据落点 |
|---|---|---|
| 阶段 2 | voice 把干声写入 Dry；把发送信号写入 **E.Wet** | Dry、E.Wet |
| 阶段 3，先处理 E | Echo 读 E.Wet，经双抽头延迟/反馈后，`MixSamples` 写入 `mOutTarget`＝**R.Wet**（`alc/effects/echo.cpp:134-176`） | R.Wet 收到 **二级湿声** |
| 阶段 3，后处理 R | Reverb 读 R.Wet（其中已含 E 的输出），早期反射+后期混响后写入 `mOutTarget`＝**Dry**（`alc/effects/reverb.cpp:1840-1872`，`mixOut` 同样累加） | Dry 收到 **三级湿声** |
| 阶段 4 | 后处理（Ambisonic 解码/UHJ 等）把 Dry 变为 RealOut，再限幅、距离补偿、抖动（`alc/alu.cpp:2482-2502`） | 设备输出 |

要点：

- **同一批次内**，一级湿声（阶段 2）→ 二级湿声（E 处理完）→ 三级湿声（R 处理完）
  在同一采样块上串行就位，全部在该批次写出设备前完成，不需要等下一批次。
- 效果自身的时间性处理（Echo 的延迟线与 Feedback、Reverb 的衰减尾巴）是效果**内部状态**，
  跨批次持续存在。例如 Echo 的反馈只在自己的 `mSampleBuffer` 里循环
  （`alc/effects/echo.cpp:157-167`），不构成额外的槽级跳数；上一批残留在延迟线里的信号
  会在后续批次继续吐出，但每一批次对外的槽间跳转次序仍由阶段 3 的排序决定。
- **NULL 效果是黑洞**：`NullState::process()` 空实现（`alc/effects/null.cpp:67-71`），
  槽里收到的信号不再向下游传递；同时 voice 对 `EffectType::None` 的槽根本不建立发送
  （`alc/alu.cpp:1717,1773`）。

### 阶段 4：母线后处理与输出

Dry 经 `mPostProcess` 得到 RealOut（可能与 Dry 别名），再过 Limiter、声道距离延迟、
抖动后写入设备（`alc/alu.cpp:2485-2502`）。
例外：**Dedicated 效果**在无槽目标时可直接写 `RealOut`（中置/LFE 直连，
`alc/effects/dedicated.cpp:93-113`），绕过 Dry 累加；但一旦它有槽目标，
`target.RealOut` 为空，只能走目标槽 Wet（`alc/alu.cpp:668-669`）。

---

## 4. 改接遭拒后，下一批声音实际经过的顺序

遭拒意味着 §2.2 的所有写入都没发生，混音器视角下拓扑**与调用前完全相同**。
因此下一批次（以及之后每一批次，直到一次成功的改接）走的还是旧链路：

```
源 ──干声──────────────────────────────► Dry ──► 后处理 ──► RealOut
 │
 └─发送 i─► E.Wet ──Echo.process──► R.Wet ──Reverb.process──► Dry
                  （旧 mOutTarget 仍指向 R.Wet，未被改写）
```

具体地，下一批次的顺序仍是 §3 的阶段 0→1→2→3→4；阶段 3 的排序数组没有被失效
（只有成功改接才会在 `CalcEffectSlotParams` 里置空首项，`alc/alu.cpp:606-607`），
所以连重排序都不会发生，沿用缓存顺序，E 依旧先于 R，R 把结果累加进 Dry。

"旧目标存活"在代码层面由三点共同保证：

1. API 对象 `slot.mTarget` 保持非空且仍指向旧槽（异常发生在赋值前）；
2. 旧槽因被 `mTarget`（intrusive_ptr）引用，`mRef > 0`，删除请求会被拒
   （`al/auxeffectslot.cpp:428-430`）；
3. 混音器侧 `EffectSlotBase::Target` 与效果状态的 `mOutTarget` 未收到任何更新，
   保持上一次成功 `update()` 时固化的指向。

只有当后续一次改接**成功**后，下一个渲染批次才会：在阶段 1 应用新 `Target`、
失效并重做排序、把 `mOutTarget` 改指新母线（例如另一个槽 S 的 Wet 或设备 Dry），
此后批次顺序变为 `源 → E.Wet → S.Wet → … → Dry`。

---

## 5. 多条支路汇入同一槽（汇聚拓扑）

这是合法且常见的配置，汇聚点可以出现在三个层面，全部依赖"清缓冲 + 纯累加"两件事保证正确性。

### 5.1 多个源 / 多条发送汇入同一槽

- 不同 voice 的发送、甚至同一 voice 的不同 send 索引，都可指向同一个槽
  （发送参数只是保存槽指针，`al/source.cpp:2040-2094`；voice 侧绑定 Wet 指针，
  `alc/alu.cpp:1786`）。
- 阶段 2 中各 voice 先后把信号**累加**进同一个 `slot.Wet.Buffer`
  （`MixSamples` 的 `out += in*gain`，`core/mixer/mixer_c.cpp:182,200`）。
- 该 Wet 在阶段 0 已被清零（`alc/alu.cpp:2243-2245`），所以每批次从干净状态开始累加，
  不会跨批次累积。

### 5.2 多个上游槽汇入同一个下游槽

例如 A→C、B→C、C→Dry。A、B 的 `mOutTarget` 都指向 `C.Wet`
（由 `alc/alu.cpp:668-669` 统一构造）。排序保证 A、B 都排在 C 之前
（分区算法对同一目标的多个上游一视同仁，`alc/alu.cpp:2281-2296`），
于是阶段 3 中 A.process 与 B.process 先后把各自结果累加进 C.Wet，
随后 C.process 一次读入**两路之和**再处理。上游 A、B 之间若无连线则互不要求先后，
排序只保证它们都先于 C。

### 5.3 干声与末级湿声在 Dry 上汇聚

任何无槽目标的槽，其效果输出都累加进 `device.Dry`（`alc/alu.cpp:670-671`），
与所有 voice 的直连干声、以及其他末级槽的输出在 Dry 中线性叠加，
最后一起进入阶段 4 的后处理。

### 5.4 汇聚带来的两个可观察后果

1. **增益线性叠加**：同一槽 Wet 收到的所有支路按各自 gain 相加，效果处理只发生一次
   （C 只 process 一次，处理的是合计信号），不会按支路数重复处理。
2. **失效边界**：指向**未激活**槽（尚未加载任何效果、不在 `mActiveAuxSlots` 中）的目标，
   不会出现在活动槽数组里（活动集由 `AddActiveEffectSlots` 维护，
   `al/auxeffectslot.cpp:202-241`，仅在首次加载效果时加入，`498-505`）。
   此时上游槽的输出写进该槽的 Wet 却没有任何 `process()` 消费它——信号在该支路终止；
   排序算法把这类槽留在数组前部（`alc/alu.cpp:2284-2289` 的 break 分支），不影响其余链路。
   此外，`AL_EFFECT_NULL` 槽即使处于活动状态也不传递信号（§3）。

---

## 6. 结论速查

1. **批次内时序**：清缓冲 → 提交属性/绑定发送 → 所有 voice 同时产出干声（Dry）与一级湿声（各槽 Wet）
   → 按"先槽后目标"的拓扑顺序逐槽处理，湿声逐级向下游 Wet 或 Dry 累加 → Dry 后处理输出。
   回声→混响链的二、三级湿声在**同一批次内**串行就位，效果内部延迟/反馈尾巴则跨批次延续。
2. **改接遭拒**（无效名 `AL_INVALID_NAME` / 成环 `AL_INVALID_OPERATION`）：
   一切写入发生在校验之后，异常路径不改 `mTarget`、不投递属性、不动 `mOutTarget`；
   旧目标凭"未改的路由指针 + intrusive_ptr 引用阻止删除 + 混音器无更新"三条继续存活，
   下一批次仍按旧顺序 `E.Wet → R.Wet → Dry` 传输。
3. **成功改接**：替换型改接立即投递、首挂接受延迟更新约束；下一批次阶段 1 生效、
   强制重排序并改写 `mOutTarget`，新链路从该批次起生效。
4. **多支路汇入同一槽**：Wet 每批次先清零、所有汇入均为增益后累加，
   汇聚槽只处理一次合计信号；多上游汇入同一下游时排序保证全部上游先于下游执行；
   干声与所有末级湿声最终在 `device.Dry` 线性汇聚（Dedicated 直连 RealOut 为例外）。
