# NeMo2 Android

目标为 Android 10 及以上、arm64-v8a 和 Vulkan 1.1。引擎可嵌入普通 Activity，也提供独立 Player。示例的几何体、纹理和光照由代码生成。引擎构建与测试不依赖任何商业项目。

## Android releases

The Release workflow builds `NeMo2-Player-<version>-android-arm64.apk`. Select
`android-arm64` on the default branch to verify a signed package without publishing a tag.
Sample and plugin test APKs remain in Build.

Configure each publishing repository once. Store a single-key PKCS#12 keystore as the
single-line Base64 secret `ANDROID_KEYSTORE_BASE64` and its password as the secret
`ANDROID_KEYSTORE_PASSWORD`. Use the same password for the key and store. Set the
repository variable `ANDROID_CERT_SHA256` to the signing certificate's 64 hex digits
without separators. Keep a secure backup of the key and password outside the repository.
Without the variable, full releases warn and continue with desktop packages only.
A missing key or certificate mismatch with the variable set blocks publication.

Keep the application ID and signing certificate stable. The CMake project version
`major.minor.patch` maps to `major * 1000000 + minor * 1000 + patch` with minor and
patch below 1000. Increment it for each release. A build signed with a different
debug key cannot be upgraded in place.

## 源码构建

在 NeMo2 仓库根目录运行。需要递归检出的子模块、Python 3.11、CMake 3.25 或更新版本、Ninja、JDK 21 和 Android SDK。设置 JAVA_HOME、ANDROID_HOME，安装平台 android-36、Build Tools 36.0.0 和 NDK 28.0.12674087。下面的 PowerShell 命令将所有构建输出放在仓库外。

~~~powershell
$out = [IO.Path]::GetFullPath("$PWD/../build-nemo-android")
python android/tests/check.py --out "$out/tests"
python android/build.py --out $out --app android/sample --app android/player
~~~

默认下载 SDL 3.4.22 及 VxMath 清单指定的 Noto 字体，逐一校验 SHA-256。离线构建可追加 `--sdl-archive <SDL3-3.4.22.tar.gz> --fonts <字体目录>`。字体目录需包含 `Source/VxMath/fonts/sources.json` 中的五个文件。SDL 补丁仅应用于输出目录内的源码副本。升级补丁后使用新的输出目录。只改 Java 时可在完成一次原生构建后追加 `--package-only`。

脚本构建 Release 原生库，检查共享库的架构、SONAME、依赖、插件导出和 16 KB 段对齐，创建 AAR，再用解出的 SDK 单独编译示例。最后使用 Android SDK 工具打包、签名并检查调试 APK。输出目录中的 debug.keystore 仅用于开发，不应发布。

| 输出 | 用途 |
| --- | --- |
| nemo2.aar | Java 类、共享引擎、Prefab 模块、CMake 配置、字体和许可证 |
| modules.json | 所选运行库、版本、哈希、依赖和 ELF 对齐 |
| org.nemo2.sample-debug.apk | 使用源码构建的双视图场景 |
| org.nemo2.player-debug.apk | 独立 CMO 与 NMO 播放器 |
| sdk、consumer、consumer-build | 解出的 AAR、单独编译的示例源码及其输出 |
| engine/lib | 未做 APK 精简处理的原生库，供本地诊断 |

## Android Studio 和预编译 SDK

先执行上面的构建，再用 Android Studio 打开本目录。这里使用 Gradle 9.3.0 和 Android Gradle Plugin 9.0.0。可通过本机 Gradle 执行以下命令。`nemoOut` 必须指向生成 AAR 的绝对路径。

~~~powershell
gradle -p android --project-cache-dir "$out/gradle-cache" "-PnemoOut=$out" assembleDebug
~~~

Gradle 的 sample 工程使用单独编译的 SDK 示例库。CLI 与 Gradle 默认可能使用不同的调试签名，请在同一测试设备上使用一致的密钥。Gradle 产物在 `gradle/<模块>/outputs/apk/debug` 下。

接入自己的应用时，将 AAR 加入应用依赖。C++ 使用方可解开同一 AAR，把 `nemo2_DIR` 指向包含 `nemo2-config.cmake` 的目录。`sample/Consumer.cmake` 演示了链接 `nemo2::nemo_android` 的方式，传递 CK2、VxMath、SDL3、SIMDe 的头文件和编译选项。采用 C++17 和 `c++_shared`，最终应用应提供一份同版 NDK 的 libc++_shared.so。AAR 不携带这份运行库。当前自动验证覆盖此 CMake 配置，尚未独立验证仅靠 Gradle Prefab 自动导入的编译选项。

## 宿主约定

- 在界面线程创建 `NemoView.scene(activity, library, slot, onError)`。传入库名主体，由已打包的库导出 `NemoGetSceneAPI`。每个视图分配不同的存档键。无需恢复时省略 slot。
- Activity 在 onResume 和 onPause 调用 `setForeground`，在 onDestroy 调用 `close`。`setPaused` 单独控制当前实例。参见 [SampleActivity](sample/src/main/java/org/nemo2/sample/SampleActivity.java)。
- 同一进程共用 SDL 线程和插件注册表，各视图持有 CKContext、窗口及渲染上下文。Surface 重建时保留场景、CKRenderContext、根视点和背景材质，仅重建窗口及渲染设备。回调在引擎线程运行，不能同步等待 UI 线程。detach 到下一次 attach 之间不得使用渲染设备。
- 每个会话独立保存 VxMath 浮点控制字。切换视图时，宿主在调用输入源或执行场景代码前恢复该会话的精度。
- 解绑期间暂停该视图的输入。窗口重绑失败时，在下一次显示回调重试一次。再次失败或场景的 `attach` 返回失败时，通过 `onError` 通知应用并保留会话，等下次 Surface 变化再绑定。宿主不会自动重试场景回调。
- Surface 解绑时，Android 版 SDL 为当前会话保留 Vulkan 图形管线缓存数据（最多 8 MiB）。重绑时新设备用这些数据创建自己的 `VkPipelineCache`。缓存不可用时按原路径创建管线。缓存不写入磁盘或检查点，关闭会话时释放。
- `NemoView.composition` 接收项目入口、资源根、可写目录和搜索路径。应用可用 `NemoGetProjectAPI` 在场景启动前处理自己项目的脚本。项目数据不提供可执行库。 TT 的 LoadCMO 和 RestartCMO 在帧结束后交给 `setOnProjectRequested`。`ProjectActivity` 已接入，独立嵌入的宿主应注册此回调。
- `ProjectActivity` 提供系统 ZIP 和目录选择器、导入与入口选择。限制解包后 2 GiB、32768 项、32 层路径。导入到新目录并通过应用校验后才切换当前版本。校验阶段失败保留旧版本，后续运行时加载错误不会自动回退。
- VirtoolsLoader 内置，CK2_3D 加载 SDL_GPU 光栅器，其余动态模块来自 CMake 生成的同一清单。场景、项目和快照接口分别检查结构大小和版本。
- 独立 Player 支持选择场景入口、对象列表、暂停、单帧、步入、步过、步出和局部值查看。启动时检查系统声明的 Vulkan 版本，创建失败时返回 SDL 错误。成功后 SDL 日志包含实际 GPU、着色器格式和深度格式。对象窗口显示视口、绘制图元、CK 处理耗时和行为计数。对象概览仍限制每类 128 项。
- 在“Debug”中打开“Behavior graph”，从当前调试节点或顶层脚本开始查看。实心圆表示激活。点击子节点进入下一层，点击连线跳到目标节点。Δ 后面分别是当前和初始延迟。每页最多 32 行，可从当前节点设置执行次数断点。浏览中按需读取状态，暂停后查看可保持各页一致。尚未实现表达式断点和图形化连线编辑。
- 仅模型的文件使用独立相机，按网格世界包围盒和窗口比例取景。拖动旋转，双指缩放，停止操作后不持续请求帧。此模式不执行脚本，隐藏暂停和调试按钮。没有三维网格时仍能查看对象。
- 通用 Player 按导入来源 URI 和入口相对路径隔离存档。同一来源重新导入可继续使用原存档，改用另一目录或 ZIP 会分配独立存档。旧版已导入的项目仍沿用原位置。
- 脚本工作目录从入口所在目录开始。数据库按工作目录区分同名文件，settings.ini 固定在入口存档目录。搜索目录和读写边界由 CKPathManager 管理。含父目录的相对存档引用必须先解析到导入树内的现有文件，再按其规范化相对路径映射至存档目录。

## 插件兼容性和启动失败处理

宿主在 `CKStartUp` 后使用 CK2 原生的 `RegisterStaticPlugin` 注册内置读取器，并逐个使用 `RegisterPlugin` 加载随包共享库。模块列表由 CMake 运行库目标生成。打包检查 ARM64、SONAME、ELF 依赖、段对齐和 `CKGetPluginInfo` 导出。插件需要与当前 SDK 和工具链匹配，打包检查无法证明任意第三方 C++ 库的二进制兼容性。

创建第一个 CKContext 前，宿主用 `FindComponent` 检查组件 GUID 冲突，并检查读取器入口。匿名行为集合沿用 CK2 的处理方式。行为原型重名时由 CK2 按原有名称和版本规则处理。项目自身依赖仍由 CK 文件加载流程解析。

首次启动注册失败时，宿主保留诊断，调用 `CKShutdown` 和 `SDL_Quit` 释放本次启动的资源。下次打开可以重新启动。后续视图共享已注册的组件，单个项目打开失败不触发其他会话的重新注册。这里不提供运行时热替换，也无法撤销插件自行产生的外部副作用。

在 Player 中选择“Project → Loaded plugins”，查看模块、组件序号、GUID、版本和行为总数。选择“Project → Diagnostics”，查看当前会话最近的 CK 控制台信息和行为记录。资源搜索失败也会列出，某些脚本允许资源缺省。打开文件时缺少插件会报告入口名、类别和 GUID。

“Project → Script settings”列出当前项目实际使用 TT_ReadRegistry 查询的单值设置，最多 128 项，保存在入口对应的私有 settings.ini。保留原有脚本的失败分支，缺失的值由项目使用者按项目约定填写。支持整数、浮点数、布尔值 0 或 1，以及不超过 255 字节的 UTF-8 字符串。保存后读回确认，可选择重新打开项目。重新打开会结束当前会话，数组存档不在编辑范围内。

### 在 Android 上复测回滚

独立测试应用从 SDK 加载 AVIReader，使用 CK2 的静态注册入口注入同 GUID 的测试组件。确认宿主拒绝冲突后调用 CKShutdown。在同一进程重新启动，检查注册表已清空并能重新加载读取器。测试代码仅随测试应用构建。

~~~powershell
python android/build.py --out $out --package-only --app android/tests/plugins
adb install -r "$out/org.nemo2.plugintest-debug.apk"
adb shell am start -S -W -n org.nemo2.plugintest/.PluginTest
adb logcat -d --pid=$(adb shell pidof -s org.nemo2.plugintest) -s NeMo2.PluginTest:I
~~~

成功时界面和日志显示 `Plugin conflict, rollback and retry passed`。

同一测试包的 `SessionTest` 先运行一个视图，再启动第二个视图。两个场景分别在帧回调中设置 53 位和 64 位精度，在下一次输入回调中检查上帧的精度。连续切换 8 次后，日志应显示 `Independent 53-bit and 64-bit precision passed`。

~~~powershell
adb shell am start -S -W -n org.nemo2.plugintest/.SessionTest
adb logcat -d --pid=$(adb shell pidof -s org.nemo2.plugintest) -s NeMo2.SessionTest:I
~~~

启动同一测试包的 `.SurfaceTest` 可验证窗口重绑失败时的错误通知和恢复。一个视图解绑后，另一个视图发送 120 次按键变化。测试检查解绑视图没有收到这些输入，场景拒绝绑定时只执行一次回调，恢复后仍能收到自己的按键。成功时 `NeMo2.SurfaceTest` 输出 `Surface recovery and input isolation passed`。

## 旧项目的显示与资源加载

Android 光栅器在已有的后备分辨率上枚举 32 位和 RGB565 两种逻辑颜色深度。TT 脚本使用驱动提供的模式列表和索引。Android 仍然管理实际 Surface，宿主记录脚本选择，不切换物理屏幕。

脚本可以先显示 2D 对象，再加载影片或动态位图。主纹理尺寸尚未就绪时，仅跳过该对象当次绘制，保留子对象和回调。纹理具备有效尺寸后仍会报告绑定和绘制错误。销毁对象时，渲染上下文通过 CK 的删除通知同步清理 2D 和 3D 列表，避免窗口重建时再次访问已删除的对象。

## 音频和输入

普通按键使用 `view.sendKey(scancode, down)`。需要按帧采样的连续控制可用 `view.setKeySource(scancodes, source)`。引擎线程在每帧处理前传入上次的按键状态，回调返回新状态，第 i 位对应 `scancodes[i]`，最多 32 个键。回调应只读取线程安全的输入状态，避免访问 Android 视图。失焦时在 `releaseControls()` 中清空控制状态。传入空回调 `null` 可释放这些键并停止采样。

Android 宿主使用系统 AudioFocusRequest。第一次检测到 CK 播放才申请焦点，静音场景和模型预览不会主动申请。多个视图共享一次请求，短音效之间保留一秒。最后一个播放视图暂停、解绑、关闭或进入后台时立即释放。每个上下文只暂停自己的 SDL 逻辑设备，保留音频流、脚本暂停状态和监听器增益。焦点暂时丢失时静音，收到恢复通知再放音，场景继续推进。永久丢失或请求失败后，当前连续播放保持静音，下一次开始播放再尝试申请。

应用可以用自己的 EditText 调用 `view.commitText(text)`，也可使用 `view.promptText("Input", "", 256, view::commitText)`。系统负责选词、编辑和取消。仅在运行中提交最终值，每次最多 4096 个 UTF-16 代码单元，不含空字符。当前 CKContext 广播 `OnTextInput`，参数 0 是 UTF-8 的 CKPGUID_STRING，由消息管理生命周期。使用常规消息等待机制接收，示例见 [Example.cpp](sample/Example.cpp)。不把输入法组合中的字符串发给脚本。只读取键盘扫描码的旧项目可选择 `view::typeLegacyText`，仅支持 A–Z、数字和空格。

## Android 先保留实例，再按需恢复

| 发生的事件 | 由谁持有状态 | 返回时的行为 |
| --- | --- | --- |
| Home、锁屏、切换应用，进程仍在 | 当前视图所持的原生 Session | 暂停和恢复调度，清理旧触点，保留原有 CKContext、IVP 世界和调试状态 |
| 同一原生窗口调整尺寸，Surface 格式不变 | 同一 Session | 更新该窗口的 SDL 尺寸和交换链，调用 CKRenderContext::Resize，保留渲染设备 |
| Surface 被回收、原生窗口被替换或格式改变 | 同一 Session | 由 CKRenderManager 解绑旧窗口，再将原渲染上下文绑定到新窗口。暂停的视图只重绘 |
| 配置变化导致 Activity 重建 | Android 的非配置实例对象 | 旧视图等本窗口操作结束，原生解绑和实例交接按顺序在引擎线程进行。新 Activity 接手同一个原生实例，重建控件和监听器 |
| 系统回收进程后恢复任务 | Android 的 Bundle、应用存档和可选检查点 | 校验项目版本及入口，在新进程打开同一项目并恢复暂停标志。原生内存已失效 |

独立宿主参见 [ProjectActivity](runtime/src/main/java/org/nemo2/android/ProjectActivity.java)。嵌入场景参见 [SampleActivity](sample/src/main/java/org/nemo2/sample/SampleActivity.java)。界面线程调用 `NemoView.retain()` 后，旧视图即失效。通过 `onRetainNonConfigurationInstance()` 返回交接对象，在新 Activity 的 onCreate 中读取并调用 `attach(activity, onError)`。交接对象只能消费一次，若放弃接管则调用 close。它不持有旧 Activity、Surface 或 UI 回调。普通返回、主动退出或关闭实例时调用 close。

Bundle 只携带能重建界面的小量值。切勿把原生句柄、场景二进制或资源放进 Bundle。进程重建时仅在当前已导入项目中匹配原入口，项目被替换或入口不存在时回到选择页。系统最近任务恢复与用户强行停止后重新启动有不同的生命周期。

## 可选的跨进程检查点

`NemoGetCheckpointAPI` 是可选的场景回调。保存固定长度且可重建的值，最大 4 MiB，不得保存进程指针。引擎在完整帧后每 30 秒请求一次，暂停、进入后台或解绑时也会请求。应用可调用 `requestCheckpoint()`。后台线程合并请求，写临时文件、同步并原子替换。读回时检查格式、大小、CRC 和场景版本。示例保存两个相机各自的角度。Activity 接管原实例时跳过读盘恢复。

### 原生实验接口

默认构建不编译 CK2 和 IVP 实验快照。确需使用时，在原生构建中设置 `-DCK2_ENABLE_RUNTIME_SNAPSHOT=ON`，或为 Android 源码构建增加 `--runtime-snapshot`。这与应用自行提供的检查点接口相互独立。计时使用 CKTimeManager 原有步长限制。

CK2 提供 [CKRuntimeSnapshot](../Source/CK2/include/CKRuntimeSnapshot.h)。只有需要进程外持久化且可以重建相同初始场景的应用才使用此接口。调用者提供非零资源与脚本版本号。采集在完整帧边界进行，失败保留输出缓冲区已有内容。恢复必须使用独立、暂停、已完成初始化的候选上下文。只在全部模块成功后切换，失败时销毁候选实例。恢复器会核对校验和、版本、对象目录和模块声明。它保存时间、随机序列、支持的参数、行为激活、延迟连线、后续帧队列、消息与等待者。任意对象创建、删除、动态数组及插件私有数据不能假设已覆盖。

固定物理场景可在世界初始化后调用 [PhysicsRT_BeginSnapshot](../Source/BuildingBlocks/physics_RT/PhysicsSnapshot.h)，将返回的 CKSnapshotSection 传给 CK2。原场景和恢复场景都需要执行这一步。IVP 按记录的步长、重力和速度变化重建求解器状态，逐步核对刚体结果，再恢复延迟接触。上限为 36000 个物理步和 131072 项速度变化。动态物体增删、未决原生回调或不同的初始约束可能使采集或恢复失败。普通 Activity 切换不启用这套记录。它尚未作为任意 CMO 或游戏的自动续玩格式。

实验格式 CKS2 增加了每个场景的对象激活状态，IVP 区段版本 2 增加了每步重力。旧版实验快照需要重新采集。应用自行提供的检查点格式不受影响。

## 复验

在独立的测试设备上安装示例后运行以下命令。脚本会重启示例进程并按 Home 键，检查两个视图均绘制首帧、两个快照均已更新且新进程成功恢复。`--rebind-emulator` 检查暂停视图重绑后有画面且帧号不变，另一个视图继续运行。声音需单独验证。日志标签为 NeMo2 和 NeMo2.CK。

~~~powershell
adb -s $serial install -r "$out/org.nemo2.sample-debug.apk"
python android/tests/sample_smoke.py --serial $serial
python android/tests/sample_smoke.py --serial $serial --resume-cycles 20
python android/tests/sample_smoke.py --serial $serial --text-emulator --rebind-emulator --rotate-emulator
~~~

`--resume-cycles` 用 Home 将示例切到后台，再打开同一 Activity。每轮要求进程不变、两个视图在新 Surface 上取得图像并继续推进帧计数。测试期间保持设备解锁、方向不变。Android 在非阻塞取图时可能记录 `dequeueBuffer timed out`。图像暂不可用时让出渲染线程，下一帧重试。可用同一窗口的尺寸日志检查是否将暂时缺帧误判为尺寸变化。

带有模拟器选项的测试仅用于独立模拟器。`--text-emulator` 点击示例标题并提交带中文和表情的相机名，再长按两个标题，从对象报告核对只有选中相机改名。`--rotate-emulator` 临时改变旋转锁定，确认两个原生会话都在新窗口中恢复，再还原旋转设置。验证系统回收时，先手动暂停左窗，回到桌面，用 `adb -s $serial shell am kill org.nemo2.sample` 结束后台进程，再从最近任务返回。应看到左窗处于暂停、右窗继续转动。
