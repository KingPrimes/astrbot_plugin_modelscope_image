# AstrBot 魔搭文生图插件

`astrbot_plugin_modelscope_image` 将魔搭社区的文生图 API 接入 AstrBot。可以在对话中让 AI 出图，也可以用 `/mdi` 命令或仪表盘里的专业生图工作台手动调参。

- **专业生图工作台**支持正向提示词、负向提示词、尺寸、采样步数、CFG、种子和 LoRA。尺寸预设会按配置允许的范围筛选，生成结果可直接下载。
- **图片历史**按时间分页显示专业生图、`/mdi` 和 AI 工具成功生成的图片。详情可查看原图、提示词、模型、LoRA 及实际生成参数，并下载原图。
- **模型目录**支持按名称或 ID 搜索魔搭模型、浏览封面和按版本筛选。
- **多接口**可保存多套绘图服务，设定默认接口并调整备用顺序。支持魔搭、OpenAI / NewAPI 的 Images、Chat Completions、Responses 及 Gemini 原生协议。
- **LoRA 白名单**根据当前绘图模型的基础版本筛选候选项。目录只提供系列信息时按系列筛选。
- **后台出图**让 AI 调用 `llm_modelscope_generate_image` 后可以继续对话。工作台切到其他页面时，任务也会继续执行。

## 安装与配置

需要 **AstrBot 4.30.0 或更高版本**，以及可用于魔搭 API 推理的访问令牌。 [魔搭 API 推理文档](https://www.modelscope.cn/docs/model-service/API-Inference/intro)

1. 将本项目放到 AstrBot 根目录下的 `data/plugins/astrbot_plugin_modelscope_image`，确认该目录下可直接找到 `main.py` 和 `metadata.yaml`。
2. 重载插件或重启 AstrBot，然后在 WebUI 的插件列表点击插件卡片，进入详情页并打开「文生图工作台」视图。
3. 在魔搭账号设置中获取访问令牌。进入工作台的「配置」，将令牌填入「API Key」。
4. 填写「绘图模型 ID」（`作者/模型名`），或点击「选择模型」从目录中挑选。点击「完成」回填 ID，再点击「保存配置」使它生效。

API 地址默认是 `https://api-inference.modelscope.cn/`。首次安装可以先打开工作台，出图前再填写密钥。

### 多套绘图接口

进入工作台「配置」→「绘图接口」，添加需要使用的接口，填写名称、基础地址、模型 ID 与 API Key。选定默认接口，然后通过上下移动调整备用接口顺序。原有魔搭设置自动作为一套接口，沿用之前的配置。

每套自定义接口可通过 `/v1/models` 或 `/v1beta/models` 获取模型列表。从「可用模型」选中的条目会填入模型 ID，保存配置后生效。列表可能包含其他用途的模型，请选择支持当前绘图协议的模型。接口没有模型列表时，可选择「手动指定」并直接输入模型 ID。

| 协议 | 基础地址示例 | 请求路径 | 模型配置 |
| --- | --- | --- | --- |
| OpenAI Images | `https://api.openai.com/v1` 或 NewAPI 地址 | `/v1/images/generations` | 绘图模型 |
| Chat Completions | NewAPI 或支持聊天生图的兼容网关 | `/v1/chat/completions` | 支持图片输出的模型 |
| OpenAI Responses | `https://api.openai.com/v1` 或兼容网关 | `/v1/responses` | 支持 image_generation 的主模型，可选填绘图工具模型 |
| Gemini | `https://generativelanguage.googleapis.com/v1beta` 或兼容网关 | `/v1beta/models/{model}:generateContent` | 支持原生图片输出的 Gemini 模型 |

基础地址可带 API 版本前缀，最终请求路径会自动拼接。Images 和 Responses 的默认尺寸可以填写 `1024x1024`、`1024x1536`、`1536x1024` 或模型支持的其他尺寸，Gemini 可填写 `1:1`、`16:9` 等比例。留空由接口决定。采样步数、CFG、种子、负向提示词和 LoRA 只在魔搭接口使用。配置超时以单个接口为单位。默认接口遇到可恢复故障时按备用顺序尝试，内容审核拒绝时结束当前任务。图片历史详情记录实际成功的接口和模型。当前支持文本生成单张图片。

## 使用方式

### 让 AI 出图

在对话中描述想画的内容，例如「画一只坐在窗边的橘猫，用竖版构图和柔和的晨光」。AI 可以调用 `llm_modelscope_generate_image` 并按需调整参数。工具由 AstrBot 原生后台机制执行，任务完成后的图片发送或失败通知由框架唤醒 AI 处理；`/stop`、`/reset` 的取消行为由框架管理。

出图成功后，工具同时返回文字结果、图片链接和图片画面。当前对话模型需支持图片输入，并在 AstrBot 中启用图片能力，才能查看画面；图片下载失败时会保留成功结果和链接，并告知 AI 本次未附加画面。

### 用命令出图

```text
/mdi 一只坐在窗边的橘猫，柔和的晨光
/mdi -a 16:9 -n 8 -c 1 -d 42 --neg lowres,blurry 雨后的城市夜景
```

| 参数 | 用途 |
| --- | --- |
| `-a`、`--aspect`、`--ratio` | 按比例选尺寸，例如 `16:9`、`竖版`、`方形` |
| `-s`、`--size` | 指定宽高，例如 `832x1216` |
| `-n`、`--steps` | 指定采样步数 |
| `-c`、`--cfg`、`--guidance` | 指定引导系数 |
| `-d`、`--seed` | 指定随机种子，`-1` 表示随机 |
| `--neg` | 指定负向提示词，多个词可用逗号连接且不加空格 |

### 在工作台出图

打开「专业生图」，填写提示词，按需选择尺寸、参数和 LoRA，然后点击「开始生图」。也可以在提示词输入框按 `Ctrl+Enter` 或 `⌘+Enter` 提交。

工作台按 AstrBot 仪表盘账号保存草稿、任务状态和最近一次成功生成的图片。切换页面时出图任务继续运行，返回时会恢复这些内容。状态保存在插件运行期间，重启 AstrBot 或重载插件会清空。需要长期保存的图片可点击「下载图片」。

「图片历史」由插件存放在 AstrBot 数据目录中，重启后仍可从仪表盘查看。从安装此版本后成功存档的图片开始记录，每页 12 张。最多保留 50 张或 256 MiB，达到任一上限时自动清理最早的图片。登录仪表盘的账号可查看本插件的历史，包括聊天出图的提示词。

### 添加 LoRA

1. 在「配置」中保存想用的绘图模型。
2. 打开「LoRA 白名单」，点击「选择 LoRA」浏览对应版本或系列的模型。也可以手动填写 LoRA 的模型 ID 和风格短名。
3. 将条目加入列表，再点击「保存白名单」。工作台和 AI 可使用绑定到当前绘图模型且已启用的条目。

白名单最多保存 **10** 条，单张图最多使用 **3** 个 LoRA。多选时会按默认权重归一化。

## 常用配置

| 配置项 | 作用 |
| --- | --- |
| `api_url`、`api_key` | 魔搭推理地址和访问令牌 |
| `model` | 已选绘图模型，格式为 `作者/模型名` |
| `size` | 默认图片尺寸 |
| `steps_range`、`guidance_range` | 采样步数和 CFG 的允许范围 |
| `size_range` | 宽和高各自允许的像素范围，也用于筛选工作台尺寸预设 |
| `model_preset` | 当前模型的推荐参数与给 AI 的说明 |
| `default_negative_prompt` | 推荐参数中未设置负向提示词时采用的默认值 |
| `show_params` | 控制 AI 后台出图时是否在对话中附上实际参数 |
| `timeout_seconds` | 单次出图的超时时间 |

内置推荐值为 **8 步、CFG 1**。可在「模型推荐参数」中填写 JSON，为当前模型设置不同的默认值。换模型后可按该模型支持的范围调整配置。

```json
{
  "steps": 8,
  "guidance": 1,
  "size": "832x1216",
  "negative_prompt": "lowres, blurry",
  "notes": "适合竖版构图，提示词可描述主体、环境和光线。"
}
```

「模型推荐参数」也接受纯文本，作为 AI 调参时的说明。

## 可视化视图与公开接口

页面资源位于 `views/image/`，由 `metadata.yaml` 声明为独立插件页面（`plugin_page`）。AstrBot 自动注入 `window.AstrBotPluginView`，页面等待 `bridge.ready()` 后再通过 Bridge 调用公开 Web API，无需自行加载 SDK。

LLM 工具统一命名为 `llm_modelscope_generate_image`，使用公开的 `FunctionTool` 与 `context.add_llm_tools()` 注册。保存配置或 LoRA 白名单后会重建插件持有的工具描述和参数；不访问 AstrBot 内部注册表或任务管理器。LoRA 数据目录保持为 `data/plugin_data/astrbot_plugin_modelscope_image/loras.json`。

## 许可证

本项目采用 GNU Affero General Public License v3.0。 [LICENSE](LICENSE)
