# AstrBot 魔搭文生图插件

`astrbot_plugin_modelscope_image` 为 AstrBot 接入魔搭社区和自定义 API 文生图服务。可以在对话中让 AI 出图，也可以用 `/mdi` 命令或仪表盘里的工作台手动调参。

- **工作台**提供「魔搭生图」和「API 生图」两个页面。魔搭页可调尺寸、步数、CFG、种子和 LoRA。API 页可选接口，并显示该协议支持的参数。
- **图片历史**按时间分页显示工作台、`/mdi` 和 AI 工具成功生成的图片。详情可查看原图、提示词、模型、LoRA 及实际生成参数，并下载原图。
- **模型目录**支持按名称或 ID 搜索魔搭模型、浏览封面和按版本筛选。
- **多接口**可保存多套绘图服务，设定默认接口并调整备用顺序。支持魔搭、OpenAI / NewAPI 的 Images、Chat Completions、Responses、Gemini 及梦飞 Imagifly。
- **LoRA 白名单**根据当前绘图模型的基础版本筛选候选项。目录只提供系列信息时按系列筛选。
- **后台出图**让 AI 调用 `llm_modelscope_generate_image` 后可以继续对话。工作台切到其他页面时，任务也会继续执行。

## 安装与配置

需要 **AstrBot 4.30.0 或更高版本**和所选绘图服务的 API Key。只使用自定义 API 时可跳过第 3、4 步，直接配置绘图接口。使用魔搭时请参阅[魔搭 API 推理文档](https://www.modelscope.cn/docs/model-service/API-Inference/intro)。

1. 将本项目放到 AstrBot 根目录下的 `data/plugins/astrbot_plugin_modelscope_image`，确认该目录下可直接找到 `main.py` 和 `metadata.yaml`。
2. 重载插件或重启 AstrBot，然后在 WebUI 的插件列表点击插件卡片，进入详情页并打开「文生图工作台」视图。
3. 在魔搭账号设置中获取访问令牌。进入工作台的「配置」，将令牌填入「API Key」。
4. 填写「绘图模型 ID」（`作者/模型名`），或点击「选择模型」从目录中挑选。点击「完成」回填 ID，再点击「保存配置」使它生效。

API 地址默认是 `https://api-inference.modelscope.cn/`。首次安装可以先打开工作台，出图前再填写密钥。

### 多套绘图接口

进入工作台「配置」→「绘图接口」，添加需要使用的接口，填写名称、基础地址、模型 ID 与 API Key。选定默认接口，然后通过上下移动调整备用接口顺序。原有魔搭设置自动作为一套接口，沿用之前的配置。

OpenAI 兼容接口及 Gemini 可通过 `/v1/models` 或 `/v1beta/models` 获取模型列表。Imagifly 使用 `/api/v1/images/models`。从「可用模型」选中的条目会填入模型 ID，保存配置后生效。列表可能包含其他用途的模型，请选择支持当前绘图协议的模型。接口没有模型列表时，可选择「手动指定」并直接输入模型 ID。

| 协议 | 基础地址示例 | 请求路径 | 模型配置 |
| --- | --- | --- | --- |
| OpenAI Images | `https://api.openai.com/v1` 或 NewAPI 地址 | `/v1/images/generations` | 绘图模型 |
| Chat Completions | NewAPI 或支持聊天生图的兼容网关 | `/v1/chat/completions` | 支持图片输出的模型 |
| OpenAI Responses | `https://api.openai.com/v1` 或兼容网关 | `/v1/responses` | 支持 image_generation 的主模型，可选填绘图工具模型 |
| Gemini | `https://generativelanguage.googleapis.com/v1beta` 或兼容网关 | `/v1beta/models/{model}:generateContent` | 支持原生图片输出的 Gemini 模型 |
| 梦飞 Imagifly | `https://imagifly.net/api/v1` | `/api/v1/images/generations` | 从图片模型目录选择，例如 `gpt-image-2` |

基础地址可带 API 版本前缀，最终请求路径会自动拼接。Images 和 Responses 的默认尺寸可以填写 `1024x1024`、`1024x1536`、`1536x1024` 或模型支持的其他尺寸，Gemini 可填写 `1:1`、`16:9` 等比例。留空由接口决定。CFG、种子和 LoRA 只在魔搭接口使用。配置超时以单个接口为单位。默认接口遇到可恢复故障时按备用顺序尝试，内容审核拒绝时结束当前任务。图片历史详情记录实际成功的接口和模型。

### 梦飞 Imagifly

在「配置」中添加接口，协议选「梦飞 Imagifly」，新接口会自动填入官方地址。输入 API Key，点击「获取模型」并选择图片模型。需要让 AI 使用时，将它设为默认接口并保存。

接口配置可设置默认宽高比、画质（`standard` / `high`）、分辨率档位（`1k` / `2k`）、负向提示词及推理步数（正整数或 `low` / `standard` / `high`）。「API 生图」页和 AI 工具可以覆盖本次参数。工具字段依次为 `aspect`、`quality`、`resolution_tier`、`negative_prompt`、`steps`。分辨率和步数的支持情况以模型目录为准。

每张图片单独提交，插件每 3 秒查询一次任务状态。平台受理后扣除积分，超时后请先查看平台任务记录再决定是否重新提交。使用参考图时，每张最多 10 MiB，数量上限还取决于模型。平台可能自动切换到支持参考图的模型。详情见 [Imagifly 图片生成文档](https://imagifly.net/docs/zh/api/images)和[错误处理说明](https://imagifly.net/docs/zh/getting-started/errors)。

## 使用方式

### 让 AI 出图

在对话中描述想画的内容，例如「画两张坐在窗边的橘猫，用竖版构图和柔和的晨光」。默认接口是魔搭时，AI 使用 `llm_modelscope_generate_image`。默认接口是自定义 API 时，AI 使用 `llm_api_generate_image`，可传宽高比和接口支持的画质。两种工具都接受 `count`，不填写时生成 1 张，单次上限默认为 2 张，可在配置里设为 1 到 10 张。工具在 AstrBot 后台逐张生成，部分失败时返回已生成图片。`/stop`、`/reset` 的取消行为由框架管理。

在工作台「配置」→「魔搭接口与通用设置」中可以切换「允许 LLM 查看生成图片」，保存后生效。默认开启，当前对话模型需要支持图片输入并在 AstrBot 中启用图片能力，才能查看画面。

关闭后，魔搭和自定义 API 绘图工具都只向 LLM 返回文字结果，不附生成图片或图片链接。插件仍向用户发送图片并保存历史。开关不影响用户主动上传的图片、参考图编辑、`/mdi` 命令或工作台预览，也不会移除已有对话中的图片。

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

「魔搭生图」使用魔搭模型和 LoRA 白名单。「API 生图」可选择任一已保存的 API 接口，分别保存草稿与最近结果。Images 和 Responses 支持像素尺寸、宽高比和画质。显式填写像素尺寸时尺寸优先，宽高比会转换为模型支持的尺寸。Gemini 支持宽高比及模型可用的分辨率档位。Chat Completions 的绘图参数由网关及模型决定。两页单次生成一张，并写入统一的图片历史。

在「API 生图」切换到「参考图生图」或「修改图片」，可上传 PNG、JPEG、WebP，从图片历史选图，也可点击生成结果旁的「继续编辑」。插件每次最多接收 4 张，每张不超过 20 MiB，Imagifly 每张不超过 10 MiB。请使用支持图片输入和输出的网关与模型。使用 API 绘图工具的聊天里，可发送图片或引用含图消息，也可要求 AI 修改当前会话里刚生成的图片。

打开「魔搭生图」，填写提示词，按需选择尺寸、参数和 LoRA，然后点击「开始生图」。也可以在提示词输入框按 `Ctrl+Enter` 或 `⌘+Enter` 提交。

工作台按 AstrBot 仪表盘账号保存草稿、任务状态和最近一次成功生成的图片。切换页面时出图任务继续运行，返回时会恢复这些内容。状态保存在插件运行期间，重启 AstrBot 或重载插件会清空。需要长期保存的图片可点击「下载图片」。

### 管理图片历史

「图片历史」默认每页 10 张，可切换为 20、30 或 50 张，浏览器会记住选择。点击页码直接跳转。在图片卡片或详情页点击「删除」可删除单张，也可以勾选图片或「全选本页」后点击「删除所选」。翻页会清空选择。

登录仪表盘的账号共享插件历史，包括聊天出图的提示词。确认删除会永久移除所选历史原图、缩略图和生成参数。已发送的聊天图片和工作台最近一次生成的预览仍然保留。历史存放在 AstrBot 数据目录中，重启后仍可查看。最多保留 50 张或 256 MiB，达到任一上限时自动清理最早的图片。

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
| `llm_view_images` | 允许 LLM 查看绘图工具生成的图片，默认开启，独立于参数回显 |
| `timeout_seconds` | 默认出图超时。每套 API 接口可单独配置，API 生图页可覆盖本次请求的超时 |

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

插件使用 AstrBot 的 `FunctionTool` 注册两个绘图工具，每次请求按默认接口保留对应的工具。两套工具定义固定，具体模型和批量上限在运行时读取。AI 可以用魔搭工具的 `options_only` 参数查询当前推荐参数和 LoRA 白名单。LoRA 数据位于 `data/plugin_data/astrbot_plugin_modelscope_image/loras.json`。

## 许可证

本项目采用 GNU Affero General Public License v3.0。 [LICENSE](LICENSE)
