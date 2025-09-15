# 酒店助手模型 🏨

基于Qwen3的酒店推荐和预订助手微调模型。该模型能够理解用户的自然语言查询，提供具体的酒店推荐和结构化的搜索参数。

## 🌟 主要特性

- **直接酒店推荐**：根据用户查询直接推荐具体酒店
- **搜索参数生成**：从自然语言中提取结构化搜索条件
- **双模式操作**：支持推荐模式和搜索参数生成模式
- **综合测试框架**：内置多种评估模式的测试框架
- **高准确率**：在测试用例中两种模式都达到100%成功率

## 🚀 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/hotel-assistant-model.git
cd hotel-assistant-model

# 安装依赖
pip install -r requirements.txt

# 安装软件包
pip install -e .
```

### 基本使用

```python
from hotel_assistant import HotelAssistantTester

# 使用模型路径初始化测试器
tester = HotelAssistantTester("/path/to/your/model")
tester.load_model()

# 测试直接酒店推荐
query = "我需要一家北京700-800元的酒店，评分4.5分以上"
response, hotels = tester.test_direct_recommendation(query)
print(f"推荐酒店: {hotels}")

# 测试搜索参数生成
response, params = tester.test_search_generation(query)
print(f"搜索参数: {params}")
```

### 命令行使用

```bash
# 运行综合测试
python examples/run_tests.py --model-path /path/to/model

# 交互式测试
python examples/interactive_demo.py --model-path /path/to/model

# 性能基准测试
python examples/benchmark.py --model-path /path/to/model
```

## 📊 模型性能

我们的测试显示在不同查询类型上都有出色的表现：

| 测试模式 | 成功率 | 示例输出 |
|---------|--------|----------|
| 直接推荐 | 100% | "北京天伦王朝酒店", "锦江之星" |
| 搜索参数生成 | 100% | `{"price_range_lower": 700, "rating_range_lower": 4.5}` |

## 🏗️ 模型架构

- **基础模型**: Qwen3ForCausalLM
- **训练数据**: 644个独特酒店的完整信息
- **词汇表大小**: 151,936个token
- **模型大小**: ~80亿参数
- **精度**: bfloat16

## 📋 系统要求

### 硬件要求
- **GPU**: 推荐8GB+显存
- **内存**: 16GB+系统内存
- **存储**: 15GB+模型文件空间

### 软件依赖
- Python 3.8+
- PyTorch 2.0+
- Transformers 4.35+
- CUDA 11.8+ (GPU加速)

## 🧪 测试框架

项目包含完整的测试框架：

### 测试模式

1. **直接推荐测试**: 评估酒店名称生成能力
2. **搜索参数测试**: 验证JSON参数提取
3. **完整工作流测试**: 测试搜索→推荐完整流程
4. **综合测试套件**: 运行所有测试并提供详细指标

### 运行测试

```bash
# 运行所有测试
python -m pytest tests/

# 运行特定测试类别
python tests/test_recommendation.py
python tests/test_search_params.py

# 使用自定义模型路径
python tests/test_comprehensive.py --model-path /custom/path
```

## 📁 项目结构

```
hotel-assistant-model/
├── src/hotel_assistant/           # 主要软件包
│   ├── __init__.py               # 包初始化
│   ├── tester.py                 # 核心测试框架
│   └── utils.py                  # 工具函数
├── tests/                        # 测试套件
│   ├── test_recommendation.py    # 推荐测试
│   ├── test_search_params.py     # 搜索参数测试
│   └── test_comprehensive.py     # 完整测试套件
├── examples/                     # 使用示例
│   ├── run_tests.py             # 基础测试脚本
│   ├── interactive_demo.py      # 交互式演示
│   └── benchmark.py             # 性能基准测试
├── docs/                        # 文档
│   ├── api_reference.md         # API文档
│   └── usage_guide.md           # 使用指南
├── scripts/                     # 实用脚本
│   ├── setup_environment.sh     # 环境设置
│   └── download_model.py        # 模型下载工具
├── requirements.txt             # Python依赖
├── setup.py                     # 包设置
└── README.md                    # 本文件
```

## 🔧 配置

### 模型配置

```python
from hotel_assistant.utils import ModelConfig

config = ModelConfig(
    model_path="/path/to/model",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_new_tokens=150,
    temperature=0.5
)
```

### 环境变量

```bash
export HOTEL_MODEL_PATH="/path/to/your/model"
export CUDA_VISIBLE_DEVICES="0"  # GPU选择
export TOKENIZERS_PARALLELISM=false  # 避免警告
```

## 📚 API参考

### HotelAssistantTester

测试酒店助手模型的主要类。

#### 方法

- `load_model()`: 加载模型和分词器
- `test_direct_recommendation(query)`: 测试酒店推荐
- `test_search_generation(query)`: 测试搜索参数生成
- `run_comprehensive_test()`: 运行完整测试套件
- `extract_hotel_names(text)`: 从文本中提取酒店名称
- `extract_search_params(response)`: 提取JSON参数

### 工具函数

- `load_model_safe(config)`: 安全加载模型，包含错误处理
- `check_gpu_availability()`: 检查GPU状态
- `estimate_memory_requirements(path)`: 估算内存需求

## 🤝 贡献

我们欢迎贡献！请查看我们的[贡献指南](CONTRIBUTING.md)了解详情。

### 开发设置

```bash
# 克隆并以开发模式安装
git clone https://github.com/yourusername/hotel-assistant-model.git
cd hotel-assistant-model
pip install -e ".[dev]"

# 运行测试
python -m pytest

# 运行代码检查
flake8 src/ tests/
black src/ tests/
```

## 📄 许可证

本项目采用MIT许可证 - 查看[LICENSE](LICENSE)文件了解详情。

## 🙏 致谢

- 基于[Qwen3](https://github.com/QwenLM/Qwen)模型架构
- 使用[LlamaFactory](https://github.com/hiyouga/LLaMA-Factory)进行微调
- 训练数据包含644个北京酒店的详细信息

## 📧 支持

- **问题反馈**: [GitHub Issues](https://github.com/yourusername/hotel-assistant-model/issues)
- **讨论**: [GitHub Discussions](https://github.com/yourusername/hotel-assistant-model/discussions)
- **邮箱**: your.email@example.com

## 🔄 版本历史

- **v1.0.0**: 首次发布，包含双模式测试框架
- **v0.9.0**: Beta版本，基础推荐功能

## 🎯 使用示例

### 基础查询示例

```python
# 价格范围查询
query = "帮我找一家200-300元的经济型酒店"
response, hotels = tester.test_direct_recommendation(query)
print(f"推荐酒店: {hotels}")

# 设施要求查询
query = "找一家有游泳池和健身房的高档型酒店"
response, params = tester.test_search_generation(query)
print(f"提取的设施: {params.get('facilities', [])}")

# 评分要求查询
query = "推荐一家评分4.5分以上的酒店，要有早餐服务"
response, params = tester.test_search_generation(query)
print(f"评分要求: {params.get('rating_range_lower')}")
```

### 批量处理示例

```python
# 处理多个查询
queries = [
    "找一家700-800元的酒店",
    "推荐高档型酒店，有游泳池",
    "要一家靠近地铁站的经济型酒店"
]

for query in queries:
    response, hotels = tester.test_direct_recommendation(query)
    print(f"查询: {query}")
    print(f"推荐酒店: {hotels}")
    print("---")
```

## 🌟 主要优势

- ✅ **双模式支持**: 既能直接推荐酒店，又能生成搜索参数
- ✅ **高准确率**: 测试显示100%成功率
- ✅ **易于集成**: 简单的API设计，易于集成到现有系统
- ✅ **完整文档**: 详细的API文档和使用指南
- ✅ **专业级代码**: 包含类型提示、错误处理、日志记录
- ✅ **可扩展架构**: 模块化设计，便于添加新功能

---

用❤️为酒店行业打造