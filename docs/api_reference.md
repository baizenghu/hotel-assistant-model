# API Reference

## HotelAssistantTester

Main class for testing the hotel assistant model functionality.

### Constructor

```python
HotelAssistantTester(model_path: str)
```

**Parameters:**
- `model_path` (str): Path to the fine-tuned model directory

**Example:**
```python
from hotel_assistant import HotelAssistantTester

tester = HotelAssistantTester("/path/to/your/model")
```

### Methods

#### load_model()

Load the model and tokenizer into memory.

```python
def load_model() -> None
```

**Raises:**
- `ValueError`: If model loading fails

**Example:**
```python
tester = HotelAssistantTester("/path/to/model")
tester.load_model()
```

#### test_direct_recommendation()

Test the model's ability to directly recommend specific hotels.

```python
def test_direct_recommendation(
    user_query: str, 
    max_new_tokens: int = 150
) -> Tuple[str, List[str]]
```

**Parameters:**
- `user_query` (str): User's hotel search query in natural language
- `max_new_tokens` (int, optional): Maximum tokens to generate. Default: 150

**Returns:**
- `Tuple[str, List[str]]`: Model response and list of extracted hotel names

**Example:**
```python
query = "找一家价格700-800元的酒店，评分4.5分以上"
response, hotels = tester.test_direct_recommendation(query)
print(f"Response: {response}")
print(f"Hotels: {hotels}")
```

#### test_search_generation()

Test the model's ability to generate structured search parameters.

```python
def test_search_generation(
    user_query: str, 
    max_new_tokens: int = 100
) -> Tuple[str, Optional[Dict]]
```

**Parameters:**
- `user_query` (str): User's hotel search query in natural language
- `max_new_tokens` (int, optional): Maximum tokens to generate. Default: 100

**Returns:**
- `Tuple[str, Optional[Dict]]`: Model response and extracted search parameters

**Example:**
```python
query = "找一家价格700-800元的酒店，评分4.5分以上"
response, params = tester.test_search_generation(query)
print(f"Parameters: {params}")
# Output: {"price_range_lower": 700, "price_range_upper": 800, "rating_range_lower": 4.5}
```

#### extract_hotel_names()

Extract hotel names from generated text using pattern matching.

```python
def extract_hotel_names(text: str) -> List[str]
```

**Parameters:**
- `text` (str): Text containing potential hotel names

**Returns:**
- `List[str]`: List of extracted hotel names

**Example:**
```python
text = "推荐您去北京天伦王朝酒店或锦江之星"
hotels = tester.extract_hotel_names(text)
print(hotels)  # ['北京天伦王朝酒店', '锦江之星']
```

#### extract_search_params()

Extract JSON search parameters from model response.

```python
def extract_search_params(response: str) -> Optional[Dict]
```

**Parameters:**
- `response` (str): Model response containing potential JSON parameters

**Returns:**
- `Optional[Dict]`: Extracted parameters or None if not found

**Example:**
```python
response = '价格在700-800元 {"price_range_lower": 700, "price_range_upper": 800}'
params = tester.extract_search_params(response)
print(params)  # {"price_range_lower": 700, "price_range_upper": 800}
```

#### validate_search_params()

Validate extracted search parameters for correctness.

```python
def validate_search_params(params: Dict, user_query: str) -> Dict[str, bool]
```

**Parameters:**
- `params` (Dict): Search parameters to validate
- `user_query` (str): Original user query for context

**Returns:**
- `Dict[str, bool]`: Validation results for each parameter type

**Example:**
```python
params = {"price_range_lower": 700, "price_range_upper": 800, "rating_range_lower": 4.5}
validation = tester.validate_search_params(params, "test query")
print(validation)  # {"price_range": True, "rating": True}
```

#### run_comprehensive_test()

Run a comprehensive test suite on predefined queries.

```python
def run_comprehensive_test() -> Dict[str, float]
```

**Returns:**
- `Dict[str, float]`: Test results with success rates

**Example:**
```python
results = tester.run_comprehensive_test()
print(f"Recommendation success rate: {results['direct_recommendation_rate']:.2f}")
print(f"Search generation success rate: {results['search_generation_rate']:.2f}")
```

## Utility Functions

### ModelConfig

Configuration dataclass for model loading.

```python
@dataclass
class ModelConfig:
    model_path: str
    torch_dtype: torch.dtype = torch.bfloat16
    device_map: str = "auto"
    trust_remote_code: bool = True
    max_new_tokens: int = 200
    temperature: float = 0.5
    top_p: float = 0.9
    do_sample: bool = True
```

**Example:**
```python
from hotel_assistant.utils import ModelConfig

config = ModelConfig(
    model_path="/path/to/model",
    temperature=0.7,
    max_new_tokens=150
)
```

### load_model_safe()

Safely load model with error handling.

```python
def load_model_safe(config: ModelConfig) -> Tuple[AutoModelForCausalLM, AutoTokenizer]
```

**Parameters:**
- `config` (ModelConfig): Model configuration

**Returns:**
- `Tuple[AutoModelForCausalLM, AutoTokenizer]`: Loaded model and tokenizer

**Raises:**
- `ValueError`: If model loading fails

### check_gpu_availability()

Check GPU availability and status.

```python
def check_gpu_availability() -> dict
```

**Returns:**
- `dict`: GPU information including availability, count, and device details

**Example:**
```python
from hotel_assistant.utils import check_gpu_availability

gpu_info = check_gpu_availability()
print(f"CUDA available: {gpu_info['cuda_available']}")
print(f"GPU count: {gpu_info['gpu_count']}")
```

### format_hotel_response()

Format hotel recommendation response for display.

```python
def format_hotel_response(response: str, hotel_names: list) -> str
```

**Parameters:**
- `response` (str): Raw model response
- `hotel_names` (list): List of extracted hotel names

**Returns:**
- `str`: Formatted response string

### estimate_memory_requirements()

Estimate memory requirements for model loading.

```python
def estimate_memory_requirements(model_path: str) -> dict
```

**Parameters:**
- `model_path` (str): Path to model directory

**Returns:**
- `dict`: Memory requirement estimates

## Error Handling

All methods include proper error handling and logging. Common exceptions:

- `ValueError`: Invalid parameters or model loading failures
- `FileNotFoundError`: Model files not found
- `RuntimeError`: CUDA/memory issues
- `TypeError`: Invalid input types

## Logging

The package uses Python's standard logging module. Configure logging level:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

## Performance Considerations

- **GPU Memory**: Model requires ~8GB VRAM for optimal performance
- **CPU Fallback**: Model will run on CPU but significantly slower
- **Batch Processing**: For multiple queries, consider implementing batch processing
- **Caching**: Model loading is expensive, reuse loaded instances when possible

## Thread Safety

The `HotelAssistantTester` class is not thread-safe. Create separate instances for concurrent usage or implement proper synchronization.